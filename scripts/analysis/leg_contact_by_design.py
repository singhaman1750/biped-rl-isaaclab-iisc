"""Replays the designs of a co-optimisation generation, one environment per design, and records which bodies and which body pairs end episodes through leg_contact.

    ./isaaclab.sh -p biped/scripts/analysis/leg_contact_by_design.py --task Isaac-Limx-SF-Copt-MoRAL-Rough-v0 \
        --checkpoint_path <run>/model_1199.pt --designs <run>/designs/design_parameters_1199.csv --out <dir> --headless

The designs are rebuilt from the thigh and shank length scales, the two bend offsets and the four actuator picks of the CSV, as the run's own generator
emitted them. leg_contact is wrapped to log, at each step it is evaluated and before the reset it triggers, the bodies of its list whose force exceeds the
threshold. One ContactSensor per body of that list, filtered against every body of the robot, splits each such force into the pair of bodies that carry it and
the remainder, which is the terrain. Run it from a cwd that holds no folder named environments.
"""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rsl_rl"))
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Per design leg contact statistics of a co-optimisation run.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint_path", type=str, required=True)
parser.add_argument("--designs", type=str, required=True, help="designs/design_parameters_<it>.csv of the run")
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--steps", type=int, default=1500, help="Policy steps, 50 per second of simulated time.")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--override", action="append", default=[], metavar="GROUP:PICK:key=value,...",
                    help="Replaces the simulator parameters of a group's actuator in every design that picks PICK for it, "
                    "for attributing a failure to the pick's gains and not to its housing. Repeatable.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import csv  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.envs.mdp.terminations as isaac_terminations  # noqa: E402
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import environments  # noqa: E402, F401
import experiment_params  # noqa: E402
from co_optimisation.runners import CoptOnPolicyRunner  # noqa: E402
from co_optimisation.runners.usd_generator import DesignGeneratorBase  # noqa: E402
from co_optimisation.utils.respawn import respawn_robots  # noqa: E402

GEOMETRY = ("thigh_length_scale", "shank_length_scale", "thigh_bend_offset", "knee_bend_offset")
GROUPS = ("abad", "hip", "knee", "ankle")
BODIES = [f"{n}_{s}_{k}" for s in "RL" for n, k in (("abad", "act"), ("hip", "act"), ("knee", "act"), ("thigh", "Link"),
                                                      ("shank", "Link"), ("ankle", "act"), ("foot", "Link"))] + ["base_Link"]
LEG_LIST = [b for b in BODIES if b.split("_")[0] in ("abad", "hip", "knee", "thigh", "shank")]


class CsvDesignGenerator(DesignGeneratorBase):
    """One design per row of a design_parameters CSV, built as the run's generator built it."""

    def __init__(self, rows, **kwargs):
        super().__init__(num_individuals=len(rows), **kwargs)
        self.rows = rows

    def generate_population(self, generation):
        return self._build_population(generation, range(self.num_individuals))

    def _generate_individual(self, generation, idx):
        row = self.rows[idx]
        parameters = {k: float(row[k]) for k in GEOMETRY}
        self._current_parameters = parameters
        spec = self._spec_from_parameters(parameters, {g: row[g] for g in GROUPS})
        act = self._actuator_params(spec, parameters)
        for rule in args_cli.override:
            group, pick, values = rule.split(":")
            if row[group] == pick:
                act[group].update({k: float(v) for k, v in (kv.split("=") for kv in values.split(","))})
        return spec, act


class Recorder:
    """Per environment tallies, kept on the device, of the steps and the terminations by body and by pair."""

    def __init__(self, num_envs, device):
        z = lambda *s: torch.zeros(*s, device=device)  # noqa: E731
        n, b, m = num_envs, len(LEG_LIST), len(BODIES)
        self.steps_active, self.steps_ground = z(n, b), z(n, b)
        self.steps_pair = z(n, b, m)
        self.term_active, self.term_ground = z(n, b), z(n, b)
        self.term_pair = z(n, b, m)
        self.terminations, self.episodes = z(n), z(n)
        self.first_step = torch.full((n,), -1.0, device=device)
        self.step = 0


REC = None
THRESHOLD = 1.0


def logged_leg_contact(env, threshold, sensor_cfg):
    """isaaclab's illegal_contact, returning what it returns, after tallying the contacts behind it."""
    out = isaac_terminations.illegal_contact(env, threshold, sensor_cfg)
    sensor = env.scene.sensors["contact_forces"]
    names = sensor.body_names
    history = torch.norm(sensor.data.net_forces_w_history, dim=-1).max(dim=1)[0]
    cols = [names.index(b) for b in LEG_LIST]
    active = history[:, cols] > threshold
    pair = torch.stack([torch.norm(env.scene.sensors[f"pair_{b}"].data.force_matrix_w[:, 0], dim=-1) for b in LEG_LIST], dim=1) > threshold
    ground = active & ~pair.any(dim=2)
    # The pair sensors read the last physics step alone, the net force the last four, so a contact that
    # released earlier in the control step is counted as ground, and the ground share is an upper bound.
    r = REC
    r.steps_active += active
    r.steps_ground += ground
    r.steps_pair += pair
    hit = out.float()
    r.term_active += active * hit[:, None]
    r.term_ground += ground * hit[:, None]
    r.term_pair += pair * hit[:, None, None]
    r.terminations += hit
    r.step += 1
    return out


def main():
    global REC
    env_cfg = parse_env_cfg(task_name=args_cli.task, device=args_cli.device, num_envs=100)
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.seed = agent_cfg.seed if args_cli.seed is None else args_cli.seed
    log_dir = os.path.dirname(args_cli.checkpoint_path)
    with open(args_cli.designs) as fh:
        rows = list(csv.DictReader(fh))
    env_cfg.scene.num_envs = len(rows)

    env_params = experiment_params.load_params(log_dir)
    experiment_params.apply_reward_cfg(env_cfg, env_params)
    for key in ("decimation", "episode_length_s"):
        if env_params.get(key) is not None:
            setattr(env_cfg, key, env_params[key])
    experiment_params.apply_actuator_cfg(env_cfg, env_params)
    experiment_params.apply_action_cfg(env_cfg, env_params)

    for body in LEG_LIST:
        path = f"{{ENV_REGEX_NS}}/Robot/base_Link/{body}"
        setattr(env_cfg.scene, f"pair_{body}", ContactSensorCfg(
            prim_path=path, history_length=0, update_period=0.0,
            filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Robot/base_Link/{other}" for other in BODIES]))
    term = env_cfg.terminations.leg_contact
    global THRESHOLD
    THRESHOLD = term.params["threshold"]
    term.func = logged_leg_contact
    print(f"[INFO] leg_contact bodies {term.params['sensor_cfg'].body_names}, threshold {THRESHOLD}")

    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg))
    REC = Recorder(env.unwrapped.num_envs, env.unwrapped.device)

    family = "quadruped" if "Quadruped" in args_cli.task else "biped"
    generator = CsvDesignGenerator(rows, family=family, output_dir=os.path.join(args_cli.out, "copt_usds"))
    agent_cfg.policy.class_name = "CoptMorALActorCritic"
    agent_cfg.algorithm.class_name = "CoptPPO"
    agent_cfg_dict = agent_cfg.to_dict()
    agent_cfg_dict["copt"] = {"ea_update_interval": 50, "ea_late_start": -1, "num_individuals": len(rows)}
    runner = CoptOnPolicyRunner(env, generator, agent_cfg_dict, log_dir=log_dir, device=agent_cfg.device)
    runner.load(args_cli.checkpoint_path)
    runner.respawn_robots = respawn_robots()
    with torch.inference_mode():
        runner._reload_morphology()
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    sensor = env.unwrapped.scene.sensors["contact_forces"]
    assert all(b in sensor.body_names for b in BODIES), sensor.body_names
    pair_bodies = env.unwrapped.scene.sensors[f"pair_{LEG_LIST[0]}"].contact_physx_view.filter_count
    assert pair_bodies == len(BODIES), pair_bodies
    # What the actuators hold after the respawn, the startup gain randomisation and apply_actuator_params,
    # against the baseline specification's gains. A gain the population's parameters carry must equal
    # its own value, and any other is the environment's, drawn about the baseline.
    articulation = env.unwrapped.scene.articulations["robot"]
    params = runner.current_population.get_actuator_params()
    readback = {}
    for group, actuator in articulation.actuators.items():
        for key in ("stiffness", "damping"):
            written = getattr(actuator, key).cpu()
            baseline = getattr(generator.baseline, f"{group}_{key}")
            entry = {"baseline": baseline, "in_population_parameters": key in params[0][group],
                     "written_min": float(written.min()), "written_max": float(written.max()),
                     "scale_min": float(written.min() / baseline), "scale_max": float(written.max() / baseline),
                     "distinct_values": int(torch.unique(written).numel())}
            if entry["in_population_parameters"]:
                want = torch.tensor([params[e % len(rows)][group][key] for e in range(written.shape[0])])
                entry["max_error_vs_population"] = float((written - want[:, None]).abs().max())
            readback[f"{group}_{key}"] = entry
    print("[INFO] gains written to the simulation", json.dumps(readback, indent=1))
    # Rebuild the recorder now that the respawn reset has run, so no spawn transient is counted.
    REC = Recorder(env.unwrapped.num_envs, env.unwrapped.device)

    obs = env.get_observations()
    heights = torch.zeros(env.unwrapped.num_envs, device=env.unwrapped.device)
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            obs, _, dones, _ = env.step(policy(obs)[0])  # act_inference returns the action and the estimator output
            REC.episodes += dones.float()
            heights += env.unwrapped.scene["robot"].data.root_pos_w[:, 2]
    terrain = env.unwrapped.scene.terrain
    levels = terrain.terrain_levels.cpu().tolist() if hasattr(terrain, "terrain_levels") else None
    r = REC
    os.makedirs(args_cli.out, exist_ok=True)
    result = {
        "steps": args_cli.steps, "threshold": THRESHOLD, "leg_list": LEG_LIST, "bodies": BODIES,
        "terrain_levels": levels, "mean_root_height": (heights / args_cli.steps).cpu().tolist(),
        "terminations": r.terminations.cpu().tolist(), "episodes": r.episodes.cpu().tolist(),
        "steps_active": r.steps_active.cpu().tolist(), "steps_ground": r.steps_ground.cpu().tolist(),
        "steps_pair": r.steps_pair.cpu().tolist(), "term_active": r.term_active.cpu().tolist(),
        "term_ground": r.term_ground.cpu().tolist(), "term_pair": r.term_pair.cpu().tolist(),
        "designs": rows, "gain_readback": readback,
    }
    with open(os.path.join(args_cli.out, "leg_contact_by_design.json"), "w") as fh:
        json.dump(result, fh)
    print(f"[INFO] {int(r.terminations.sum())} leg_contact terminations in {int(r.episodes.sum())} episodes, "
          f"written to {args_cli.out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
