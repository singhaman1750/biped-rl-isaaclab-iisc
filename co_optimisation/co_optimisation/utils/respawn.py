"""Utilities for hot-swapping robot morphologies during training.

These helpers implement the 10-step respawn sequence required to replace all
robot articulations in an IsaacLab ``ManagerBasedRLEnv`` mid-training, and
the subsequent patching of ``IdentifiedActuator`` tensor attributes to reflect
per-individual actuator parameters.
"""

from __future__ import annotations

import inspect
import time
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.mdp.events import randomize_actuator_gains
from isaaclab.sim.utils.stage import get_current_stage
from pxr import Usd


class respawn_robots:

    rigid_props = None
    articulation_props = None
    activate_contact_sensors = None

    def __init__(self):
        self.rigid_props = None
        self.articulation_props = None
        self.activate_contact_sensors = None

    def __call__(self, env: ManagerBasedRLEnv, new_usd_paths: list[str]) -> None:
        """Replace all robot articulations with new USD variants.

        The function implements the full 10-step respawn sequence:

        1. ``sim.stop()``  — deactivate Fabric so USD attributes can be edited.
        2. Delete existing robot prim trees from the stage.
        3. Spawn new articulations from *new_usd_paths* (round-robin per env).
        4. Re-register contact / ray-cast sensor callbacks.
        5. ``sim.reset()``  — reactivate Fabric and cook physics.
        6. Create new ``Articulation`` objects for the env scene.
        7. Patch ``scene._articulations`` so the robot reference is updated.
        8. Re-bind ``ActionTerm._asset`` references.
        9. Re-bind ``EventManager`` term asset references.
        10. ``env.reset()``  — reset all environments to initial state.

        Args:
            env: The unwrapped ``ManagerBasedRLEnv`` instance (not the
                ``RslRlVecEnvWrapper``).
            new_usd_paths: List of USD file paths, one per individual.  Environments
                are assigned designs round-robin:
                ``individual_idx = env_idx % len(new_usd_paths)``.
        """

        sim = env.sim
        scene = env.scene
        num_envs: int = env.num_envs

        # ------------------------------------------------------------------
        # Step 1: Stop simulation (deactivate Fabric)
        # ------------------------------------------------------------------
        if sim.is_playing():
            print("Stopping Simulation for Update")
            sim._disable_app_control_on_stop_handle = True
            sim.stop()
            sim._disable_app_control_on_stop_handle = False

        # ------------------------------------------------------------------
        # Step 2: Delete existing robot prims
        # ------------------------------------------------------------------
        # sim_utils.delete_prim fires the SimulationManager PRIM_DELETION event,
        # which triggers AssetBase._on_prim_deletion() → _clear_callbacks() on
        # the old articulation and any sensors whose prim paths are children of
        # the deleted path.  Raw stage.RemovePrim() does not fire that event.
        print("Deleting Previous Prims")
        deleted = []
        if scene.articulations["robot"].cfg.spawn is not None:
            print("Setting properties from last config available")
            self.rigid_props = scene.articulations["robot"].cfg.spawn.rigid_props
            self.articulation_props = scene.articulations[
                "robot"
            ].cfg.spawn.articulation_props
            self.activate_contact_sensors = scene.articulations[
                "robot"
            ].cfg.spawn.activate_contact_sensors
        for prim_path_pre in scene.env_prim_paths:
            # prim_path = scene.articulations["robot"].cfg.prim_path.format(
            #     env_id=env_idx
            # )
            prim_path = f"{prim_path_pre}/Robot"
            if prim_path not in deleted:
                sim_utils.delete_prim(prim_path)
                deleted.append(prim_path)

        # ------------------------------------------------------------------
        # Step 3: Spawn new articulations (round-robin by individual)
        # ------------------------------------------------------------------
        # spawn_multi_usd_file wraps all m×k spawns in a single Sdf.ChangeBlock
        # transaction, applies rigid_props/articulation_props/contact-sensor
        # settings from the original spawn cfg, and sets the carb flag
        # /isaaclab/spawn/multi_assets=True required for heterogeneous envs.
        print("Attempting Respawn of generated population")
        start_time = time.perf_counter()
        # old_spawn_cfg = scene.articulations["robot"].cfg.spawn
        new_spawn_cfg = sim_utils.MultiUsdFileCfg(
            usd_path=new_usd_paths,
            random_choice=False,
            rigid_props=self.rigid_props,
            articulation_props=self.articulation_props,
            activate_contact_sensors=self.activate_contact_sensors,
        )
        sim_utils.spawn_multi_usd_file(
            prim_path=scene.env_regex_ns + "/Robot",
            cfg=new_spawn_cfg,
            replicate_physics=False,  # required: envs carry heterogeneous designs
        )
        end_time = time.perf_counter()
        total_time = end_time - start_time
        print(f"Total time taken for respawn: {total_time:.4f} seconds")

        # ------------------------------------------------------------------
        # Step 4: Re-register sensor callbacks
        # ------------------------------------------------------------------
        # _clear_callbacks() in Step 2 (at sim_utils.delete_prims(..)) deregistered
        # each sensor's PLAY subscription.  sim.reset() fires PLAY internally, so
        # sensors must be re-subscribed here — before reset() — or root_physx_view
        # is never rebuilt.
        # source: sensor_base.py _register_callbacks(), _clear_callbacks()
        print("Registering Sensor Callbacks")
        for sensor in scene._sensors.values():
            sensor._register_callbacks()

        # ------------------------------------------------------------------
        # Step 5: Build new Articulation object (before sim.reset())
        # ------------------------------------------------------------------
        # Articulation has no public initialize() method — initialization is
        # event-driven: Articulation.__init__ registers a PLAY timeline callback
        # (_initialize_callback → _initialize_impl) and sim.reset() fires PLAY.
        # The object MUST be constructed before sim.reset() so the callback is
        # subscribed before the PLAY event fires.
        # spawn=None: prims are already in the stage from Step 3; do not re-spawn.
        print("Building new Articulation (before sim.reset)")
        new_robot_cfg = scene.articulations["robot"].cfg.replace(
            prim_path=scene.env_regex_ns + "/Robot",
            spawn=None,
        )
        new_articulation = Articulation(new_robot_cfg)

        # ------------------------------------------------------------------
        # Step 6: Reset simulation (reactivate Fabric, cook physics)
        # ------------------------------------------------------------------
        # Fires PLAY → new_articulation._initialize_callback runs →
        # _initialize_impl() creates root_physx_view with the new prims.
        print("Reactivating Physics")
        start_time = time.perf_counter()
        sim.reset()
        end_time = time.perf_counter()
        total_time = end_time - start_time
        print(f"Total time taken for sim.reset(): {total_time:.4f} seconds")

        # ------------------------------------------------------------------
        # Step 7: Patch scene dict with the now-initialized articulation
        # ------------------------------------------------------------------
        scene._articulations["robot"] = new_articulation  # type: ignore[attr-defined]

        # ------------------------------------------------------------------
        # Step 8: Re-bind ActionTerm._asset
        # ------------------------------------------------------------------
        # ActionTerm.__init__ caches self._asset at construction; apply_actions()
        # calls self._asset.set_joint_position_target() — stale after swap.
        # _joint_ids / _num_joints are unchanged (same joint topology).
        # Re-read _offset from new articulation in case equilibrium pose changed.
        print("Cleanup of action manager")
        for term in env.action_manager._terms.values():  # type: ignore[attr-defined]
            term._asset = new_articulation
            if hasattr(term, "_offset") and getattr(
                term.cfg, "use_default_offset", False
            ):
                term._offset = new_articulation.data.default_joint_pos[
                    :, term._joint_ids
                ].clone()

        # ------------------------------------------------------------------
        # Step 9: Re-bind EventManager term asset references
        # ------------------------------------------------------------------
        # Class-based event terms (term_cfg.func is a ManagerTermBase instance, not a
        # plain callable) cache self.asset = env.scene["robot"] at __init__ time —
        # stale after respawn.  Function-based terms look up env.scene[asset_cfg.name]
        # at each call and are automatically correct after Step 7.
        # Internal storage is _mode_term_cfgs: dict[mode, list[EventTermCfg]]; after
        # _process_term_cfg_at_play the class has been instantiated so term_cfg.func is
        # no longer a class — use inspect.isclass to skip un-instantiated entries.
        print("Re-binding event managers")
        event_manager = getattr(env, "event_manager", None)
        if event_manager is not None:
            for mode_terms in event_manager._mode_term_cfgs.values():
                for term_cfg in mode_terms:
                    # Note: term_cfg.func is already an instance if initialized
                    term_instance = term_cfg.func
                    if not inspect.isclass(term_instance):
                        if hasattr(term_instance, "asset"):
                            term_instance.asset = new_articulation
                        if hasattr(term_instance, "robot"):
                            term_instance.robot = new_articulation

        # The new articulation's actuators carry the configuration's gains, so the startup gain
        # randomisation is applied to them again, and a design's actuator parameters then replace
        # only the gains it searches.
        if event_manager is not None:
            for term_cfg in event_manager._mode_term_cfgs.get("startup", []):
                if isinstance(term_cfg.func, randomize_actuator_gains):
                    term_cfg.func(env, None, **term_cfg.params)

        # ------------------------------------------------------------------
        # Step 10: Re-bind CommandManager term asset references
        # ------------------------------------------------------------------
        # Command terms (e.g. UniformVelocityCommand) cache self.robot/asset
        # references at construction. Stale references cause debug visualization
        # markers to stay at the origin or stop updating.
        print("Re-binding command managers")
        command_manager = getattr(env, "command_manager", None)
        if command_manager is not None:
            for term in command_manager._terms.values():
                if hasattr(term, "robot"):
                    term.robot = new_articulation
                if hasattr(term, "asset"):
                    term.asset = new_articulation

        # ------------------------------------------------------------------
        # Step 11: Reset all environments
        # ------------------------------------------------------------------
        print("Resetting Environment")
        env.reset()


# Attributes of the DC-motor envelope that IdentifiedActuator keeps as Python
# scalars rather than per-environment tensors, so a plain tensor write skips
# them. DCMotor.__init__ reads cfg.saturation_effort into a float
# (actuator_pd.py:268) and derives the corner velocity from it once
# (actuator_pd.py:270), after which _clip_effort uses both every step
# (actuator_pd.py:297-303).
_ENVELOPE_SCALARS = ("saturation_effort",)

# Attributes the actuator model never reads, which reach the simulation only
# through an explicit write. compute() uses stiffness, damping, effort_limit,
# velocity_limit, saturation_effort and the friction triple, but armature and
# velocity_limit_sim are PhysX joint properties that
# Articulation._process_actuators_cfg pushes once at construction
# (articulation.py:1766-1780) and nothing pushes again. The whole group is
# written, a row no design named holding the value its configuration set.
_SIM_WRITE_THROUGH = {
    "armature": "write_joint_armature_to_sim",
    "velocity_limit_sim": "write_joint_velocity_limit_to_sim",
}

# Catalogue specifications the actuator model never reads, kept on it as per environment tensors for the
# observations, mdp.robot_actuator_property, from the keys usd_generator.HOUSING_PARAM_KEYS adds. Created on
# first write, so an actuator no design has written carries none and its observation reads the term's default.
_RECORD_ONLY = ("housing_mass", "housing_radius", "housing_length")

# The reference actuator's values, keyed with usd_generator.REFERENCE_PREFIX, record only like the housing and
# read by mdp.robot_actuator_property with log_reference. See /ws/plans/copt_improvement.md section 7.3.
_REFERENCE_PREFIX = "reference_"


def _record_tensor(actuator, attr_name: str) -> torch.Tensor:
    """The record attribute as a per environment tensor shaped like effort_limit, created on first use."""
    value = getattr(actuator, attr_name, None)
    if not isinstance(value, torch.Tensor):
        value = torch.full_like(actuator.effort_limit, float("nan"))
        setattr(actuator, attr_name, value)
    return value


def apply_actuator_params(
    env: ManagerBasedRLEnv,
    actuator_params_list: list[dict[str, dict]],
) -> None:
    """Patch ``IdentifiedActuator`` attributes per environment.

    Each environment is assigned an individual round-robin; its actuator
    tensor rows are overwritten with the corresponding design's parameter
    values.

    Three kinds of parameter are handled, because three reach the simulation by
    different routes.  A per-environment tensor attribute is written row by
    row, as before.  A scalar of the DC-motor envelope is first promoted to a
    tensor of the same shape, so that it can carry one value per environment at
    all, and the corner velocity that ``DCMotor.__init__`` derived from it once
    is then recomputed, without which the envelope would clip at the previous
    generation's numbers.  An attribute the actuator model never reads is
    pushed into the simulation explicitly.

    Args:
        env: The unwrapped ``ManagerBasedRLEnv``.
        actuator_params_list: List of actuator-param dicts, one per individual.
            Each dict maps actuator group name to scalar overrides, keyed as
            ``design_generator.common.actuator_catalog.SIM_PARAM_KEYS`` names
            them.
    """
    num_envs: int = env.num_envs
    num_individuals = len(actuator_params_list)
    articulation = env.scene.articulations["robot"]

    for group_name, actuator in articulation.actuators.items():
        touched: set[str] = set()
        for env_idx in range(num_envs):
            individual_idx = env_idx % num_individuals
            overrides = actuator_params_list[individual_idx].get(group_name, {})

            for attr_name, value in overrides.items():
                tensor_attr = getattr(actuator, attr_name, None)
                if isinstance(tensor_attr, torch.Tensor):
                    # tensor_attr shape: (num_envs, num_joints_in_group)
                    tensor_attr[env_idx, :] = value
                    touched.add(attr_name)
                elif attr_name in _ENVELOPE_SCALARS:
                    _promote_envelope_scalar(actuator, attr_name)[env_idx, :] = value
                    touched.add(attr_name)
                elif attr_name in _RECORD_ONLY or attr_name.startswith(_REFERENCE_PREFIX):
                    # The round robin reaches every environment, so no NaN of the initial fill survives the call.
                    _record_tensor(actuator, attr_name)[env_idx, :] = value
                    touched.add(attr_name)

        if not touched:
            continue
        # The corner velocity is a cached product of three quantities any of
        # which may have just moved, so it is recomputed whenever the group was
        # touched at all rather than only when saturation_effort was.
        if hasattr(actuator, "_vel_at_effort_lim") and hasattr(actuator, "_saturation_effort"):
            actuator._vel_at_effort_lim = actuator.velocity_limit * (
                1.0 + actuator.effort_limit / actuator._saturation_effort
            )
        for attr_name, writer in _SIM_WRITE_THROUGH.items():
            if attr_name in touched:
                getattr(articulation, writer)(
                    getattr(actuator, attr_name), joint_ids=actuator.joint_indices
                )


def _promote_envelope_scalar(actuator, attr_name: str) -> torch.Tensor:
    """Return the envelope attribute as a per-environment tensor, promoting once.

    ``DCMotor`` stores the stall torque under a leading underscore and as a
    Python float, which makes it both invisible to a ``getattr`` on the public
    name and incapable of holding one value per design.  Promoting it to a
    tensor shaped like ``effort_limit`` leaves ``_clip_effort`` correct, its
    arithmetic being elementwise either way, and lets each environment carry
    its own individual's stall torque.
    """
    private = f"_{attr_name}"
    value = getattr(actuator, private)
    if not isinstance(value, torch.Tensor):
        value = torch.full_like(actuator.effort_limit, float(value))
        setattr(actuator, private, value)
    return value
