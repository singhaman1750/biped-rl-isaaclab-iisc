# The Narrow, High Cadence Gait of the Quadruped Co-optimisation, Its Causes and Its Remedies

Written 2026-11-26 against run `quadruped_copt/2026-11-25_07-05-47`, read at iteration 2390 while the run was still training. The evidence is preserved at `artefacts/quadruped_copt-2026-11-25_07-05-47-gait/` and every figure quoted below regenerates from the scripts held there.

## 1. The question

The user observed in the training video at step 60000 that several designs, the longer legged among them, draw their feet toward the midline and so shrink the support polygon, and that the legs of every design swing at a high frequency. The user proposed two remedies, a stronger abduction deviation penalty, in preference to a feet distance penalty on the ground that the latter needs a heuristic optimal width, and a stronger body orientation penalty. This document asks three things in turn, what the run's configuration and logs establish about the gait, why a narrow stance emerges when no reward asks for it, and whether the two proposals act on that cause. It closes with a plan of candidate actions for review.

## 2. The run and its configuration

The run trains `Isaac-Quadruped-Copt-MoRAL-Rough-v0` at 25 steps per iteration, one design swap every 400 iterations, and a population of 100 designs per generation. Its dumped `params/env.yaml` carries the reward weights of the committed tree with two exceptions in the working tree of that day, `pen_flat_orientation` at -1.0 and `pen_undesired_contacts` at -2.5 where HEAD holds -3.0 and -5.0. The abduction term is `joint_deviation_l1` on `.._hip_joint`, the abduction joint under the Unitree naming the generator emits (`designs/base_design.xml` of the run), at weight -0.5.

Since the run started, the working tree has raised that weight to -1.5 in the shared `RewardsCfg` (`../environments/environments/tasks/locomotion/cfg/quadruped/base_env_cfg.py:1190-1194`). That class is read by the plain task `QuadrupedPFEnvCfg` and the HIM task `QuadrupedPFHIMEnvCfg` as well as by the co-optimisation task through `CoptRewardsCfg` (`base_env_cfg.py:1566`, `:1597`, `:1269`). The edit therefore changes two families the user did not ask to change, which section 7 repairs. The table of section 3.2 of [quadruped.md](quadruped.md) still gives the abduction weight as -2.0, the value of the August runs, and is superseded on that row.

The population of generation 6, the designs written at iteration 2399, spans a leg of 0.39 to 0.46 m from thigh and shank together, a standing depth of the foot below the abduction axis of 0.280 to 0.368 m, and a total mass of 7.7 to 19.1 kg (`kinematics_gen6.txt`). The trunk length is fixed at 0.17 m, and the lateral placement of the abduction axes with it, while the actuator housings vary with each categorical pick.

## 3. What the run shows

### 3.1 The video

The training video at step 60000 (md5 `2f0165968a52fe017f85fe5219d7545c`) is recorded at 50 frames per second, one frame per policy step, from iteration 2400 onward. At 11.00 to 11.92 s the camera faces one design from the front, and both front feet stand inside the line of their own abduction housings in an A frame, while one rear foot lifts and replants roughly every 0.24 to 0.32 s with a visible swing of only two or three frames at 40 ms spacing (`train_60000_t11s_40ms.jpg`). At 15.00 to 15.16 s a longer legged design seen from behind brings its two rear feet almost onto the midline beneath a wider hip line (`train_60000_t15s_40ms.jpg`). Both readings are visual, made from contact sheets, and section 7.1 gives the replay that will measure them.

### 3.2 The reward budget

Isaac Lab logs each `Episode_Reward` term as an episode sum divided by the episode duration, so each figure below is a rate per second at the configured weight. The table gives the ten iteration means ending at iteration 2390 (`reward_budget.csv`).

| Term | Weight | Rate per second | Implied mean of the raw term |
|---|---|---|---|
| `rew_lin_vel_xy` | 10 | 7.519 | |
| `rew_ang_vel_z` | 5 | 3.722 | |
| `rew_foot_clearance` | 0.5 | 0.507 | |
| `pen_abad_deviation` | -0.5 | -0.348 | sum over legs 0.696 rad, 0.174 rad per leg |
| `pen_lin_vel_z` | -2.0 | -0.301 | |
| `pen_foot_landing_vel` | -0.3 | -0.283 | |
| `pen_joint_accel` | -2.5e-7 | -0.248 | |
| `feet_air_time` | 12 | -0.140 | net negative, swings shorter than the threshold |
| `pen_joint_torque` | -2.0e-4 | -0.129 | |
| `pen_ang_vel_xy` | -0.05 | -0.126 | mean squared roll and pitch rate 2.51, RMS 1.59 rad/s |
| `pen_action_smoothness` | -0.01 | -0.085 | |
| `pen_action_rate` | -0.01 | -0.049 | |
| `pen_flat_orientation` | -1.0 | -0.021 | mean squared tilt 0.021, RMS tilt 8.3 deg |

The positive budget is 11.80 per second and the seventeen penalties together come to 2.09, of which the abduction term is the largest single item at 17 percent. The orientation term is 0.18 percent of the positive budget. The terms that price the speed of the limbs, the action rate, the smoothness, the joint velocity and the torque, come to 0.27 per second together, 2.3 percent of the positive budget. The timeout fraction is 0.906 and the mean noise standard deviation 0.276.

## 4. Why the stance narrows

### 4.1 The nominal stance is not a mechanical equilibrium

The abduction axis of the base design passes through y = ±0.0533 m in the trunk frame, while the foot stands at y = ±0.1358 m and 0.328 m below the axis, 0.0825 m outboard of it, as MuJoCo's forward kinematics of `designs/base_design.xml` gives. A vertical ground force at that foot therefore exerts a moment about the abduction axis that splays the leg outward, and the only foot position free of that moment is the one directly beneath the axis. Reaching it takes an inward abduction of θ_free = atan(d_y / h), with d_y the outboard offset and h the depth, which is 0.246 rad on the base design and gives a stance width of only 0.107 m.

Across generation 6 the free angle runs from 0.234 to 0.362 rad with a mean of 0.287, and the stance width at it from 0.107 to 0.114 m (`kinematics_gen6.txt`). The outboard offset carries almost all of that spread, correlating with θ_free at 0.914, because the actuator housings set the lateral position of the foot while the axis stays where the trunk puts it. The actuator adequacy filter computes the same load from the standing statics, reporting a static abduction deflection under Kp 40 of 0.054 rad on average and 0.111 at most, that is a static moment of 2.2 and 4.4 N m (`co_optimisation/co_optimisation/utils/filters.py:478-483`, the `CMAES/population/actuator_sag_rad_abad` scalars at iteration 2399).

The consequence is that every design's natural stance is wider than the stance its own mechanics prefer. The joint torque penalty prices the difference only weakly, the moment of a typical design costing about 0.004 per second at -2.0e-4, so the torque term is not what pulls the feet in. What the geometry fixes instead is the direction in which nothing resists, since a foot drawn inward toward the axis meets a falling rather than a rising load, and the only term that opposes the motion is the abduction deviation itself.

### 4.2 What prices the stance width

The abduction term is the only term in the reward that depends on stance width. Its minimum is the default abduction of zero, perturbed at startup by up to ±0.05 rad (`base_env_cfg.py:1059-1066`), which places each foot at the lateral offset the generator emits, a stance of 0.272 to 0.352 m across generation 6. That width is fixed by the housings and the trunk, not by any locomotion consideration, so the term already encodes a heuristic stance width, expressed in joint coordinates rather than in metres. Its form is L1, whose gradient is constant, so a corrective lateral placement of 0.05 rad costs at the same rate per radian as a sustained splay of 0.3 rad.

The run holds 0.174 rad per leg on average, 61 percent of the way from the nominal stance to the torque free stance of 0.287 rad if the deviation is inward. The logs carry only the absolute value, so the sign is inferred from the video and awaits the measurement of section 7.1. The price is already at parity with the source the term follows, Extreme Parkour's `hip_pos`, a squared deviation at -0.5 against tracking at 1.5 [1] (`/ws/external/extreme-parkour/legged_gym/legged_gym/envs/base/legged_robot_config.py:296`, `:307`, `legged_robot.py:1265`). At 0.174 rad that prices to 0.0096 per unit of tracking weight against 0.0085 for this run's term.

### 4.3 Narrow stance and high cadence as one balance strategy

A biped's lateral motion is passively unstable and is stabilised by active foot placement [2], and human walking regulates its lateral balance chiefly through where the next foot lands [3], step width being the quantity that lateral foot placement regulates most strongly [4]. Wider steps raise the metabolic cost of walking through the work of redirecting the centre of mass from side to side [5]. The quadruped's policy faces the same choice in its frontal plane. It may hold a wide base and rely on static roll authority, or a narrow base and rely on frequent, quick foot placement to catch each lateral excursion.

Nothing in this reward prices the second option. The action rate and smoothness weights stand tenfold below the canonical ratio to tracking, `legged_gym` carrying -0.01 against a tracking weight of 1.0 [6] (`/ws/external/legged_gym/legged_gym/envs/base/legged_robot_config.py:133`, `:145`) where this run carries -0.01 against 10, and both stand below the -0.05 and -0.075 this repository used in August. The energy term that section 13 of [quadruped.md](quadruped.md) added on 2026-10-21 is absent, section 14 of the same document recording its disappearance on 2026-10-22. A recognisable gait emerges only under an energy term [7], and without one a quadruped bounces across its velocity range [8]. The air time term is the only brake on cadence, charging 12 times the shortfall below 0.15 s scaled by the square root of the design's height (`../environments/environments/tasks/locomotion/mdp/rewards.py:421-441`), about -1.2 per touchdown for a swing of 50 ms, and it is net negative in the run, so the policy pays the brake and steps quickly regardless.

The run's own scalars agree with this reading. Roll and pitch rates of 1.59 rad/s RMS against a tilt of 8.3 degrees RMS describe a trunk that is level on average and jittering about it, which is the signature of a gait balanced by rapid small corrections rather than by a base of support. That the narrow stance and the high cadence are one strategy is this document's synthesis of the sources above with the run's budget, and no surveyed paper states it of a learned quadruped.

### 4.4 The leg length question

The geometry of section 4.1 does not single out long legs. Across generation 6 the leg length correlates with the standing depth at only 0.074, the bend offsets keeping the depth near the donor's, and with the free angle at -0.113. The shortest decile of legs needs a free angle of 0.304 rad and the longest 0.282, so the L1 price of reaching the torque free stance differs between them by about 7 percent, and the price per centimetre of inward foot travel by 2.7 percent. Neither difference is large enough to make the narrowing length selective, and mass is uncorrelated with leg length in this generation.

The run therefore supports a population wide mechanism, sections 4.1 to 4.3, and does not support a mechanism specific to long legs. Two readings remain open. The designs judged long legged in the video may be those whose housings sit far outboard, since the outboard offset is what sets the free angle, or the narrowing may simply be more visible on a taller frame. The measurement of section 7.1 settles which, and until it has been made the length dependence should be regarded as an observation not yet established.

## 5. Why the legs swing so often

Section 4.3 gives the principal cause, that the limbs' speed is almost unpriced. Two contributing facts are recorded. The air time thresholds scale with the square root of the standing height on the dynamic similarity argument [9], so the brake is uniform across this population and cannot select a cadence per design. And a short policy step of 20 ms with an unpriced action rate admits a reactive controller, the regime that low frequency control was proposed to remove, a lower control rate yielding smoother and more robust locomotion on hardware [10], and the policy space regularisers of CAPS reaching the same end by pricing the change of action between neighbouring states [11].

## 6. The two proposals examined

### 6.1 A stronger abduction penalty

The proposal is right that the abduction term is the only term opposing the narrowing, and right that a joint space prior is less arbitrary than a Cartesian width floor, since it scales with each design's own geometry. It is mistaken in one respect. The term is not free of heuristics, its minimum being the generator's lateral offset, so raising it pulls each design toward a width set by its housings rather than letting the policy discover one. At -1.5 and at the present behaviour the term would cost 1.04 per second, 8.9 percent of the positive budget and 38 percent of all penalties. That would narrow the deviation, but it would leave the cause in place, an unpriced cadence, and it would tax with the same constant gradient the small lateral placements that the lateral command of up to 0.28 m/s and the push curriculum, now at 0.88 of its range, both require. The proposal is therefore supported as one arm of the plan, moved into `CoptRewardsCfg`, and better still in a squared form that charges sustained splay while leaving corrective placement nearly free.

### 6.2 A stronger orientation penalty

The proposal is not supported by the run. The orientation term costs 0.021 per second, the trunk being level to 8.3 degrees RMS including falls and pushes, so a threefold weight would add 0.042 per second against 11.8, a change the policy can satisfy without altering its stance. Its direction is also unfavourable. A narrow base reduces the roll moment each foot's ground force exerts about the centre of mass, so a stronger price on tilt rewards the narrow, quick stepping strategy as readily as it rewards a wide one. The canonical comparison confirms the weight is low, Isaac Lab's Go1 flat task carrying -2.5 against tracking at 1.5 (`IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go1/flat_env_cfg.py:18`, `go1/rough_env_cfg.py:56`) where this run carries -1.0 against 10, but a low weight on a term already near its minimum is not a cause. One run trained at -3.0, `quadruped_copt/2026-11-20_05-23-07`, but it also searched actuators over a wider box and raised the contact penalty, so it cannot isolate the effect. The roll and pitch rate term, tenfold below the canonical ratio, is the closer instrument and is listed as an optional arm.

## 7. Plan of action

The candidates are ordered by the evidence. Each is a single variable change against the run of section 2, to be read at the same iteration, and each sets its weights in `CoptRewardsCfg` so that the plain and HIM tasks keep their behaviour and the choice is recorded in the run's dumped `params/env.yaml`. Both GPUs were occupied by three training runs when this was written, so no candidate has been run.

### 7.1 C0, measure before changing anything, RUN 2026-11-26, results in section 8

Mechanism. A replay supplies the quantities the logs lack, the signed abduction angle, the stance width in the base frame, the cadence and the duty factor per design. The stance width must be rotated into the base yaw frame, since a world frame reading of the right axis is as wrong as the wrong axis, a lesson cluster 13 of `/ws/context/literature.md` records from a correction of 2026-08-07.

Implementation. Once a GPU is free, replay the base design and the best design of the latest checkpoint on flat ground at a fixed forward command, with the flags `play.py` defines (`../scripts/rsl_rl/play.py:16-120`).

```bash
cd /workspace/isaaclab && ./isaaclab.sh -p biped/scripts/rsl_rl/play.py \
  --task Isaac-Quadruped-Copt-MoRAL-Rough-v0 \
  --checkpoint_path /workspace/isaaclab/logs/rsl_rl/quadruped_copt/2026-11-25_07-05-47/model_2399.pt \
  --copt_baseline_design --flat_terrain --fixed_command 0.6 0.0 0.0 --num_envs 32 --headless
# then the same with --copt_best_design --copt_actuator_picks in place of --copt_baseline_design
```

Report from each dump the per leg signed abduction angle, the base frame lateral separation of the front pair and of the rear pair, the touchdowns per second per foot and the duty factor. `play.py` replays only the base and the best design, so a test of the leg length question needs either a replay of the longest and shortest individuals of a generation, which has no flag today, or a fixed design run on each.

Rationale. Section 4.4 left the length dependence unestablished and section 4.2 left the sign of the deviation inferred, and every candidate below should be judged against these four numbers rather than against the video.

### 7.2 C1, restore the energy term, WITHDRAWN 2026-11-26

Withdrawn at the user's direction, on the user's report that earlier experiments with this cost of transport led to very bad gaits. The local record agrees without isolating the cause. The only quadruped run that carried `rew_energy_cot`, `quadruped_flat/2026-10-21_11-13-05` at weight 2.5, trained with its rear thighs lifted and stretched behind it (`/ws/plans/quadruped_copt_improvement.md:17`, `:58`), and it carried the `leg_contact` termination at the same time, so the gait cannot be attributed to the energy term alone. The term was removed from `RewardsCfg` on 2026-10-22 (section 14 of [quadruped.md](quadruped.md)). The form also carries a hazard of its own, its denominator being the measured speed, so at low speed the exponential collapses toward zero unless the power does too, a pressure toward low power gaits at slow commands rather than toward a natural cadence at all speeds. The text below is retained as written so that the reasoning which proposed the arm survives.

Mechanism. `cost_of_transport_exp` returns the exponential of the negative absolute joint power over the measured forward and yaw speeds (`../environments/environments/tasks/locomotion/mdp/rewards.py:1164-1195`, the power from `joint_powers_l1` at `:1156`). A leg that cycles faster for the same speed spends more power per metre and earns less, which prices cadence directly [7][8]. A static holding torque does no work, so the term is neutral on the abduction load of section 4.1 and does not by itself push the stance in either direction.

Implementation. Add to `CoptRewardsCfg` after `rew_foot_clearance` (`base_env_cfg.py:1309`).

```python
    # Velocity normalised energy reward, Liang et al. arXiv 2403.20001 Eq. 4. Prices the
    # cadence the run of 2026-11-25_07-05-47 left unpriced. Weight 10 keeps the paper's ratio
    # of 1.0 to the linear tracking weight. See context/quadruped_copt_gait_improvement.md 7.2.
    rew_energy_cot = RewTerm(
        func=mdp.cost_of_transport_exp,
        weight=10.0,
        params={"sigma_lin": 1000.0, "sigma_ang": 500.0},
    )
```

Rationale. This is the one candidate the literature ties directly to the emergence of a natural gait [7] and to the suppression of bouncing at a measured weight [8]. Its weight follows section 13 of [quadruped.md](quadruped.md), which derived 10 from the paper's ratio against the same tracking weights this run carries, and 15 bounds it above, where the paper lost tracking accuracy [8]. That section measured the term near 0.81 on a bouncing gait, about 8 per second, so it enters as a large positive item and the tracking error should be watched.

### 7.3 C2, restore the action rate and smoothness prices, APPLIED 2026-11-26

Mechanism. The action rate and smoothness terms price the change of action between steps, the most direct price on a jittering, high cadence controller [11].

Implementation. Add to `CoptRewardsCfg`.

```python
    # The August values of this repository, a fifth of the legged_gym ratio to tracking at
    # this scale. See context/quadruped_copt_gait_improvement.md 7.3.
    pen_action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    pen_action_smoothness = RewTerm(func=mdp.ActionSmoothnessPenalty, weight=-0.075)
```

Rationale. At the present behaviour these cost 0.25 and 0.64 per second, 7.5 percent of the positive budget together, the canonical ratio of -0.1 being the ceiling should the first step prove too gentle. C1 and C2 act on the same cause by different means, the first through mechanical power and the second through the control signal, so they should be run as separate arms first and combined only after each has been read.

### 7.4 C3, the abduction penalty, scoped and squared, APPLIED 2026-11-26 AS C3b

Mechanism. A squared deviation charges a sustained splay of 0.287 rad at the rate the user's L1 weight of -1.5 does, and charges a corrective placement of 0.05 rad six times less, so it resists the drift toward the torque free stance while leaving lateral stepping, which lateral commands and pushes need, nearly free. This is the form Extreme Parkour uses [1].

Implementation. First return the shared `RewardsCfg` to the value the plain and HIM tasks trained under, at `base_env_cfg.py:1192`.

```python
        weight=-0.5,
```

Then add a new function to `../environments/environments/tasks/locomotion/mdp/rewards.py` immediately after `cost_of_transport_exp`. Isaac Lab ships only the L1 form (`IsaacLab/source/isaaclab/isaaclab/envs/mdp/rewards.py:180`), and no function of this name exists in the repository or in the velocity task's `mdp` that `mdp/__init__.py:1` re-exports, so nothing existing changes.

```python
def joint_deviation_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalise joint positions that deviate from the default one, squared.

    The hip_pos form of Extreme Parkour (arXiv 2309.14341). Against Isaac Lab's
    joint_deviation_l1 it charges a sustained excursion and leaves a small corrective one
    nearly free, the L1 gradient being constant. Isaac Lab's joint_deviation_l1 is left as
    it is, its constant gradient taxing corrective placement as heavily as splay.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(angle), dim=1)
```

And select it in `CoptRewardsCfg`, as arm C3b, or keep the L1 form at the user's weight as arm C3a.

```python
    # C3b. Squared abduction deviation, equal to L1 at -1.5 at the mean torque free angle
    # of 0.287 rad of generation 6, -1.5 / 0.287 = 5.2. Arm C3a keeps mdp.joint_deviation_l1
    # at -1.5. See context/quadruped_copt_gait_improvement.md 7.4.
    pen_abad_deviation = RewTerm(
        func=mdp.joint_deviation_l2,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".._hip_joint"])},
    )
```

Rationale. Section 6.1 supports the user's direction and objects only to its scope and its kernel. Scoping it to `CoptRewardsCfg` keeps the plain and HIM tasks comparable with their history, as the repository's change rules require, and the squared kernel removes the tax on corrective placement that an L1 weight tripled would impose. The defect left standing is the L1 form in the shared `RewardsCfg`, which the plain and HIM tasks continue to read.

### 7.5 C4, optional, the roll and pitch rate price

Mechanism. `ang_vel_xy_l2` prices the trunk's roll and pitch rate, which at 1.59 rad/s RMS is the jitter of section 4.3.

Implementation. `pen_ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.2)` in `CoptRewardsCfg`, a step of four toward the canonical ratio of -0.5 at this tracking scale.

Rationale. It would cost 0.50 per second at the present behaviour. It is listed after C1 to C3 because, like the orientation term, it can be satisfied by narrowing the base as well as by widening it, so its effect on the stance is not determined in advance and must be measured.

### 7.6 Candidates held back

A stronger orientation penalty is held back for the reasons of section 6.2, and should be revisited only if C1 to C3 leave a measurable tilt. A feet distance term is held back at the user's direction. Should every candidate above fail, the hinge least dependent on a tuned number is a floor at each design's own torque free width, twice the lateral position of its abduction axis, 0.107 to 0.114 m in generation 6, measured in the base frame and lateral only, the planar form being unable to regulate width (cluster 13 of `/ws/context/literature.md`). The commanded stance width and Raibert placement of Walk These Ways is the published alternative [12], at the cost of a phase clock and a gait command the configuration does not carry.

### 7.7 Order and reading

Decision of 2026-11-26. The user has chosen to apply only the abduction penalty increase of C3 and the action rate and smoothness prices of C2, C1 being withdrawn and C4 held back. The paragraph that follows is the order as first proposed.

Run C0 first, then C1, C2 and C3b as separate arms from the same seed to iteration 2400, the end of the first pretraining stretch the present run reached. Judge each by the four numbers of C0, by the per second budget of section 3.2 read from full resolution dumps rather than the TensorBoard interface, and by the tracking errors, which stood at 0.254 m/s and 0.228 rad/s at iteration 2390. Combine only the arms that improve both the stance and the cadence without degrading tracking.

## 8. The measurement C0 and the link length baseline, recorded 2026-11-26

### 8.1 What was replayed

Five replays of 32 environments were run on `isaac-lab-base-shreyas-gpu0` at the user's direction, with the source tree on `PYTHONPATH` so that the installed copies the concurrent trainings use were left untouched, and their launchers and statistics are kept at `artefacts/quadruped_copt-2026-10-26_04-55-55-c0-replays/` and `artefacts/quadruped_copt-2026-11-25_07-05-47-gait/c0/`. The link length baseline is run `quadruped_copt/2026-10-26_04-55-55`, which searches the four geometry parameters on fixed A1 actuators and whose `params/env.yaml` carries exactly the rewards, curriculum, events and commands of run `2026-11-25_07-05-47`, the two runs differing only in the design search, its actuator observation groups and the seed.

| Replay | Run and checkpoint | Design | Condition |
|---|---|---|---|
| A2 | `2026-10-26_04-55-55`, `model_18000.pt` | the CMA-ES best of generation 44, thigh and shank scales 0.842 and 0.752, bends -0.100 and -0.250 rad | flat, 0.6 m/s held, 1000 steps |
| B2 | the same | the training individual nearest the donor, generation 0 individual 9 | flat, 0.6 m/s held, 1000 steps |
| C | `2026-11-25_07-05-47`, `model_2399.pt` | the base design, A1 actuators | flat, 0.6 m/s held, 1000 steps |
| D2 | as A2 | as A2 | rough terrain, sampled commands, 3000 steps |
| E | as C | as C | rough terrain, sampled commands, 3000 steps |

Foot positions are not in the dump, so they were recovered in the trunk frame by MuJoCo forward kinematics of each replayed design's own MJCF from the logged joint angles, contact is a foot force above 1 N, and steps within 1 s of a reset and environments that terminate are excluded (`scripts/c0_stats.py`).

Three defects in the replay pathway had to be passed first, and each is recorded so that a later replay does not repeat it. `play.py` builds its networks from the task's registered agent configuration, so a run trained under `--design_search actuator_leg_geometry` failed to load, its first layer expecting the 60 channels of `actuatorRatioObs`, which the opt-in flag `--copt_run_obs_groups` now repairs by reading the run's own `params/agent.pkl` as `train.py` does on a resume. Run `2026-10-26_04-55-55` predates `designs/base_design.csv`, so a one row file of scales 1.0 and offsets 0.0 was written into its `designs/`. And today's builder, after the housing rules of 2026-11-16, emits for that run's best parameters a robot whose front thighs penetrate the trunk on 111 of 800 logged poses where the document the run trained on never comes within 9.8 mm (`scripts/thigh_trunk_overlap.py`), so the first replays A, B and D terminated on `base_contact` about every second step and are invalid. The opt-in flag `--copt_design_xml`, carried through the new `source_xml` argument of `FixedDesignGenerator` (`../co_optimisation/co_optimisation/runners/usd_generator.py`), spawns the run's own document instead, and A2, B2 and D2 used generation 44 individual 9, which matches the best parameters to 3e-4, and generation 0 individual 9. The builder's centimetre rounding of link lengths gives every neighbour of the best design the same document, so the substitution is exact to that rounding.

### 8.2 The measurements

| Quantity | A2 | B2 | C | D2 | E |
|---|---|---|---|---|---|
| Nominal stance width, m | 0.264 | 0.264 | 0.272 | 0.264 | 0.272 |
| Torque free stance width, m | 0.104 | 0.104 | 0.107 | 0.104 | 0.107 |
| Front stance width, mean, m | 0.231 | 0.240 | 0.281 | 0.233 | 0.223 |
| Rear stance width, mean, m | 0.265 | 0.277 | 0.085 | 0.279 | 0.159 |
| Abduction outward, FR FL RR RL, rad | -0.06 -0.07 0.00 0.02 | -0.02 -0.04 0.04 0.06 | 0.02 0.02 -0.25 -0.25 | -0.06 -0.07 0.04 0.07 | -0.06 -0.06 -0.15 -0.15 |
| Touchdowns per second per foot | 3.57 | 3.55 | 4.79 | 3.58 | 5.06 |
| Duty factor, front and rear | 0.28 and 0.28 | 0.29 and 0.29 | 0.34 and 0.50 | 0.28 and 0.29 | 0.34 and 0.41 |
| Median swing, s | 0.20 | 0.20 | 0.12 | 0.20 | 0.12 |
| Swings below the 0.15 s threshold | 0.0 | 0.001 | 0.991 | 0.004 | 0.943 |
| All four feet airborne | 0.427 | 0.403 | 0.016 | 0.416 | 0.158 |
| Forward speed, m/s | 0.60 | 0.73 | 0.67 | -0.02 | 0.13 |
| Roll and pitch rate RMS, rad/s | 0.52 | 0.82 | 1.08 | 0.61 | 1.10 |
| Tilt RMS, deg | 3.1 | 8.1 | 6.3 | 4.3 | 6.4 |
| Absolute joint power, W | 111 | 123 | 59 | 128 | 86 |

### 8.3 What the measurements establish

The narrowing is confined to the rear legs and it is the torque free stance of section 4.1. In replay C both rear abductions stand 0.25 rad inward, against the base design's free angle of 0.246 rad, so the rear feet stand beneath their abduction axes, 0.085 m apart against a nominal 0.272 m, while the front pair holds 0.281 m (`artefacts/quadruped_copt-2026-11-25_07-05-47-gait/c0/replay_C_flat06_t10s_40ms.jpg`). The rear legs also carry a duty factor of 0.50 against the front's 0.34, so the legs that bear load longest are the ones that settle where bearing load costs the abduction nothing, which is the mechanism of section 4.1 observed directly rather than inferred. On sampled commands over rough terrain the drift is smaller, 0.15 rad, the lateral and turning commands requiring the abduction for foot placement.

The narrowing occurs on the base design itself, the donor geometry with A1 actuators, so it is not a property of long legs. Section 4.4 left the length dependence unestablished, and the measurement now shows the behaviour on a design of nominal length, which places its cause in the policy trained across the actuator population rather than in any one geometry.

The link length baseline does not narrow. Its best design holds its rear feet at 0.265 m and its front at 0.231 m, and its donor like design at 0.277 and 0.240 m, the front abductions drifting inward by 0.02 to 0.07 rad and the rear outward by similar amounts. Because the two runs share every reward, the actuator search is the variable that admits the narrowing. The replays are at different stages, the baseline at iteration 18000 after CMA-ES and the current run at 2399 in its random phase, so the comparison of replays alone carries a training stage confound, and the matched iteration scalars remove it. At iteration 2400 the baseline's abduction term cost 0.120 per second against 0.348, its roll and pitch rate term 0.054 against 0.126, and its `feet_air_time` stood at +0.162 against -0.140, so the baseline was already wider, steadier and slower stepping at the same point in training.

The cadences differ in kind rather than in degree. The baseline runs a flying trot, every foot touching down 3.57 times per second, a duty factor of 0.28, all four feet airborne 42 per cent of the time and a swing locked at 0.20 s, which is above the air time threshold and so paid for by it, and at the cost of 111 to 128 W. The current run steps faster, 4.8 to 5.1 times per second, almost never leaves the ground with all four feet, and swings for 0.12 s, so that 94 to 99 per cent of its swings fall below the threshold and are charged by the air time term, which it accepts. It spends half the power of the baseline and rocks twice as fast in roll and pitch. Neither gait is the natural walk or trot the user wants, the baseline bounding and the current run shuffling, and the baseline's flight phase repeats the bouncing gait of section 13 of [quadruped.md](quadruped.md), whose flight fraction was 34.5 per cent.

### 8.4 Consequences for the plan

The measurement confirms the mechanism the abduction penalty acts on and moves the cause of its being reached from the reward to the actuator search. Under the squared term of C3 at -5.0, the rear stance of replay C would cost 0.31 per second per leg against 0.125 under the L1 term at -0.5, a price the policy did not face in the run measured. The action rate and smoothness prices of C2 act on the cadence of both runs, the baseline's included. Two questions the measurement raises are left open. Whether the actuator population drives the narrowing through its mass spread, through the observation groups or through the weaker abduction servos of the lighter picks is not separated by these replays. And a replay of the baseline at a checkpoint near iteration 2400, `model_2000.pt` or `model_3000.pt` of `2026-10-26_04-55-55`, would remove the training stage confound from the replays themselves and was not run, the user having asked for GPU 0 to be freed.

## 9. Conclusion

The narrow stance has a mechanical source and an economic one. Every design's foot stands outboard of its abduction axis, so its natural stance is wider than its mechanics prefer and the inward drift meets a falling load, while the only term resisting that drift is an L1 pull toward a width set by the actuator housings. The policy has accepted the drift because it balances by frequent, quick foot placement rather than by a base of support, a strategy that nothing in the reward prices, the energy term having gone and the action terms standing tenfold below the canonical ratio. The user's abduction proposal acts on the symptom and is worth an arm in a scoped, squared form. The orientation proposal acts on a term already near its minimum, and in a direction that favours the narrow strategy. The cause is best met by pricing the cadence, through the energy term and the action rate. The claim that long legs narrow more is not supported by any quantity the run logs, and the replay of section 7.1 is the measurement that settles it.

Addition of 2026-11-26, after C0. The replays of section 8 settle the length question in the negative and the mechanism in the affirmative. The current run's base design stands its rear feet beneath their abduction axes, at the torque free angle to within 0.004 rad, while the link length baseline, trained under identical rewards on fixed actuators, keeps its nominal stance. The narrowing is therefore admitted by the actuator search rather than by long legs or by any reward weight, and the abduction and action prices the user has applied, C3 and C2, are the measures that act on it within the reward.

## 10. Notation

| Symbol | Meaning | Unit | Introduced |
|---|---|---|---|
| d_y | Lateral offset of a foot outboard of its abduction axis at zero joint angles | m | 4.1 |
| h | Depth of a foot below its abduction axis at zero joint angles | m | 4.1 |
| θ_free | Inward abduction placing the foot directly beneath its axis, atan(d_y / h) | rad | 4.1 |
| Kp | Proportional gain of the abduction servo | N m/rad | 4.1 |

## 11. Bibliography

Author initials and volume numbers are given only where the retrieved record stated them, and omitted otherwise.

1. Cheng, Shi, Agarwal, Pathak. Extreme Parkour with Legged Robots. ICRA 2024. arXiv:2309.14341.
2. Kuo. Stabilization of Lateral Motion in Passive Dynamic Walking. The International Journal of Robotics Research, 1999. DOI 10.1177/02783649922066655.
3. Bauby, Kuo. Active control of lateral balance in human walking. Journal of Biomechanics, 2000. DOI 10.1016/S0021-9290(00)00101-9.
4. Dingwell, Cusumano. Humans use multi-objective control to regulate lateral foot placement when walking. PLoS Computational Biology, 2019. DOI 10.1371/journal.pcbi.1006850.
5. Donelan, Kram, Kuo. Mechanical and metabolic determinants of the preferred step width in human walking. Proceedings of the Royal Society of London, Series B, Biological Sciences, 2001. DOI 10.1098/rspb.2001.1761.
6. Rudin and colleagues. Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning. CoRL 2021. arXiv:2109.11978, the full author list as registered in cluster 15 of `/ws/context/literature.md`.
7. Fu, Kumar, Malik, Pathak. Minimizing Energy Consumption Leads to the Emergence of Gaits in Legged Robots. CoRL 2021. arXiv:2111.01674.
8. Liang, Sun, Zhu, Zhang, Xiong, Wang, Li, Sreenath, Tomizuka. Adaptive Energy Regularization for Autonomous Gait Transition and Energy-Efficient Quadruped Locomotion. arXiv:2403.20001, no peer reviewed venue stated by the retrieved record.
9. Alexander and Jayes. A Dynamic Similarity Hypothesis for the Gaits of Quadrupedal Mammals. Journal of Zoology 201(1), 1983. DOI 10.1111/j.1469-7998.1983.tb04266.x.
10. Gangapurwala, Campanaro, Havoutis. Learning Low-Frequency Motion Control for Robust and Dynamic Robot Locomotion. arXiv:2209.14887, 2022, the venue not stated by the arXiv record.
11. Mysore, Mabsout, Mancuso, Saenko. Regularizing Action Policies for Smooth Control with Reinforcement Learning. ICRA 2021. arXiv:2012.06644.
12. Margolis, Agrawal. Walk These Ways, Tuning Robot Control for Generalization with Multiplicity of Behavior. CoRL 2022. arXiv:2212.03238.

## 12. Outcome of C2 and C3b, recorded 2026-11-27

Run `quadruped_copt/2026-11-26_07-19-34` trained the actuator search with C2 and C3b applied and with 64 designs over 4096 environments in place of 80 over 6400, nothing else differing from the run of section 2. It is investigated in full in `/ws/plans/quadruped_copt_improvement3.md`, and its evidence is at `/ws/context/artefacts/quadruped_copt-2026-11-26_07-19-34-pronk/`. The findings that bear on this document are recorded here so that the arms of section 7 are not read without them.

C3b removed the narrowing of section 8. The replays of the new policy hold their rear abduction within 0.03 rad of nominal on every design. The gait changed in kind, however, from the trot with a dragging rear of replay C, its diagonal contact correlations +0.74 and +0.69, to a bound, the two front feet and the two rear feet each landing together with a correlation of +0.91 to +0.97 and the pairs in antiphase, and a roll and pitch rate of 2.6 to 3.0 rad/s RMS against the 1.08 of replay C. The bound is present at iteration 1999 and on light, heavy and donor designs alike.

The bound is not the optimum of the reward C2 and C3b define. Repriced under those weights from the dumped joint angles and raw actions, the link length run's trot at iteration 2000 earns 14.96 per second on the donor against 14.19 for the new policy's bound at iteration 1999, a margin the old weights put at 0.98. C2 and C3b therefore narrowed the trot's advantage by a fifth without reversing it. The roll and pitch rate term, the C4 of section 7.5 held back on 2026-11-26, costs that bound 0.41 per second and the trot 0.007, and is the arm the plan now places first.

The air time deficit of section 3.2 is older than C2 and C3b. `feet_air_time` is negative in every generation of both actuator runs and positive from generation 1 of the link length run, so the actuator search, not the abduction or action price, keeps it below zero.

The replay pathway gained one opt-in flag, `--dump_policy_io` of `../scripts/rsl_rl/play.py`, which also dumps the critic's value, the estimator's output and target and the observation groups of the actor and estimator. Two defects of the pathway were met. The run's own `designs/base_design.xml` fails the nominal pose check of `apply_standing_height` by 4.6 mm, so its donor must be emitted by the builder from `designs/base_design.csv`. And the link length run's policy terminates on base contact at almost every step on every document today's builder emits, the defect section 8.1 recorded for its best design holding for its donor too, so it can be replayed only on a document it emitted itself, such as `copt_usds/gen_0000/individual_0009.xml`.

Addition of 2026-11-27, the run of section 2 replayed at every checkpoint. Replays R11 to R15 of `/ws/plans/quadruped_copt_improvement3.md` section 3.6 read `model_799.pt` to `model_2399.pt` on the donor. The trot was in place by iteration 799, its diagonals at +0.75, with all four feet airborne 14 per cent of the time and the rear abduction already 0.33 rad inward. By iteration 2399 the flight phase had fallen to 2 per cent, the rear pair's correlation from -0.57 to -0.92, the replay's air time from +0.003 to -0.17 per second and the roll and pitch rate had risen from 0.67 to 1.08 rad/s. The narrowing of section 8 and the shuffle of section 8.3 thus formed in the first two generations and deepened after, rather than emerging late. Repriced on the donor, this narrow trot earns less than the bound of run `2026-11-26_07-19-34` under both the weights of section 2 and those of C2 and C3b, by 0.41 and 0.82 per second, and both earn less than the link length run's flying trot.

Second addition of 2026-11-27, the canonical ratios and the separation of each term. `RewardsCfg` copied `legged_gym`'s vertical velocity, roll and pitch rate and joint acceleration prices, -2.0, -0.05 and -2.5e-7 against a tracking weight of 1.0 (`/ws/external/legged_gym/legged_gym/envs/base/legged_robot_config.py:133-140`), while raising the tracking weight to 10 (`../environments/environments/tasks/locomotion/cfg/quadruped/base_env_cfg.py:1156-1182`), so all three stand tenfold below their canonical ratio, not the roll and pitch rate alone as section 7.5 recorded. Both frameworks multiply every weight by the step, so the ratios compare. Read term by term on the donor replays, the vertical velocity costs the link length run's flying trot more than the bound or the narrow trot, 0.140 per second against 0.042 and 0.038, its flight phase moving the trunk at 0.27 m/s RMS, and at matched iterations so does the joint acceleration, 0.153 against 0.076 and 0.125, which corrects the reading of section 12 that the flying trot wins on every term C2 and C3b leave unchanged. It wins on the roll and pitch rate, the landing velocity and the air time (`/ws/context/artefacts/quadruped_copt-2026-11-26_07-19-34-pronk/reprice_arms.txt`). The agent configuration's `empirical_normalization` has never reached the co-optimisation policy, since `CoptOnPolicyRunner` falls back to it only when the policy's own normalisation fields are None (`../co_optimisation/co_optimisation/runners/copt_on_policy_runner.py:560-573`) and they arrive as empty dictionaries from their unset default (`params/copt_agent.yaml:33-34` of the run), a defect left standing and recorded in section 4.8 of `/ws/plans/quadruped_copt_improvement3.md`.

Addition of 2026-11-30. The replays of section 8 were run with `play.py` flags since removed, `--copt_design_xml`, `--copt_run_obs_groups`, `--dump_policy_io` and `--flat_terrain`. A replay now names the run's design search with `--design_search`, logs the policy's outputs on every step without a flag, and keeps the task's terrain and rewards, so the replays of that section cannot be repeated with their own commands, as section 25 of `/ws/context/copt.md` records.
