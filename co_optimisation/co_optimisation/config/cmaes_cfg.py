"""Configuration of the design search and the co-optimisation loop of a run.

Dumped to <experiment_dir>/params/cmaes.yaml and cmaes.pkl by scripts/rsl_rl/train.py, and
restored from cmaes.pkl when a run is resumed, so that a run continues under the configuration
it began with. See plans/copt_training_refinement.md.
"""

from __future__ import annotations

import copy

from isaaclab.utils import configclass


@configclass
class CMAESCfg:
    """Every setting of the design search and of the runner's co-optimisation loop.

    The values are those every djinn launch of a co-optimisation run used before 2026-10-28.
    The tolerances and the fine-tune are None, so CMA-ES keeps pycma's defaults and the run
    trains to max_iterations. The robot subclasses set both.
    """

    design_search: str = "leg_geometry"
    """The co-optimisation type, one of four.

    "leg_geometry" searches the link length scales and the nominal pose offsets, by CMA-ES after a
    random phase whose prior widens from the donor to the full box.

    "actuator_leg_geometry" searches the link lengths and joint offsets together with the actuator of
    every joint group, by CatCMAwM.

    "actuator_gain_leg_geometry" searches the link lengths, joint offsets and the actuator selections and
    the stiffness and damping scale of every joint group, by the same CatCMAwM.

    "actuator" searches the actuator of every joint group together with the gain scales param_ranges names,
    by CatCMAwM on the baseline's link lengths and pose, and requires param_ranges to name gain scales alone,
    at least one, which train.py checks.

    Each family's class of a design search is
    chosen by scripts/rsl_rl/train.py --design_search through CMAES_CFG_BY_DESIGN_SEARCH"""

    num_individuals: int = 80
    """Designs per generation, which must divide the scene's num_envs."""

    ea_update_interval: int = 400
    """Policy iterations between design generations."""

    ea_late_start: int = 6000
    """Iteration at which the random phase hands over to CMA-ES."""

    param_ranges: dict = {
        "thigh_length_scale": ("scale", (0.75, 1.25)),
        "shank_length_scale": ("scale", (0.75, 1.25)),
        "thigh_bend_offset": ("offset", (-0.10, 0.10)),
        "knee_bend_offset": ("offset", (-0.25, 0.25)),
    }
    """The searched parameters and their ranges, in the form usd_generator.DEFAULT_PARAM_RANGES takes.
    Its keys alone decide what is searched, a geometry key left out keeping the baseline's value. A gain
    scale of usd_generator.GAIN_PARAM_KEYS, such as "knee_damping_scale", scales the baseline's gain of 
    that joint group where named, and one naming a field the robot's specification lacks raises."""

    sigma0: float = 0.25
    """Initial step size of CMA-ES in the unit box, the continuous block's initial scale once CMA-ES begins."""

    geometry_scale_start: float = 0.05
    """The continuous block's initial scale in the random phase, the share of each param_ranges half-width
    about the initial design that generation 0 draws from, widening linearly to the whole box at the
    random phase's last generation. 0.05 is every run before 2026-11-25. See /ws/plans/copt_improvement.md."""

    pick_scale_start: float = 0.05
    """The categorical block's initial scale in the random phase, the share of each joint group's actuator
    shelf, nearest to the baseline's pick, that generation 0 draws from, widening linearly to the whole
    shelf at the random phase's last generation. 0.05 gives generation 0 the baseline's actuators alone,
    as every run before 2026-11-25, and 1.0 the whole shelf from generation 0. Categorical searches only."""

    pick_prior_baseline: float = 0.5
    """The categorical block's initial scale once CMA-ES begins, the probability CatCMAwM's initial
    distribution gives each group's baseline pick, the rest shared evenly by the other entries. 0.5 is
    every run before 2026-11-25, and 1 / (shelf size) a uniform start. Categorical searches only."""

    reference_actuators: dict = {}
    """The reference actuator of every joint group, by catalogue name, against which the actuator observation
    actuatorRatioObs expresses each pick as the natural log of its value over the reference's, for the effort
    limit, velocity limit and housing mass, radius and length. Every pick, the reference's included, carries the
    reference's values as "reference_<key>" in its actuator parameters and design record. Empty, the default,
    attaches no reference, so actuatorRatioObs reads 0."""

    pick_schedule: str = "nearest"
    """How the random phase widens each joint group's actuator choice. "nearest", the default, draws from the
    share pick_scale_start of the shelf nearest the baseline's pick by actuator_distance, widening to
    the whole shelf. "window_from_reference" ranks the distinct actuators the filters admit by the log
    of their effort limit over the reference_actuators entry's, starts from the reference and the pick_start_count - 1
    ranks just above it, and widens the window both ways, upward to the strongest and downward to the weakest, to
    every admissible rank at the random phase's last generation, ignoring pick_scale_start. It requires
    reference_actuators. Categorical searches only. """

    pick_start_count: int = 3
    """The ranks of the starting window of pick_schedule "window_from_reference", the reference included."""

    seed: int = 42
    """Seed of the CMA-ES strategy."""

    late_start_prior_divisor: int = 64
    """The random phase draws num_envs // late_start_prior_divisor designs per generation."""

    max_cma_iter: int | None = None
    """Generation cap of CMA-ES. None derives (max_iterations - ea_late_start) / ea_update_interval."""

    tolx: float | None = None
    """Largest sampling std in the unit box at which CMA-ES stops. None keeps pycma's 1e-11."""

    tolfun: float | None = None
    """Current and historic fitness range at which CMA-ES stops. None keeps pycma's 1e-11."""

    tolfunhist: float | None = None
    """Range of the best fitness over the last 10 + 30 N / popsize generations at which CMA-ES stops.
    None keeps pycma's 1e-12."""

    finetune_iterations: int | None = None
    """Iterations trained on the distribution mean once CMA-ES terminates, after which training
    ends. None trains on to max_iterations on the last population."""

    tolcat: float | None = None
    """The categorical searches only, the largest gap between each actuator group's likeliest pick and
    the probability CatCMAwM's margin lets it reach at which the actuator choice counts as settled, which
    with tolx stops the search. None never counts it settled, leaving maxiter, tolfun and tolfunhist."""

    randomise_before_late_start: bool = True
    """Swap the design population at every generation of the random phase."""

    reinit_lr_each_generation: bool = True
    """Re-initialise the learning rate at every generation of the random phase."""

    eval_duration_s: float = 4.0
    """Horizon of the controlled evaluation of a generation."""

    eval_seed: int = 42
    """Seed of the Latin hypercube of commands the evaluation draws."""

    shank_foot_gap: float | None = None
    """Quadruped only, the gap in metres between each shank's collision box and its foot sphere.
    None keeps the box reaching the sphere's centre."""

    filters: list = []
    """The design filters every population passes before it is converted, each a key of
    co_optimisation.utils.filters.FILTERS, such as "StandingFilter", or a "module:Class" path to a
    FilterBase subclass. Empty, the default, filters nothing."""

    filter_params: dict = {}
    """Keyword arguments of each filter, keyed as filters names it. A filter left out takes its defaults."""


# StandingFilter at the defaults of plans/design_filtering.md section 2.5, written out so that params/cmaes.yaml
# records them.
_STANDING_FILTER_PARAMS: dict = {
    "num_positions": 16,
    "num_torques": 16,
    "max_failure_fraction": 0.25,
    "position_fraction": 0.25,
    "torque_fraction": [0.5, 1.0],
    "soft_limit_factor": 0.9,
    "seed": 0,
}


@configclass
class BipedLLCMAESCfg(CMAESCfg):
    """The TRON1 solefoot biped's link length search, tasks Isaac-Limx-SF-Copt-*. Tolerances of
    plans/copt_training_refinement.md section 3.9 and the standing filter."""

    tolx: float | None = 0.02
    tolfun: float | None = 0.8
    tolfunhist: float | None = 0.8
    finetune_iterations: int | None = 400
    tolcat: float | None = 0.05
    filters: list = ["StandingFilter"]
    filter_params: dict = {"StandingFilter": dict(_STANDING_FILTER_PARAMS)}
    design_search: str = "leg_geometry"
    num_individuals: int = 80


@configclass
class BipedALLCMAESCfg(BipedLLCMAESCfg):
    """The biped's actuator and link length search. ActuatorAdequacyFilter scores the four joint classes against the
    environment's stiffness, environments/assets/config/solefoot_identified_cfg.py, with thresholds calibrated
    against training runs over the box below. The abduction and hip loads do not vary with the geometry, so their
    0.10 holds over any box. The knee load grows with the leg length and lean, and 0.50 admits every link length
    design of the TRON1 knee while refusing the knee loads at which trained designs lost fitness and survival, so
    at the longest legs of the box the search must pick a stronger knee than the TRON1's.
    """

    param_ranges: dict = {
        "thigh_length_scale": ("scale", (0.5, 1.5)),
        "shank_length_scale": ("scale", (0.5, 1.5)),
        "thigh_bend_offset": ("offset", (-0.3, 0.3)),
        "knee_bend_offset": ("offset", (-0.5, 0.5)),
    }

    filters: list = ["StandingFilter", "ActuatorAdequacyFilter"]
    filter_params: dict = {
        "StandingFilter": dict(_STANDING_FILTER_PARAMS),
        "ActuatorAdequacyFilter": {
            "stiffness": {"abad": 55.0, "hip": 80.0, "knee": 60.0, "ankle": 10.0},
            "peak_factor": 2.0,  # single support, the whole weight on one foot
            "max_peak_load": {"abad": 0.10, "hip": 0.10, "knee": 0.50},
            "min_velocity": {"abad": 10.0, "hip": 10.0, "knee": 12.0, "ankle": 20.0},
        },
    }
    design_search: str = "actuator_leg_geometry"
    # Generation 0 draws from the TRON1 reference and the admissible actuators just above it, 3 at the abduction,
    # hip and ankle and 2 at the knee, widening both ways. /ws/plans/copt_improvement.md section 7.4.
    pick_schedule: str = "window_from_reference"
    # The baseline TRON1 actuators are the reference of the log scaled actuator observation.
    reference_actuators: dict = {
        "abad": "TRON1-ABAD",
        "hip": "TRON1-HIP",
        "knee": "TRON1-KNEE",
        "ankle": "TRON1-ANKLE",
    }

    num_individuals: int = 64

    ea_late_start: int = 7500


# The servo gain scales of the actuator, gain and link length searches, multiplying the baseline specification's
# <group>_stiffness and <group>_damping, DesignSpec's own fields and not the picked actuator's. The window is wide
# enough that CMA-ES does not push a gain to its bounds.
_GAIN_SCALE_RANGES: dict = {
    f"{group}_{gain}_scale": ("scale", bounds)
    for group in ("abad", "hip", "knee", "ankle")
    for gain, bounds in (("stiffness", (0.25, 2.5)), ("damping", (0.25, 2.5)))
}


@configclass
class BipedAGLLCMAESCfg(BipedALLCMAESCfg):
    """BipedALLCMAESCfg with the stiffness and damping scale of every joint group searched beside the actuator picks
    and the link lengths, by the same CatCMAwM continuous block. The scales reach the actuators through
    _actuator_params and apply_actuator_params and need no other change, co_optimisation/runners/usd_generator.py
    GAIN_PARAM_KEYS. ActuatorAdequacyFilter still scores the environment's stiffness, not the searched one.
    """

    param_ranges: dict = {**BipedALLCMAESCfg().param_ranges, **_GAIN_SCALE_RANGES}
    design_search: str = "actuator_gain_leg_geometry"


@configclass
class QuadrupedLLCMAESCfg(CMAESCfg):
    """The quadruped's link length search, tasks Isaac-Quadruped-Copt-*. Tolerances of
    plans/copt_training_refinement.md section 3.9."""

    # 64 designs of 64 environments over QuadrupedPFCoptEnvCfg's 4096 in the CMA-ES phase, as the random phase's
    # 4096 // late_start_prior_divisor, CMAESCfg's 80 not dividing 4096. QuadrupedALLCMAESCfg and
    # QuadrupedAGLLCMAESCfg inherit it.
    num_individuals: int = 64
    tolx: float | None = 0.035
    tolfun: float | None = 0.15
    tolfunhist: float | None = 0.15
    finetune_iterations: int | None = 400
    tolcat: float | None = 0.05
    shank_foot_gap: float | None = 0.001
    param_ranges: dict = {
        "thigh_length_scale": ("scale", (0.65, 1.35)),
        "shank_length_scale": ("scale", (0.65, 1.35)),
        "thigh_bend_offset": ("offset", (-0.25, 0.25)),
        "knee_bend_offset": ("offset", (-0.35, 0.35)),
    }
    ea_late_start: int = 9000
    design_search: str = "leg_geometry"


@configclass
class QuadrupedALLCMAESCfg(QuadrupedLLCMAESCfg):
    """The quadruped's actuator and link length search, with ActuatorAdequacyFilter at the thresholds of
    /ws/plans/quadruped_copt_improvement2.md section 6.1. The stiffness is the environment's,
    environments/assets/config/quadruped_identified_cfg.py, and must follow it."""

    filters: list = ["ActuatorAdequacyFilter"]
    filter_params: dict = {
        "ActuatorAdequacyFilter": {
            "stiffness": {"abad": 40.0, "hip": 40.0, "knee": 50.0},
            "peak_factor": 3.141592653589793,  # pi / (8 beta) / 0.25 at a trot duty factor beta of 0.5
            "max_peak_load": {"abad": 1.0, "hip": 1.0, "knee": 1.0},
            "max_sag_rad": {"hip": 0.10, "knee": 0.16},
            "min_velocity": {"abad": 8.5, "hip": 8.5, "knee": 15.0},
        },
    }
    design_search: str = "actuator_leg_geometry"
    # 64 designs of 64 environments over QuadrupedPFCoptEnvCfg's 4096, as BipedALLCMAESCfg.
    num_individuals: int = 64
    # Generation 0 draws from the A1 reference and the admissible actuators just above it, 3 per joint, the twins
    # A1-ABAD and A1-HIP counting as one, widening both ways
    pick_schedule: str = "window_from_reference"
    # The baseline A1 actuators are the reference of the log scaled actuator observation.
    reference_actuators: dict = {"abad": "A1-ABAD", "hip": "A1-HIP", "knee": "A1-KNEE"}


@configclass
class QuadrupedAGLLCMAESCfg(QuadrupedALLCMAESCfg):
    """QuadrupedALLCMAESCfg with the stiffness and damping scale of each of its three joint groups searched, as
    BipedAGLLCMAESCfg. The ankle scales are left out, the quadruped having no ankle, which the generator would
    refuse. ActuatorAdequacyFilter's sag test, max_sag_rad, divides by the environment's stiffness and so
    underestimates the sag of a design whose stiffness scale is below 1, a defect left standing.
    """

    param_ranges: dict = {
        **QuadrupedALLCMAESCfg().param_ranges,
        **{k: v for k, v in _GAIN_SCALE_RANGES.items() if not k.startswith("ankle_")},
    }
    design_search: str = "actuator_gain_leg_geometry"


# The configuration of every design search of each family, as scripts/rsl_rl/train.py selects it by --design_search.
CMAES_CFG_BY_DESIGN_SEARCH: dict[str, dict[str, type[CMAESCfg]]] = {
    "biped": {
        "leg_geometry": BipedLLCMAESCfg,
        "actuator_leg_geometry": BipedALLCMAESCfg,
        "actuator_gain_leg_geometry": BipedAGLLCMAESCfg,
    },
    "quadruped": {
        "leg_geometry": QuadrupedLLCMAESCfg,
        "actuator_leg_geometry": QuadrupedALLCMAESCfg,
        "actuator_gain_leg_geometry": QuadrupedAGLLCMAESCfg,
    },
}

# The design search a launch without --design_search takes, the default of both families before the refactor.
DEFAULT_DESIGN_SEARCH: str = "actuator_leg_geometry"

# Each family's configuration under DEFAULT_DESIGN_SEARCH, kept for co_optimisation/tests/sim_filter_data_check.py.
CMAES_CFG_BY_FAMILY: dict[str, type[CMAESCfg]] = {
    family: by_search[DEFAULT_DESIGN_SEARCH]
    for family, by_search in CMAES_CFG_BY_DESIGN_SEARCH.items()
}

# The names before the refactor, kept so that params/cmaes.pkl of a run begun under them still unpickles. A pickled
# instance restores its own field values, so the alias decides no value of a resumed run.
BipedCMAESCfg = BipedALLCMAESCfg
QuadrupedCMAESCfg = QuadrupedALLCMAESCfg


def without_termination(cfg: CMAESCfg) -> CMAESCfg:
    """A copy of *cfg* without the tolerances and the fine-tune, for a run begun before params/cmaes.pkl existed."""
    legacy = copy.deepcopy(cfg)
    legacy.tolx = None
    legacy.tolfun = None
    legacy.tolfunhist = None
    legacy.finetune_iterations = None
    return legacy
