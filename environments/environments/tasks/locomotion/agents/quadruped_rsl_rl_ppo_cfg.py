from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlSymmetryCfg,
)

from environments.tasks.locomotion.mdp.symmetry.quadruped import (
    compute_symmetric_states as quadruped_compute_symmetric_states,
)
from environments.utils.wrappers.rsl_rl.rl_mlp_cfg import (
    EncoderCfg,
    RslRlPpoAlgorithmMlpCfg,
)


# Mirrors SF_TRON1AFlatPPORunnerCfg exactly, differing only in experiment_name. The
# policy and algorithm hyperparameters are deliberately identical to the biped's so
# that a difference between the two robots' learning curves is attributable to the
# robot and the reward set rather than to the optimiser.
@configclass
class PFQuadrupedPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 25
    max_iterations = 30000
    save_interval = 500
    experiment_name = "quadruped_flat"
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmMlpCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            data_augmentation_func=quadruped_compute_symmetric_states,
            mirror_loss_coeff=0.5,
        ),
    )
    encoder = EncoderCfg(
        output_detach=True,
        num_output_dim=19,
        hidden_dims=[1024, 512, 256, 128],
        activation="elu",
        orthogonal_init=False,
    )


@configclass
class PFQuadrupedCoptPPORunnerCfg(PFQuadrupedPPORunnerCfg):
    """The true morphology read by the actor directly, no estimator, for CoptActorCritic."""

    experiment_name: str = "quadruped_copt_direct"
    max_iterations: int = 45000
    obs_groups: dict[str, list[str]] = {
        "policy": ["policy", "morphologyObs"],
        "critic": ["critic"],
    }
    # Unused by CoptActorCritic, read unconditionally by CoptOnPolicyRunner.__init__.
    encoder = EncoderCfg(
        output_detach=True,
        num_output_dim=19,
        hidden_dims=[1024, 512, 256],
        activation="elu",
        orthogonal_init=False,
    )


# The co-optimisation runner reads obs_groups to decide which observation groups feed
# the actor, the critic, the estimator input and the estimator regression target, at
# copt_actor_critic.py. Identical to the biped's SFCoptMorALRunnerCfg, the actor
# reading no true morphology, which hardware does not provide.
@configclass
class PFQuadrupedCoptMorALPPORunnerCfg(PFQuadrupedPPORunnerCfg):
    experiment_name: str = "quadruped_copt"
    max_iterations: int = 45000
    obs_groups: dict[str, list[str]] = {
        "policy": ["policy"],
        "critic": ["critic"],
        "encoderIn": ["policy"],
        "gtEncoderOut": ["morphologyObs"],
    }
    encoder = EncoderCfg(
        output_detach=True,
        num_output_dim=19,
        hidden_dims=[1024, 512, 256],
        activation="elu",
        orthogonal_init=False,
    )


@configclass
class PFQuadrupedCoptALLPPORunnerCfg(PFQuadrupedCoptPPORunnerCfg):
    """PFQuadrupedCoptPPORunnerCfg for the actuator and link length search, the actor reading the actuator as the
    log of its values over the reference actuator's, actuatorRatioObs, beside the true morphology, and the critic
    reading the same group."""

    obs_groups: dict[str, list[str]] = {
        "policy": ["policy", "morphologyObs", "actuatorRatioObs"],
        "critic": ["critic", "actuatorRatioObs"],
    }


@configclass
class PFQuadrupedCoptMorALALLPPORunnerCfg(PFQuadrupedCoptMorALPPORunnerCfg):
    """PFQuadrupedCoptMorALPPORunnerCfg for the actuator and link length search, the actor and the critic reading the
    actuator as the log of its values over the reference actuator's, actuatorRatioObs, and the estimator regressing
    the morphology alone."""

    obs_groups: dict[str, list[str]] = {
        "policy": ["policy", "actuatorRatioObs"],
        "critic": ["critic", "actuatorRatioObs"],
        "encoderIn": ["policy"],
        "gtEncoderOut": ["morphologyObs"],
    }


@configclass
class PFQuadrupedCoptAGLLPPORunnerCfg(PFQuadrupedCoptALLPPORunnerCfg):
    """PFQuadrupedCoptALLPPORunnerCfg for the actuator, gain and link length search, the actor and the critic
    also reading actuatorGainObs, each joint's stiffness and damping as the log of the searched gain scale."""

    obs_groups: dict[str, list[str]] = {
        "policy": ["policy", "morphologyObs", "actuatorRatioObs", "actuatorGainObs"],
        "critic": ["critic", "actuatorRatioObs", "actuatorGainObs"],
    }


@configclass
class PFQuadrupedCoptMorALAGLLPPORunnerCfg(PFQuadrupedCoptMorALALLPPORunnerCfg):
    """PFQuadrupedCoptMorALALLPPORunnerCfg for the actuator, gain and link length search, the actor and the critic
    also reading actuatorGainObs, each joint's stiffness and damping as the log of the searched gain scale. The estimator still regresses the morphology alone."""

    obs_groups: dict[str, list[str]] = {
        "policy": ["policy", "actuatorRatioObs", "actuatorGainObs"],
        "critic": ["critic", "actuatorRatioObs", "actuatorGainObs"],
        "encoderIn": ["policy"],
        "gtEncoderOut": ["morphologyObs"],
    }


# The agent configuration of each design search, keyed by the class a co-optimisation task registers. Read by
# scripts/rsl_rl/train.py, which selects by --design_search.
COPT_RUNNER_CFG_BY_DESIGN_SEARCH: dict[type, dict[str, type]] = {
    PFQuadrupedCoptPPORunnerCfg: {
        "leg_geometry": PFQuadrupedCoptPPORunnerCfg,
        "actuator_leg_geometry": PFQuadrupedCoptALLPPORunnerCfg,
        "actuator_gain_leg_geometry": PFQuadrupedCoptAGLLPPORunnerCfg,
    },
    PFQuadrupedCoptMorALPPORunnerCfg: {
        "leg_geometry": PFQuadrupedCoptMorALPPORunnerCfg,
        "actuator_leg_geometry": PFQuadrupedCoptMorALALLPPORunnerCfg,
        "actuator_gain_leg_geometry": PFQuadrupedCoptMorALAGLLPPORunnerCfg,
    },
}
