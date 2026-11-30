import os

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)

from environments.tasks.locomotion.mdp.symmetry.brs import (
    compute_symmetric_states as brs_compute_symmetric_states,
)
from environments.tasks.locomotion.mdp.symmetry.kscale import (
    compute_symmetric_states as kscale_compute_symmetric_states,
)
from environments.tasks.locomotion.mdp.symmetry.tron1 import (
    compute_symmetric_states as tron1_compute_symmetric_states,
)
from environments.utils.wrappers.rsl_rl.rl_mlp_cfg import (
    EncoderCfg,
    RslRlPpoAlgorithmMlpCfg,
)

robot_type = os.getenv("ROBOT_TYPE")


# Isaac Lab original RSL-RL configuration
@configclass
class PFPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 500
    experiment_name = "pf_flat"
    empirical_normalization = False
    # encoder_class_name = "MLP_Encoder"
    # policy_class_name = "ActorCritic"
    # algorithm_class_name = "PPO"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


# -----------------------------------------------------------------
@configclass
class PF_TRON1AFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 200
    experiment_name = "pf_tron_1a_flat"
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
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        # obs_history_len=10,
    )
    encoder = EncoderCfg(
        output_detach=True,
        num_output_dim=19,
        hidden_dims=[128, 64, 16],
        activation="elu",
        orthogonal_init=False,
    )


# -----------------------------------------------------------------
@configclass
class SF_TRON1AFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 25
    max_iterations = 30000
    save_interval = 500
    experiment_name = "sf_tron_1a_flat"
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
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        # obs_history_len=10,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            data_augmentation_func=tron1_compute_symmetric_states,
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
    # States explicitly what resolve_obs_groups already infers for every task
    # registered against this configuration, removing two deprecation warnings
    # and giving the co-optimisation subclasses a concrete parent mapping.
    obs_groups: dict[str, list[str]] = {
        "policy": ["policy"],
        "critic": ["critic"],
    }


# -----------------------------------------------------------------
@configclass
class SFCoptBaseRunnerCfg(SF_TRON1AFlatPPORunnerCfg):
    """Settings common to the four co-optimisation experiments."""

    max_iterations: int = 45000
    encoder = EncoderCfg(
        output_detach=True,
        num_output_dim=19,
        hidden_dims=[1024, 512, 256],
        activation="elu",
        orthogonal_init=False,
    )


@configclass
class SFCoptRunnerCfg(SFCoptBaseRunnerCfg):
    """The true morphology read by the actor directly, no estimator, for CoptActorCritic."""

    experiment_name: str = "copt_direct"
    obs_groups: dict[str, list[str]] = {
        "policy": ["policy", "morphologyObs"],
        "critic": ["critic"],
    }


@configclass
class SFCoptMorALRunnerCfg(SFCoptBaseRunnerCfg):
    """Experiment 1, morphology inferred from proprioceptive history alone, for CoptMorALActorCritic."""

    experiment_name: str = "copt_moral"
    obs_groups: dict[str, list[str]] = {
        "policy": ["policy"],
        "critic": ["critic"],
        "encoderIn": ["policy"],
        "gtEncoderOut": ["morphologyObs"],
    }


@configclass
class SFCoptALLRunnerCfg(SFCoptRunnerCfg):
    """SFCoptRunnerCfg for the actuator and link length search, the actor and the critic reading actuatorRatioObs,
    the actuator as the log of its values over CMAESCfg.reference_actuators, /ws/plans/copt_improvement.md 7.3."""

    obs_groups: dict[str, list[str]] = {
        "policy": ["policy", "morphologyObs", "actuatorRatioObs"],
        "critic": ["critic", "actuatorRatioObs"],
    }


@configclass
class SFCoptMorALALLRunnerCfg(SFCoptMorALRunnerCfg):
    """SFCoptMorALRunnerCfg for the actuator and link length search, the actor and the critic reading
    actuatorRatioObs, the actuator as the log of its values over CMAESCfg.reference_actuators, and the estimator
    regressing the morphology alone. /ws/plans/copt_improvement.md 7.3."""

    obs_groups: dict[str, list[str]] = {
        "policy": ["policy", "actuatorRatioObs"],
        "critic": ["critic", "actuatorRatioObs"],
        "encoderIn": ["policy"],
        "gtEncoderOut": ["morphologyObs"],
    }


@configclass
class SFCoptAGLLRunnerCfg(SFCoptALLRunnerCfg):
    """SFCoptALLRunnerCfg for the actuator, gain and link length search, the actor and the critic
    also reading actuatorGainObs, each joint's stiffness and damping as the log of the searched gain scale."""

    obs_groups: dict[str, list[str]] = {
        "policy": ["policy", "morphologyObs", "actuatorRatioObs", "actuatorGainObs"],
        "critic": ["critic", "actuatorRatioObs", "actuatorGainObs"],
    }


@configclass
class SFCoptMorALAGLLRunnerCfg(SFCoptMorALALLRunnerCfg):
    """SFCoptMorALALLRunnerCfg for the actuator, gain and link length search, the actor and the critic
    also reading actuatorGainObs, each joint's stiffness and damping as the log of the searched gain scale. The estimator still regresses the morphology alone."""

    obs_groups: dict[str, list[str]] = {
        "policy": ["policy", "actuatorRatioObs", "actuatorGainObs"],
        "critic": ["critic", "actuatorRatioObs", "actuatorGainObs"],
        "encoderIn": ["policy"],
        "gtEncoderOut": ["morphologyObs"],
    }


COPT_RUNNER_CFG_BY_DESIGN_SEARCH: dict[type, dict[str, type]] = {
    SFCoptRunnerCfg: {
        "leg_geometry": SFCoptRunnerCfg,
        "actuator_leg_geometry": SFCoptALLRunnerCfg,
        "actuator_gain_leg_geometry": SFCoptAGLLRunnerCfg,
    },
    SFCoptMorALRunnerCfg: {
        "leg_geometry": SFCoptMorALRunnerCfg,
        "actuator_leg_geometry": SFCoptMorALALLRunnerCfg,
        "actuator_gain_leg_geometry": SFCoptMorALAGLLRunnerCfg,
    },
}


@configclass
class SFCoptMorphologyFromDynamicsRunnerCfg(SFCoptBaseRunnerCfg):
    """Experiment 2, morphology inferred from history and privileged dynamics."""

    experiment_name: str = "copt_morphology_from_dynamics"
    obs_groups: dict[str, list[str]] = {
        "policy": ["policy"],
        "critic": ["critic"],
        "encoderIn": ["historyObs", "privilegedDynamicsObs"],
        "gtEncoderOut": ["morphologyObs"],
    }


@configclass
class SFCoptDynamicsFromMorphologyRunnerCfg(SFCoptBaseRunnerCfg):
    """Experiment 3, dynamics inferred from history and the true morphology."""

    experiment_name: str = "copt_dynamics_from_morphology"
    obs_groups: dict[str, list[str]] = {
        "policy": ["policy"],
        "critic": ["critic"],
        "encoderIn": ["historyObs", "morphologyObs"],
        "gtEncoderOut": ["privilegedDynamicsObs"],
    }


@configclass
class SFCoptMorphologyAndVelocityRunnerCfg(SFCoptBaseRunnerCfg):
    """Experiment 4, morphology and base linear velocity inferred together."""

    experiment_name: str = "copt_moral_base_vel"
    obs_groups: dict[str, list[str]] = {
        "policy": ["policy"],
        "critic": ["critic"],
        "encoderIn": ["historyObs"],
        "gtEncoderOut": ["morphologyObs", "estimatorGT"],
    }


# -----------------------------------------------------------------
@configclass
class WF_TRON1AFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 500
    experiment_name = "wf_tron_1a_flat"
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
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        # obs_history_len=10,
    )
    encoder = EncoderCfg(
        output_detach=True,
        num_output_dim=19,
        hidden_dims=[128, 64, 16],
        activation="elu",
        orthogonal_init=False,
    )


# -----------------------------------------------------------------
@configclass
class SF_Berkeley_PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 500
    experiment_name = "sf_tron_berkeley_mimic"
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
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
    encoder = EncoderCfg(
        output_detach=True,
        num_output_dim=19,
        hidden_dims=[512, 256, 128],
        activation="elu",
        orthogonal_init=False,
    )


# -----------------------------------------------------------------
@configclass
class SD_BRS1FlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 500
    experiment_name = "sd_brs1_flat"
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmMlpCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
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
            data_augmentation_func=brs_compute_symmetric_states,
            mirror_loss_coeff=0.0,
        ),
    )
    encoder = EncoderCfg(
        output_detach=True,
        num_output_dim=19,
        hidden_dims=[128, 64, 16],
        activation="elu",
        orthogonal_init=False,
    )


@configclass
class KscaleFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 500
    experiment_name = "kscale_flat"
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmMlpCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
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
            use_mirror_loss=False,
            data_augmentation_func=kscale_compute_symmetric_states,
            mirror_loss_coeff=0.0,
        ),
    )
    encoder = EncoderCfg(
        output_detach=True,
        num_output_dim=19,
        hidden_dims=[128, 64, 16],
        activation="elu",
        orthogonal_init=False,
    )
