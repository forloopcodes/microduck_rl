"""Microduck sprint environment — run forward as fast as physically possible.

Built on the velocity recipe (make_microduck_velocity_env_cfg) so DR / obs /
noise / delays stay in sync. Differences from the walking task:

  - commands are forward-only and HIGH (lin_vel_x in [0.6, 1.2] m/s, above the
    walking task's 0.4 cap); lateral/angular ranges are tiny non-zero so the
    input neurons stay alive but the duck runs straight
  - a dense forward-speed reward (tanh(vx / vel_ref), saturating, never pays
    backwards) carries the gradient while the tracking Gaussian is still far
    from the commanded speed; tracking then takes over as speed approaches it
  - no standing envs, no turn-in-place bucket, no standing-envs curriculum —
    every env sprints every episode
  - air_time window widened downward (0.08 s min) so a fast cadence is not
    taxed; leg pose stds loosened for longer strides; action_rate ramp capped
    at -0.4 (the walking task's -1.0 endpoint taxes cadence)

The head-pose command keeps its slot and small ranges (obs contract parity)
but its tracking weight is halved and the range curriculum is frozen at the
initial ranges — a sprinting head has better things to do than pose tracking.
"""

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, RewardTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    NUM_STEPS_PER_ENV,
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg

# Commanded sprint speed band (m/s). The lower bound already exceeds the
# walking task's 0.4 m/s cap; the tanh speed reward below provides the dense
# gradient that pulls vx up into this band.
SPRINT_CMD_VEL_X = (0.6, 1.2)
# tanh reference speed. Phase 1 trained at 0.4 and plateaued at ~0.9 m/s with
# the gradient nearly flat (sech^2(2.2) ~ 0.05); 0.6 keeps the slope alive
# through the 1.0-1.2 m/s band the commands ask for.
SPRINT_SPEED_VEL_REF = 0.6
SPRINT_SPEED_WEIGHT = 3.0


def make_microduck_sprint_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create the Microduck sprint environment configuration."""
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    # === Commands: forward-only, fast, straight ===
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = SPRINT_CMD_VEL_X
    twist.ranges.lin_vel_y = (-0.05, 0.05)
    twist.ranges.ang_vel_z = (-0.1, 0.1)
    twist.rel_standing_envs = 0.0
    twist.rel_turn_in_place_envs = 0.0
    del cfg.curriculum["standing_envs"]

    # === Rewards ===
    # Dense, saturating forward-speed reward — the primary sprint objective.
    cfg.rewards["sprint_speed"] = RewardTermCfg(
        func=microduck_mdp.forward_speed_reward,
        weight=SPRINT_SPEED_WEIGHT,
        params={"vel_ref": SPRINT_SPEED_VEL_REF},
    )

    # Tracking stays but as the secondary shaper: lateral/yaw discipline plus a
    # bonus that grows as vx approaches the commanded band. Widen the linear
    # std so the early (large) vx error still leaves a visible gradient.
    cfg.rewards["track_linear_velocity"].weight = 1.0
    cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.25)
    cfg.rewards["track_angular_velocity"].weight = 1.0

    # The walking task strengthened upright (2.0 / std^2=0.05) precisely to
    # suppress steady forward lean — but a sprint NEEDS forward lean. Return to
    # the softer setting so lean costs little while faceplants still hurt.
    cfg.rewards["upright"].weight = 1.0
    cfg.rewards["upright"].params["std"] = math.sqrt(0.1)

    # Running cadence: allow short air times (fast steps) and long ones (bounds).
    cfg.rewards["air_time"].params["threshold_min"] = 0.08
    cfg.rewards["air_time"].params["threshold_max"] = 0.35

    # Longer strides: loosen the sagittal leg stds; keep hip_roll tight (the
    # 5-degree-inward stance rule from the walking task still applies).
    cfg.rewards["pose"].params["std_running"] = {
        r".*hip_yaw.*": 0.3,
        r".*hip_roll.*": 0.05,
        r".*hip_pitch.*": 0.6,
        r".*knee.*": 0.6,
        r".*ankle.*": 0.35,
    }
    cfg.rewards["pose"].params["std_walking"] = deepcopy(
        cfg.rewards["pose"].params["std_running"]
    )

    # Head pose: keep the slot alive but stop it taxing the sprint. Freeze the
    # range curriculum at the initial (tiny) ranges and halve the weight.
    cfg.rewards["head_pose_tracking"].weight = 1.0
    head_stages = cfg.curriculum["head_pose_range"].params["range_stages"]
    cfg.curriculum["head_pose_range"].params["range_stages"] = [head_stages[0]]

    # action_rate ramp: same early stages as walking, but cap at -0.4 — at the
    # phase-1 plateau, action_rate was the single largest tax (-1.32/step at
    # weight -0.6) on a gait whose whole point is fast leg swings.
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.1},
                {"step": 500 * NUM_STEPS_PER_ENV, "weight": -0.2},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -0.4},
            ],
        },
    )

    return cfg


MicroduckSprintRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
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
        symmetry_cfg=None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="sprint",
    run_name="sprint",
    save_interval=250,
    num_steps_per_env=NUM_STEPS_PER_ENV,
    max_iterations=50_000,
)
