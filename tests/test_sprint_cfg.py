import math

from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_WALK_BACKLASH_ROBOT_CFG,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.backlash import make_backlash_variant
from mjlab_microduck.tasks.microduck_sprint_env_cfg import (
    SPRINT_CMD_VEL_X,
    SPRINT_SPEED_VEL_REF,
    make_microduck_sprint_env_cfg,
)


def test_sprint_commands_forward_only_and_fast():
    cfg = make_microduck_sprint_env_cfg()
    cmd = cfg.commands["twist"]
    lo, hi = cmd.ranges.lin_vel_x
    # Forward-only, and the whole band exceeds the walking task's 0.4 cap.
    assert lo > 0.4 and hi > lo
    assert (lo, hi) == SPRINT_CMD_VEL_X
    # Straight-line: lateral/yaw tiny but ALIVE (dead-weight rule), no idle envs.
    assert cmd.ranges.lin_vel_y == (-0.05, 0.05)
    assert cmd.ranges.ang_vel_z == (-0.1, 0.1)
    assert cmd.rel_standing_envs == 0.0
    assert cmd.rel_turn_in_place_envs == 0.0
    assert "standing_envs" not in cfg.curriculum


def test_sprint_speed_reward_is_primary():
    cfg = make_microduck_sprint_env_cfg()
    r = cfg.rewards
    assert r["sprint_speed"].weight == 3.0
    assert r["sprint_speed"].params["vel_ref"] == SPRINT_SPEED_VEL_REF
    # Tracking demoted to secondary shaper, std widened for gradient at range.
    assert r["track_linear_velocity"].weight == 1.0
    assert math.isclose(r["track_linear_velocity"].params["std"] ** 2, 0.25)
    assert r["track_angular_velocity"].weight == 1.0
    # sprint_speed must dominate tracking, or overspeeding past the tracking
    # Gaussian peak becomes net-negative and the policy parks at the command.
    assert r["sprint_speed"].weight > r["track_linear_velocity"].weight


def test_sprint_allows_forward_lean():
    cfg = make_microduck_sprint_env_cfg()
    # Walking's anti-lean setting (2.0 / std^2=0.05) would tax the sprint lean.
    assert cfg.rewards["upright"].weight == 1.0
    assert math.isclose(cfg.rewards["upright"].params["std"] ** 2, 0.1)


def test_sprint_cadence_not_taxed():
    cfg = make_microduck_sprint_env_cfg()
    # Fast steps allowed: air_time window opens down to 0.08 s.
    assert cfg.rewards["air_time"].params["threshold_min"] == 0.08
    assert cfg.rewards["air_time"].params["threshold_max"] == 0.35
    # action_rate ramp must cap at -0.4, not the walking task's -1.0 (phase-1
    # measurement: -0.6 was the single largest tax on the converged sprint).
    stages = cfg.curriculum["action_rate_weight"].params["weight_stages"]
    assert stages[-1]["weight"] == -0.4
    assert all(s["weight"] < 0 for s in stages)


def test_sprint_obs_contract_intact():
    """Head/body command slots stay alive (61D hot-swap contract)."""
    cfg = make_microduck_sprint_env_cfg()
    for group in ("actor", "critic"):
        assert "head_command" in cfg.observations[group].terms
        assert "body_command" in cfg.observations[group].terms
    assert "head_pose" in cfg.commands
    assert "body_pose" in cfg.commands
    # Head range curriculum frozen at initial tiny ranges.
    stages = cfg.curriculum["head_pose_range"].params["range_stages"]
    assert len(stages) == 1 and stages[0]["step"] == 0
    assert cfg.rewards["head_pose_tracking"].weight == 1.0


def test_sprint_play_variant_builds():
    cfg = make_microduck_sprint_env_cfg(play=True)
    assert "sprint_speed" in cfg.rewards


def test_sprint_backlash_variant():
    """Backlash twin keeps the sprint recipe on the walk backlash model."""
    cfg = make_backlash_variant(
        make_microduck_sprint_env_cfg(), MICRODUCK_WALK_BACKLASH_ROBOT_CFG
    )
    assert cfg.scene.entities["robot"] is MICRODUCK_WALK_BACKLASH_ROBOT_CFG
    # Encoder-through-backlash joint obs, servo-only selection.
    for group in ("actor", "critic"):
        terms = cfg.observations[group].terms
        assert terms["joint_pos"].func is microduck_mdp.joint_pos_rel_backlash
        assert terms["joint_vel"].func is microduck_mdp.joint_vel_rel_backlash
    # Sprint recipe survives the wrap.
    assert cfg.commands["twist"].ranges.lin_vel_x == SPRINT_CMD_VEL_X
    assert cfg.rewards["sprint_speed"].weight == 3.0
