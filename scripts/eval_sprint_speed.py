"""Headless top-speed evaluation for a sprint checkpoint.

Rolls the trained policy in the play variant of the sprint env and reports
what the duck actually does: forward speed percentiles (body-frame vx and
world-frame XY displacement over the run), plus how many envs fell.

    uv run scripts/eval_sprint_speed.py --checkpoint-file logs/rsl_rl/sprint/<run>/model_XXXX.pt
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import tyro
from rsl_rl.runners import OnPolicyRunner

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder

TASK_ID = "Mjlab-Sprint-Flat-MicroDuck"


@dataclass(frozen=True)
class EvalConfig:
    checkpoint_file: str
    task_id: str = TASK_ID  # e.g. Mjlab-Sprint-Flat-Backlash-MicroDuck
    num_envs: int = 256
    duration_s: float = 10.0
    device: str | None = None
    video_dir: str | None = None  # record the rollout to <video_dir>/*.mp4


def main(cfg: EvalConfig) -> None:
    configure_torch_backends()
    device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(cfg.task_id, play=True)
    env_cfg.scene.num_envs = cfg.num_envs
    # Measure the sprint itself: no pushes, full-speed commands only.
    env_cfg.events.pop("push_robot", None)
    twist = env_cfg.commands["twist"]
    hi = twist.ranges.lin_vel_x[1]
    twist.ranges.lin_vel_x = (hi, hi)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)

    agent_cfg = load_rl_cfg(cfg.task_id)
    steps_planned = int(cfg.duration_s / (env_cfg.sim.mujoco.timestep * env_cfg.decimation))
    inner = ManagerBasedRlEnv(
        env_cfg, device=device, render_mode="rgb_array" if cfg.video_dir else None
    )
    if cfg.video_dir:
        inner = VideoRecorder(
            inner,
            video_folder=Path(cfg.video_dir),
            step_trigger=lambda step: step == 0,
            video_length=steps_planned,
            disable_logger=True,
        )
    env = RslRlVecEnvWrapper(inner, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(cfg.task_id) or OnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    resume_path = Path(cfg.checkpoint_file)
    if not resume_path.exists():
        raise FileNotFoundError(resume_path)
    runner.load(str(resume_path), map_location=device)
    policy = runner.get_inference_policy(device=device)

    robot = env.unwrapped.scene["robot"]
    steps = int(cfg.duration_s / env.unwrapped.step_dt)
    obs = env.get_observations()

    start_xy = robot.data.root_link_pos_w[:, :2].clone()
    vx_hist = []          # body-frame forward velocity, every step, every env
    fell = torch.zeros(cfg.num_envs, dtype=torch.bool, device=device)
    with torch.inference_mode():
        for _ in range(steps):
            obs, _, dones, _ = env.step(policy(obs))
            vx_hist.append(robot.data.root_link_lin_vel_b[:, 0].clone())
            fell |= dones.to(device=device, dtype=torch.bool)
    end_xy = robot.data.root_link_pos_w[:, :2].clone()

    vx = torch.stack(vx_hist)  # (steps, num_envs)
    # Per-env mean instantaneous speed, and 1 s rolling window peak.
    win = max(1, int(round(1.0 / env.unwrapped.step_dt)))
    vx_1s = vx.unfold(0, win, 1).mean(dim=-1)  # (windows, num_envs)
    ok = ~fell
    n_ok = int(ok.sum())

    # Displacement speed only means something for envs that never reset.
    disp_speed = (end_xy - start_xy).norm(dim=-1) / cfg.duration_s

    def pct(t: torch.Tensor, q: float) -> float:
        return float(torch.quantile(t.float(), q))

    print(f"envs={cfg.num_envs} steps={steps} dt={env.unwrapped.step_dt:.3f}s")
    print(f"fell during run: {int(fell.sum())}/{cfg.num_envs}")
    if n_ok:
        m = vx[:, ok].mean(dim=0)
        print(f"[upright envs, n={n_ok}]")
        print(f"  mean vx      p50={pct(m, 0.5):.3f}  p90={pct(m, 0.9):.3f}  max={float(m.max()):.3f} m/s")
        p = vx_1s[:, ok].max(dim=0).values
        print(f"  peak 1s vx   p50={pct(p, 0.5):.3f}  p90={pct(p, 0.9):.3f}  max={float(p.max()):.3f} m/s")
        d = disp_speed[ok]
        print(f"  displacement p50={pct(d, 0.5):.3f}  p90={pct(d, 0.9):.3f}  max={float(d.max()):.3f} m/s")
    else:
        print("every env fell — nothing to report")

    env.close()


if __name__ == "__main__":
    main(tyro.cli(EvalConfig))
