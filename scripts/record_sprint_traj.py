"""Record a sprint rollout as a kinematic trajectory for offline rendering.

Rolls one env of the sprint play variant (no pushes, full-speed command) and
dumps root pose + servo joint positions per control step to an .npz. A plain
CPU MuJoCo scene (e.g. the living-room set in scripts/render_showcase.py) can
then replay the exact run at any resolution/camera without touching Warp.

    uv run scripts/record_sprint_traj.py --checkpoint-file logs/rsl_rl/sprint/<run>/model_XXXX.pt
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from rsl_rl.runners import OnPolicyRunner

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

TASK_ID = "Mjlab-Sprint-Flat-MicroDuck"


@dataclass(frozen=True)
class RecordConfig:
    checkpoint_file: str
    out_file: str = "logs/eval_artifacts/sprint_traj.npz"
    duration_s: float = 14.0
    device: str | None = None


def main(cfg: RecordConfig) -> None:
    configure_torch_backends()
    device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(TASK_ID, play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.events.pop("push_robot", None)
    twist = env_cfg.commands["twist"]
    hi = twist.ranges.lin_vel_x[1]
    twist.ranges.lin_vel_x = (hi, hi)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)

    agent_cfg = load_rl_cfg(TASK_ID)
    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(env_cfg, device=device),
        clip_actions=agent_cfg.clip_actions,
    )
    runner_cls = load_runner_cls(TASK_ID) or OnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(str(Path(cfg.checkpoint_file)), map_location=device)
    policy = runner.get_inference_policy(device=device)

    robot = env.unwrapped.scene["robot"]
    steps = int(cfg.duration_s / env.unwrapped.step_dt)
    obs = env.get_observations()

    root_pos, root_quat, joint_pos = [], [], []
    done_at = steps
    with torch.inference_mode():
        for t in range(steps):
            root_pos.append(robot.data.root_link_pos_w[0].cpu().numpy().copy())
            root_quat.append(robot.data.root_link_quat_w[0].cpu().numpy().copy())
            joint_pos.append(robot.data.joint_pos[0].cpu().numpy().copy())
            obs, _, dones, _ = env.step(policy(obs))
            if bool(dones[0]) and done_at == steps:
                done_at = t + 1
                break

    out = Path(cfg.out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        root_pos=np.stack(root_pos),
        root_quat=np.stack(root_quat),  # wxyz, world frame
        joint_pos=np.stack(joint_pos),
        joint_names=np.array(robot.joint_names),
        dt=env.unwrapped.step_dt,
    )
    dist = np.linalg.norm(root_pos[-1][:2] - root_pos[0][:2])
    print(f"saved {len(root_pos)} steps ({len(root_pos) * env.unwrapped.step_dt:.1f}s, "
          f"{dist:.2f} m traveled, done_at={done_at}) -> {out}")
    env.close()


if __name__ == "__main__":
    main(tyro.cli(RecordConfig))
