"""Cinematic replay renderer — the sprint policy in a living-room set.

Replays a trajectory recorded by scripts/record_sprint_traj.py kinematically
(plain CPU MuJoCo, no Warp) inside a furnished living-room scene built with
MjSpec on top of robot_walk.xml, and renders one video per camera direction.

    uv run scripts/record_sprint_traj.py --checkpoint-file <model.pt>
    uv run scripts/render_showcase.py                 # all views, 4K
    uv run scripts/render_showcase.py --probe True    # one low-res frame/view
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import tyro
from PIL import Image

from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_XML

# Room extents (meters). The duck crosses along +X on the rug.
ROOM_X = (-3.9, 3.9)
ROOM_Y = (-1.9, 1.9)
WALL_H = 2.6
RUN_SEGMENT_M = 6.8  # trajectory slice shown, fitted inside the room
DUCK_LOOKAT_Z = 0.14

# (name, azimuth_deg, elevation_deg, distance_m). Azimuth is the camera's
# forward direction: 0 looks along +X (camera behind the duck), 180 looks
# along -X (camera ahead), 90 looks along +Y (camera on the right side).
VIEWS = (
    ("front", 180.0, -12.0, 1.1),
    ("back", 0.0, -12.0, 1.1),
    ("left", 270.0, -10.0, 1.0),
    ("right", 90.0, -10.0, 1.0),
    ("three_quarter", 135.0, -25.0, 1.5),
    ("top", 90.0, -78.0, 2.2),
)


@dataclass(frozen=True)
class RenderConfig:
    traj_file: str = "logs/eval_artifacts/sprint_traj.npz"
    out_dir: str = "logs/eval_artifacts/showcase"
    width: int = 3840
    height: int = 2160
    probe: bool = False  # single 960x540 still per view instead of videos
    views: str = ""  # comma-separated subset of view names; empty = all


def _write_png(path: Path, arr: np.ndarray) -> str:
    Image.fromarray(arr).save(path)
    return str(path.resolve())  # MuJoCo resolves relative paths off the model dir


def make_textures(asset_dir: Path) -> dict[str, str]:
    """Generate simple photo-ish textures (wood floor, rug, wall) as PNGs."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    # Wood planks: vertical boards, per-board tone, fine grain streaks.
    w = h = 512
    x = np.arange(w)
    board = (x // 64) % 8
    tones = rng.uniform(0.75, 1.05, 8)[board]
    grain = 0.94 + 0.06 * np.sin(x / 2.3 + rng.uniform(0, 9)) * rng.uniform(0.4, 1.0, w)
    base = (tones * grain)[None, :] * np.ones((h, 1))
    seams = np.isin(x % 64, (0, 63))[None, :] * -0.18
    rows = 0.985 + 0.03 * rng.standard_normal((h, 1))
    v = np.clip(base + seams, 0.4, 1.15) * rows
    wood = np.stack([v * 168, v * 116, v * 76], axis=-1).clip(0, 255).astype(np.uint8)

    # Rug: deep blue field, cream double border, subtle weave noise.
    r = np.zeros((512, 512, 3), np.float32)
    r[:] = (52, 73, 108)
    yy, xx = np.mgrid[0:512, 0:512]
    edge = np.minimum(np.minimum(xx, 511 - xx), np.minimum(yy, 511 - yy))
    r[(edge > 18) & (edge < 34)] = (222, 209, 180)
    r[(edge > 44) & (edge < 52)] = (222, 209, 180)
    r += rng.standard_normal((512, 512, 1)) * 6
    rug = r.clip(0, 255).astype(np.uint8)

    # Wall: warm off-white with faint plaster mottle.
    wl = 236 + rng.standard_normal((256, 256, 1)) * 2.5
    wall = (wl * np.array([1.0, 0.975, 0.94])).clip(0, 255).astype(np.uint8)

    return {
        "wood": _write_png(asset_dir / "wood.png", wood),
        "rug": _write_png(asset_dir / "rug.png", rug),
        "wall": _write_png(asset_dir / "wall.png", wall),
    }


def build_scene(width: int, height: int) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(MICRODUCK_WALK_XML))
    spec.modelname = "microduck_livingroom"
    g = spec.visual.global_
    g.offwidth, g.offheight = width, height
    spec.visual.quality.shadowsize = 8192
    spec.visual.quality.offsamples = 8
    spec.visual.headlight.ambient[:] = (0.40, 0.40, 0.42)
    spec.visual.headlight.diffuse[:] = (0.30, 0.30, 0.30)
    spec.visual.headlight.specular[:] = (0.05, 0.05, 0.05)
    spec.visual.map.znear = 0.01

    tex = make_textures(Path("logs/eval_artifacts/room_assets"))
    for name, file, repeat in (
        ("wood", tex["wood"], (12, 12)),
        ("rug", tex["rug"], (1, 1)),
        ("wall", tex["wall"], (6, 2)),
    ):
        spec.add_texture(
            name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=file,
        )
        mat = spec.add_material(name=name, texrepeat=repeat)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    spec.material("wood").reflectance = 0.12
    spec.material("wood").specular = 0.4
    spec.material("wood").shininess = 0.6

    for name, rgba in (
        ("sofa", (0.42, 0.48, 0.42, 1)), ("cushion", (0.82, 0.77, 0.66, 1)),
        ("darkwood", (0.30, 0.20, 0.13, 1)), ("tv", (0.05, 0.05, 0.06, 1)),
        ("tvframe", (0.15, 0.15, 0.16, 1)), ("leaf", (0.20, 0.42, 0.22, 1)),
        ("pot", (0.72, 0.44, 0.32, 1)), ("shade", (0.95, 0.88, 0.72, 1)),
        ("metal", (0.25, 0.25, 0.27, 1)), ("glassy", (0.85, 0.9, 0.95, 0.35)),
        ("book1", (0.55, 0.25, 0.22, 1)), ("book2", (0.25, 0.35, 0.5, 1)),
        ("book3", (0.75, 0.65, 0.35, 1)), ("white", (0.93, 0.93, 0.91, 1)),
    ):
        spec.add_material(name=name).rgba[:] = rgba

    w = spec.worldbody

    def box(pos, size, material, euler=(0, 0, 0)):
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size,
                   material=material, euler=euler, contype=0, conaffinity=0)

    def cyl(pos, size, material, euler=(0, 0, 0)):
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=pos, size=size,
                   material=material, euler=euler, contype=0, conaffinity=0)

    x0, x1 = ROOM_X
    y0, y1 = ROOM_Y
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2, (y1 - y0) / 2

    # Floor / rug / walls / ceiling.
    box((cx, cy, -0.01), (hx, hy, 0.01), "wood")
    box((cx, cy, 0.0035), (3.5, 0.95, 0.0035), "rug")
    box((cx, y1, WALL_H / 2), (hx, 0.02, WALL_H / 2), "wall")
    box((cx, y0, WALL_H / 2), (hx, 0.02, WALL_H / 2), "wall")
    box((x0, cy, WALL_H / 2), (0.02, hy, WALL_H / 2), "wall")
    box((x1, cy, WALL_H / 2), (0.02, hy, WALL_H / 2), "wall")
    box((cx, cy, WALL_H), (hx, hy, 0.02), "white")
    # Baseboards.
    box((cx, y1 - 0.025, 0.05), (hx, 0.012, 0.05), "white")
    box((cx, y0 + 0.025, 0.05), (hx, 0.012, 0.05), "white")

    # Windows on the far (+Y) wall: bright panes + frames.
    for wx in (-2.2, 0.6):
        box((wx, y1 - 0.03, 1.5), (0.75, 0.015, 0.65), "glassy")
        for fy in (1.5 - 0.65, 1.5, 1.5 + 0.65):
            box((wx, y1 - 0.04, fy), (0.78, 0.02, 0.03), "white")
        for fx in (wx - 0.75, wx, wx + 0.75):
            box((fx, y1 - 0.04, 1.5), (0.03, 0.02, 0.68), "white")

    # Sofa against the +Y wall.
    sx, sy = -1.0, y1 - 0.45
    box((sx, sy, 0.22), (0.95, 0.40, 0.10), "sofa")          # seat base
    box((sx, sy + 0.30, 0.48), (0.95, 0.10, 0.28), "sofa")   # backrest
    box((sx - 0.95, sy, 0.36), (0.10, 0.40, 0.16), "sofa")   # armrests
    box((sx + 0.95, sy, 0.36), (0.10, 0.40, 0.16), "sofa")
    for i, cxc in enumerate((-0.45, 0.45)):
        box((sx + cxc, sy - 0.02, 0.36), (0.38, 0.34, 0.055), "cushion",
            euler=(0, 0, 2 if i else -2))
    box((sx + 0.1, sy + 0.26, 0.55), (0.28, 0.09, 0.14), "cushion", euler=(0, 0, 8))

    # Coffee table between sofa and rug.
    tx, ty = -1.0, 0.72
    box((tx, ty, 0.245), (0.45, 0.28, 0.015), "darkwood")
    for lx in (-0.4, 0.4):
        for ly in (-0.23, 0.23):
            cyl((tx + lx, ty + ly, 0.115), (0.018, 0.115, 0), "metal")

    # TV stand + TV on the -Y wall.
    vx, vy = 0.2, y0 + 0.3
    box((vx, vy, 0.20), (0.9, 0.22, 0.20), "darkwood")
    box((vx, vy + 0.02, 0.95), (0.78, 0.02, 0.45), "tvframe")
    box((vx, vy + 0.045, 0.95), (0.74, 0.005, 0.41), "tv")

    # Open bookshelf against the start (-X) wall: back panel, sides, shelves,
    # books standing proud of the shelf front so they actually show.
    bx, by = x0 + 0.16, 0.9
    box((bx - 0.12, by, 0.55), (0.02, 0.42, 0.55), "darkwood")  # back panel
    for sy_ in (by - 0.42, by + 0.42):
        box((bx, sy_, 0.55), (0.14, 0.018, 0.55), "darkwood")   # side panels
    for sz in (0.06, 0.42, 0.78, 1.09):
        box((bx, by, sz), (0.14, 0.40, 0.014), "darkwood")      # shelves
    rngb = np.random.default_rng(3)
    for sz in (0.42, 0.78):
        yb = by - 0.34
        while yb < by + 0.30:
            mat = ("book1", "book2", "book3")[rngb.integers(3)]
            bw = float(rngb.uniform(0.018, 0.032))
            bh = float(rngb.uniform(0.10, 0.145))
            box((bx + 0.02, yb, sz + 0.014 + bh), (0.10, bw, bh), mat)
            yb += 2 * bw + 0.006

    # Floor lamp by the sofa, plant near the far (+X) corner.
    lx, ly = 0.6, y1 - 0.35
    cyl((lx, ly, 0.7), (0.02, 0.7, 0), "metal")
    cyl((lx, ly, 1.45), (0.14, 0.12, 0), "shade")
    px, py = x1 - 0.5, y1 - 0.5
    cyl((px, py, 0.17), (0.13, 0.17, 0), "pot")
    for ang in range(6):
        a = ang * 1.047
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                   pos=(px + 0.13 * np.cos(a), py + 0.13 * np.sin(a), 0.55),
                   size=(0.07, 0.07, 0.22), material="leaf",
                   euler=(np.degrees(0.5 * np.sin(a)), np.degrees(0.5 * np.cos(a)), 0),
                   contype=0, conaffinity=0)

    # Lighting: warm key through the windows, lamp glow, cool fill.
    w.add_light(pos=(-1.0, 1.8, 2.4), dir=(0.25, -0.5, -0.8),
                diffuse=(0.62, 0.58, 0.5), specular=(0.3, 0.3, 0.3),
                castshadow=True)
    w.add_light(pos=(lx, ly, 1.38), dir=(0, 0, -1),
                diffuse=(0.45, 0.38, 0.25), specular=(0.05, 0.05, 0.05),
                castshadow=False)
    w.add_light(pos=(2.5, -1.5, 2.3), dir=(-0.4, 0.35, -0.85),
                diffuse=(0.28, 0.29, 0.33), specular=(0.1, 0.1, 0.1),
                castshadow=False)

    return spec.compile()


def load_traj(path: Path) -> dict:
    d = np.load(path, allow_pickle=False)
    root_pos = d["root_pos"].copy()
    dt = float(d["dt"])
    # Pick the segment: skip the spawn transient, then take RUN_SEGMENT_M of
    # forward travel and center it in the room.
    t0 = min(int(1.0 / dt), len(root_pos) - 2)
    seg_end = len(root_pos)
    for t in range(t0, len(root_pos)):
        if root_pos[t, 0] - root_pos[t0, 0] >= RUN_SEGMENT_M:
            seg_end = t
            break
    sl = slice(t0, seg_end)
    pos = root_pos[sl]
    shift = np.array([
        (ROOM_X[0] + ROOM_X[1]) / 2 - (pos[0, 0] + pos[-1, 0]) / 2,
        -np.median(pos[:, 1]),
        0.0,
    ])
    return {
        "root_pos": pos + shift,
        "root_quat": d["root_quat"][sl],
        "joint_pos": d["joint_pos"][sl],
        "joint_names": [str(n) for n in d["joint_names"]],
        "dt": dt,
    }


def main(cfg: RenderConfig) -> None:
    traj = load_traj(Path(cfg.traj_file))
    width, height = (960, 540) if cfg.probe else (cfg.width, cfg.height)
    model = build_scene(width, height)
    data = mujoco.MjData(model)

    jadr = [model.joint(n).qposadr[0] for n in traj["joint_names"]]
    fps = round(1.0 / traj["dt"])
    n = len(traj["root_pos"])
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def set_frame(t: int) -> None:
        data.qpos[0:3] = traj["root_pos"][t]
        data.qpos[3:7] = traj["root_quat"][t]
        for a, q in zip(jadr, traj["joint_pos"][t]):
            data.qpos[a] = q
        mujoco.mj_forward(model, data)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    wanted = {v.strip() for v in cfg.views.split(",") if v.strip()}
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for name, az, el, dist in VIEWS:
            if wanted and name not in wanted:
                continue
            cam.azimuth, cam.elevation, cam.distance = az, el, dist
            look = traj["root_pos"][0].copy()
            look[2] = DUCK_LOOKAT_Z

            if cfg.probe:
                set_frame(min(n - 1, n // 2))
                look[:2] = traj["root_pos"][min(n - 1, n // 2)][:2]
                cam.lookat[:] = look
                renderer.update_scene(data, camera=cam)
                p = out_dir / f"probe_{name}.png"
                Image.fromarray(renderer.render()).save(p)
                print(f"probe -> {p}")
                continue

            out = out_dir / f"sprint_4k_{name}.mp4"
            ff = subprocess.Popen(
                ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                 "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            assert ff.stdin is not None
            for t in range(n):
                set_frame(t)
                # Critically damped lookat chase keeps the camera smooth.
                target = traj["root_pos"][t].copy()
                target[2] = DUCK_LOOKAT_Z
                look += 0.12 * (target - look)
                cam.lookat[:] = look
                renderer.update_scene(data, camera=cam)
                ff.stdin.write(renderer.render().tobytes())
            ff.stdin.close()
            ff.wait()
            print(f"{name}: {n} frames @ {fps}fps -> {out}")


if __name__ == "__main__":
    main(tyro.cli(RenderConfig))
