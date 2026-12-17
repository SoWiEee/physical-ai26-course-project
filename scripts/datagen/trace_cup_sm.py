"""Diagnostic: run the cup-stacking state machine with the blue cup at fixed positions (one per env)
and print, at the end of every phase, the end-effector error to the phase target, joints at their
limits, and the cup heights. Used to find why demonstrations fail in the far blue-cup cells.

    source scripts/sim_env.sh
    python scripts/datagen/trace_cup_sm.py --device cuda --enable_cameras --headless
"""
import argparse
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="HCIS-CupStacking-SingleArm-v0")
parser.add_argument("--ghost", action="store_true", help="move the real blue cup away; the state machine still targets the case positions (no contact)")
parser.add_argument("--no_place", action="store_true", help="keep the reset-randomized cup poses (sanity check)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(vars(args)).app

import gymnasium as gym
import simulator.tasks  # noqa: F401
import torch
from isaaclab.utils.math import quat_apply
from isaaclab_tasks.utils import parse_env_cfg

from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine

# (blue xy, pink xy): covered cell, left edge (covered), and the three far uncovered cells
CASES = [
    ((8.93, 6.50), (9.10, 6.45)),
    ((8.82, 6.45), (9.10, 6.45)),
    ((8.82, 6.50), (9.10, 6.45)),
    ((8.87, 6.56), (9.10, 6.45)),
    ((8.82, 6.56), (9.10, 6.45)),
]
# TRACE_CASES='[[[bx,by],[px,py]], ...]' overrides the default cases (e.g. long blue-to-pink transports).
if os.environ.get("TRACE_CASES"):
    CASES = [tuple(map(tuple, c)) for c in json.loads(os.environ["TRACE_CASES"])]
PHASES = ["above_blue", "approach", "grasp", "lift", "above_pink", "release", "lift_away"]


def place(env, name, xys):
    obj = env.scene[name]
    pose = obj.data.root_state_w[:, :7].clone()
    pose[:, :2] = torch.tensor(xys, device=env.device) + env.scene.env_origins[:, :2]
    obj.write_root_pose_to_sim(pose)
    obj.write_root_velocity_to_sim(torch.zeros(env.num_envs, 6, device=env.device))


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=len(CASES))
    cfg.use_teleop_device("keyboard")
    cfg.seed = 0
    for term in ("time_out", "success"):
        if hasattr(cfg.terminations, term):
            setattr(cfg.terminations, term, None)
    env = gym.make(args.task, cfg=cfg).unwrapped
    sm = CupStackingStateMachine()
    sm.setup(env)
    env.reset()
    if not args.no_place:
        place(env, "blue_cup", [c[0] for c in CASES])
        place(env, "pink_cup", [c[1] for c in CASES])
        if args.ghost:
            ghost_pos = env.scene["blue_cup"].data.root_pos_w.clone()
            place(env, "blue_cup", [(8.40, 7.20)] * len(CASES))
        robot = env.scene["robot"]
        hold = torch.cat([robot.data.joint_pos[:, sm._arm_joint_ids],
                          torch.ones(env.num_envs, 1, device=env.device)], dim=-1)
        for _ in range(30):  # let the cups settle through the normal env step
            env.step(hold)
    sm.reset()

    captured = {}
    orig = sm._joint_position_franka_action

    def spy(env_, target_pos_w, target_quat_w, gripper_cmd):
        captured["target"] = target_pos_w.clone()
        return orig(env_, target_pos_w, target_quat_w, gripper_cmd)

    sm._joint_position_franka_action = spy
    robot = env.scene["robot"]
    lim = robot.data.soft_joint_pos_limits[:, sm._arm_joint_ids, :]
    origins = env.scene.env_origins

    sm_env = env
    if args.ghost:
        class _Data:
            root_pos_w = ghost_pos

        class _Scene:
            def __getitem__(self, name):
                return type("G", (), {"data": _Data})() if name == "blue_cup" else env.scene[name]

            def __getattr__(self, name):
                return getattr(env.scene, name)

        class _Env:
            scene = _Scene()

            def __getattr__(self, name):
                return getattr(env, name)

        sm_env = _Env()
    with torch.inference_mode():
        while not sm.is_episode_done:
            phase = sm._event
            env.step(sm.get_action(sm_env))
            last = sm._step_count == sm._events_dt[phase] - 1
            sm.advance()
            if not last:
                continue
            ee = sm._ee_pos_w(robot)
            err = torch.linalg.norm(ee - captured["target"], dim=-1)
            q = robot.data.joint_pos[:, sm._arm_joint_ids]
            at_lim = ((q - lim[..., 0]) < 0.02) | ((lim[..., 1] - q) < 0.02)
            blue_z = env.scene["blue_cup"].data.root_pos_w[:, 2]
            print(f"--- end of phase {phase} ({PHASES[phase]})")
            for i, (b, _) in enumerate(CASES):
                d = torch.linalg.norm(torch.tensor(b) - torch.tensor((9.0, 6.0))).item()
                joints = [j + 1 for j in range(7) if at_lim[i, j]]
                e_l = (ee[i] - origins[i]).tolist()
                t_l = (captured["target"][i] - origins[i]).tolist()
                print(f"  blue {b} r={d:.3f}  ee_err={err[i]*100:5.1f} cm  blue_z={blue_z[i]:.3f}"
                      f"  joints_at_limit={joints}  ee=({e_l[0]:.3f},{e_l[1]:.3f},{e_l[2]:.3f})"
                      f"  tgt=({t_l[0]:.3f},{t_l[1]:.3f},{t_l[2]:.3f})")
                if phase in (1, 2):
                    hz = quat_apply(sm._ee_quat_w(robot)[i:i + 1], torch.tensor([[0.0, 0.0, 1.0]], device=env.device))
                    tilt = torch.rad2deg(torch.acos((-hz[0, 2]).clamp(-1, 1))).item()
                    qs = " ".join(f"{v:+.2f}" for v in q[i].tolist())
                    print(f"      q=[{qs}]  hand tilt from vertical={tilt:.1f} deg")
                    bz = robot.data.body_pos_w[i] - origins[i]
                    low = " ".join(f"{n.replace('panda_', '')}:({bz[k, 0]:.2f},{bz[k, 1]:.2f},{bz[k, 2]:.3f})"
                                   for k, n in enumerate(robot.data.body_names) if "link" in n and n[-1] in "34567")
                    print(f"      links {low}")
    ok = sm.success_mask(env).tolist()
    blue = env.scene["blue_cup"].data.root_pos_w - origins
    pink = env.scene["pink_cup"].data.root_pos_w - origins
    for i, (b, _) in enumerate(CASES):
        off = (blue[i] - pink[i]).tolist()
        b = tuple(round(v, 3) for v in blue[i, :2].tolist())
        print(f"RESULT blue {b}: success={ok[i]}  offset blue-pink = ({off[0]:.3f}, {off[1]:.3f}, {off[2]:.3f})")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
