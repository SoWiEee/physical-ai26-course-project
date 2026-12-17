"""State machine for the Franka cup-stacking task."""

from __future__ import annotations

import math
import os

import torch
from isaaclab.utils.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
)

from leisaac.datagen.state_machine.base import StateMachineBase

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
_BLUE_CUP_NAME = "blue_cup"
_PINK_CUP_NAME = "pink_cup"
_EE_BODY_NAME = "panda_hand"
_FRANKA_ARM_JOINT_NAMES = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

_GRIPPER_OPEN = 1.0
_GRIPPER_CLOSE = -1.0

_MAX_CARTESIAN_DELTA = 0.018
_MAX_ROT_DELTA = 0.08
# Course-project fix: far blue cups (> ~0.55 m from the base) failed because the arm was still
# 10-16 cm behind the hover waypoint when phase 0 ended, then descended with a 2-5 cm xy error and
# landed the fingers on the cup rim. Reach the hover point early and give phase 0 time to settle.
_HOVER_REACH_FRACTION = 0.6  # phase-0 interpolation finishes at this fraction of the phase
_IK_DLS_LAMBDA = 0.01
# Course-project recovery demonstrations: if the blue cup is not at least _RETRY_LIFT_MIN above its start
# height when the transport phase begins, or falls below it during transport (missed grasp or drop), open
# the gripper, rise above the cup again (_RETRY_PHASE) and redo approach -> grasp -> lift, at most
# _MAX_RETRIES times. Episodes without a failure are unchanged; saved retry episodes show a recovery.
_RETRY_LIFT_MIN = 0.05
# Default 0 = plain v4/v7 demonstrations; v6r was recorded with CUP_MAX_RETRIES=2 CUP_GRASP_ERROR_PROB=0.5.
_MAX_RETRIES = int(os.environ.get("CUP_MAX_RETRIES", "0"))
_RETRY_PHASE = 7
# The scripted grasp almost never misses, so retries alone yield few recoveries. With probability
# _GRASP_ERROR_PROB the first approach/grasp is aimed _GRASP_MISS_Z_RANGE metres too high, so the gripper
# closes in the air above the cup (injected error); the lift check then triggers a retry, which aims at the
# true grasp height. An xy offset was tried first but tipped the cup over (fingers landed on the rim), which a
# top-down regrasp cannot recover. Episodes without an injected error are unchanged.
_GRASP_ERROR_PROB = float(os.environ.get("CUP_GRASP_ERROR_PROB", "0.0"))
_GRASP_MISS_Z_RANGE = (0.11, 0.14)
# Course-project precision demonstrations (v8): rollouts showed the policy reaching 1-3 cm off-centre above the
# blue cup (missed grasps) and above the pink cup (cup released off-centre, slides off). With probability
# _XY_NOISE_PROB per episode, the hover above the blue cup (phase 0) and above the pink cup (phase 4) is executed
# _XY_NOISE_RANGE metres off-centre in a random direction, then the offset fades out (_XY_NOISE_FADE, fractions
# of the phase) so the arm re-centres before descending. The recorder stores the error-free action (same label
# hook as above), i.e. "move back to the centre", so the policy learns the correction, never the offset.
_XY_NOISE_PROB = float(os.environ.get("CUP_XY_NOISE_PROB", "0.0"))
_XY_NOISE_RANGE = (0.015, 0.03)
_XY_NOISE_FADE = {0: (0.65, 0.88), 4: (0.5, 0.83)}  # phase -> (fade start, fade end)

# Course-project v9: with long blue-to-pink transports (> ~30 cm) the arm was still 11-16 cm short of the
# pink-cup target when phase 4 ended and released short. Defaults keep the v4/v8 timing; v9 top-up recordings
# set CUP_TRANSPORT_STEPS / CUP_RELEASE_STEPS.
_TRANSPORT_STEPS = int(os.environ.get("CUP_TRANSPORT_STEPS", "120"))
_RELEASE_STEPS = int(os.environ.get("CUP_RELEASE_STEPS", "40"))
# Long-transport placements knocked the pink cup over when phase 5 stepped the target straight down 16 cm
# (logs/smdbg_longdist_220.log). CUP_DESCENT_FRACTION > 0 ramps the descent over that fraction of phase 5.
_DESCENT_FRACTION = float(os.environ.get("CUP_DESCENT_FRACTION", "0"))
# With the target tracking the live pink pose, a small push on the pink cup once the cups nest moves the target,
# the arm follows and drags the pink cup further (logs/smdbg_longdist_220_rz165_q.log). CUP_FREEZE_PLACE=1 latches
# the pink pose at the start of phase 5 for phases 5-6.
_FREEZE_PLACE = os.environ.get("CUP_FREEZE_PLACE") == "1"
_DEBUG = os.environ.get("CUP_SM_DEBUG") == "1"  # print end-of-phase diagnostics (no effect on actions)

_HOVER_Z_OFFSET = 0.15
_GRASP_Z_OFFSET = 0.08
_LIFT_Z_OFFSET = 0.25
_RELEASE_Z_OFFSET = float(os.environ.get("CUP_RELEASE_Z", "0.09"))  # v9b: hand rests ~0.175 above pink when nested; 0.09 presses down
_GRIPPER_DOWN_ROLL_W = math.pi
_GRIPPER_DOWN_PITCH_W = 0.0
_GRIPPER_DOWN_YAW_OFFSET_RANGE = (-0.15, 0.15)

_SUCCESS_X_RANGE = (-0.05, 0.05)
_SUCCESS_Y_RANGE = (-0.05, 0.05)

_FRANKA_REST_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 4.0,
    "panda_joint3": 0.0,
    "panda_joint4": -3.0 * math.pi / 4.0,
    "panda_joint5": 0.0,
    "panda_joint6": math.pi / 2.0,
    "panda_joint7": math.pi / 4.0,
    "panda_finger_joint1": 0.04,
    "panda_finger_joint2": 0.04,
}


def _constant_gripper(num_envs: int, device: torch.device, value: float) -> torch.Tensor:
    return torch.full((num_envs, 1), value, device=device)


def _clamp_delta(delta: torch.Tensor, max_norm: float = _MAX_CARTESIAN_DELTA) -> torch.Tensor:
    norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return delta * scale


def _shortest_quat(quat: torch.Tensor) -> torch.Tensor:
    return torch.where(quat[:, 0:1] < 0.0, -quat, quat)


def _find_body_index(robot, body_name: str) -> int:
    if hasattr(robot, "find_bodies"):
        body_ids, _ = robot.find_bodies(body_name)
        if len(body_ids) > 0:
            return int(body_ids[0])

    body_names = getattr(robot.data, "body_names", None)
    if body_names is not None and body_name in body_names:
        return body_names.index(body_name)

    return -1

# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class CupStackingStateMachine(StateMachineBase):
    """Scripted Franka policy for placing the blue cup on the pink cup.

    The cup-stacking environment inherits ``SingleArmFrankaTaskEnvCfg``.  When
    configured with the Franka keyboard/gamepad action setup, the action vector
    is:

    ``[panda_joint1, ..., panda_joint7, gripper]``.

    This state machine therefore tracks world-space waypoints internally and
    converts clipped end-effector pose errors into joint-position targets before
    returning actions.
    """

    MAX_STEPS: int = 720

    def __init__(self) -> None:
        self._step_count: int = 0
        self._episode_done: bool = False
        self._ee_body_idx: int = -1
        self._jacobi_body_idx: int = -1
        self._arm_joint_ids: list[int] = []
        self._jacobi_joint_ids: list[int] = []
        self._initial_ee_pos_w: torch.Tensor | None = None
        self._rest_ee_pos_w: torch.Tensor | None = None
        self._rest_joint_pos: torch.Tensor | None = None
        self._home_start_pos: torch.Tensor | None = None
        self._blue_lift_target_w: torch.Tensor | None = None
        self._pink_above_target_w: torch.Tensor | None = None
        self._pink_stack_target_w: torch.Tensor | None = None
        self._pink_retreat_target_w: torch.Tensor | None = None
        self._gripper_down_yaw_w: torch.Tensor | None = None
        self._gripper_down_yaw_offset_w: torch.Tensor | None = None
        self._event: int = 0
        self._events_dt = [
            260,  # Phase 0: Move above the blue cup (course project: 160 -> 260, see _HOVER_REACH_FRACTION)
            80,  # Phase 1: Approach down to the blue cup
            20,  # Phase 2: Close gripper to grasp
            100,  # Phase 3: Lift blue cup upward
            _TRANSPORT_STEPS,  # Phase 4: Move blue cup above the pink cup
            _RELEASE_STEPS,  # Phase 5: Lower/place and release
            80,  # Phase 6: Move up and away
            100,  # Phase 7 (course project): retry -- open the gripper and rise above the blue cup again
        ]
        self._blue_z0: torch.Tensor | None = None
        self._retries: int = 0
        self._grasp_miss_z: torch.Tensor | None = None
        self._xy_noise: torch.Tensor | None = None  # (num_envs, 2 [phase 0, phase 4], 2 [x, y])
        self._label_action: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        """Record the Franka rest-pose joint state and end-effector position."""
        robot = env.scene["robot"]
        self._ee_body_idx = _find_body_index(robot, _EE_BODY_NAME)
        joint_names = list(robot.data.joint_names)
        missing_joint_names = [
            joint_name for joint_name in _FRANKA_ARM_JOINT_NAMES if joint_name not in joint_names
        ]
        if missing_joint_names:
            raise ValueError(f"Could not find required Franka joints {missing_joint_names} in joints: {joint_names}")
        self._arm_joint_ids = [joint_names.index(joint_name) for joint_name in _FRANKA_ARM_JOINT_NAMES]

        if self._ee_body_idx < 0:
            raise ValueError(f"Could not find required body '{_EE_BODY_NAME}' in Franka bodies.")
        if robot.is_fixed_base:
            self._jacobi_body_idx = self._ee_body_idx - 1
            self._jacobi_joint_ids = self._arm_joint_ids
        else:
            self._jacobi_body_idx = self._ee_body_idx
            self._jacobi_joint_ids = [joint_id + 6 for joint_id in self._arm_joint_ids]

        self._rest_joint_pos = torch.zeros(env.num_envs, len(joint_names), device=env.device)
        for idx, name in enumerate(joint_names):
            if name in _FRANKA_REST_JOINT_POS:
                self._rest_joint_pos[:, idx] = _FRANKA_REST_JOINT_POS[name]

        robot.write_joint_state_to_sim(
            position=self._rest_joint_pos,
            velocity=torch.zeros_like(self._rest_joint_pos),
        )
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        self._rest_ee_pos_w = self._ee_pos_w(robot).clone()

    def success_mask(self, env) -> torch.Tensor:
        """(num_envs,) bool: which envs have the blue cup centered over and above the pink cup."""
        blue_cup_pos = env.scene[_BLUE_CUP_NAME].data.root_pos_w - env.scene.env_origins
        pink_cup_pos = env.scene[_PINK_CUP_NAME].data.root_pos_w - env.scene.env_origins

        done = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        done = torch.logical_and(done, blue_cup_pos[:, 0] < pink_cup_pos[:, 0] + _SUCCESS_X_RANGE[1])
        done = torch.logical_and(done, blue_cup_pos[:, 0] > pink_cup_pos[:, 0] + _SUCCESS_X_RANGE[0])
        done = torch.logical_and(done, blue_cup_pos[:, 1] < pink_cup_pos[:, 1] + _SUCCESS_Y_RANGE[1])
        done = torch.logical_and(done, blue_cup_pos[:, 1] > pink_cup_pos[:, 1] + _SUCCESS_Y_RANGE[0])
        return done

    def check_success(self, env) -> bool:
        """True when every env completed the task."""
        return bool(self.success_mask(env).all().item())

    def pre_step(self, env) -> None:
        """No direct joint override is needed for the cup-stacking phases."""

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]

        blue_cup_pos_w = env.scene[_BLUE_CUP_NAME].data.root_pos_w.clone()
        pink_cup_pos_w = env.scene[_PINK_CUP_NAME].data.root_pos_w.clone()

        device = env.device
        num_envs = env.num_envs
        step = self._step_count

        if step == 0 and self._event == 0:
            self._initial_ee_pos_w = self._ee_pos_w(robot).clone()
            if self._grasp_miss_z is None:  # once per episode (phase 0 also restarts on nothing else)
                inject = torch.rand(num_envs, device=device) < _GRASP_ERROR_PROB
                miss_z = torch.empty(num_envs, device=device).uniform_(*_GRASP_MISS_Z_RANGE)
                self._grasp_miss_z = torch.where(inject, miss_z, torch.zeros_like(miss_z))
                if bool(inject.any()):
                    print(f"[cup_stacking SM] injected grasp error: {self._grasp_miss_z.tolist()} m too high",
                          flush=True)
            if self._xy_noise is None:
                inject = (torch.rand(num_envs, device=device) < _XY_NOISE_PROB).float()[:, None, None]
                radius = torch.empty(num_envs, 2, 1, device=device).uniform_(*_XY_NOISE_RANGE)
                angle = torch.rand(num_envs, 2, 1, device=device) * 2 * math.pi
                self._xy_noise = inject * radius * torch.cat([angle.cos(), angle.sin()], dim=-1)
                if bool(inject.any()):
                    print(f"[cup_stacking SM] injected xy offsets: {self._xy_noise.tolist()}", flush=True)
        if step == 0 and self._event == 1 and self._blue_z0 is None:
            self._blue_z0 = blue_cup_pos_w[:, 2].clone()  # resting height, after the cup settled in phase 0

        if self._event == 4 and self._retries < _MAX_RETRIES and self._blue_z0 is not None:
            lift = blue_cup_pos_w[:, 2] - self._blue_z0
            if bool((lift < _RETRY_LIFT_MIN).any()):
                self._retries += 1
                print(f"[cup_stacking SM] retry {self._retries}: blue cup lift {lift.min().item():.3f} m"
                      f" at phase 4 step {step}", flush=True)
                self._event, self._step_count = _RETRY_PHASE, 0

        target_quat_w = self._gripper_down_quat_w(robot, num_envs, device, robot.data.root_quat_w.dtype)
        target_pos_w, gripper_cmd = self._phase_target(blue_cup_pos_w, pink_cup_pos_w, num_envs, device)
        action = self._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)
        if _DEBUG and (self._step_count == self._events_dt[self._event] - 1
                       or (self._event == 5 and self._step_count % 10 == 0)):  # phase-end (+ phase-5) diagnostics, env 0
            ee = self._ee_pos_w(robot)[0]
            print(f"[cup_stacking SM dbg] phase {self._event} step {self._step_count}: ee_err {torch.linalg.norm(ee - target_pos_w[0]) * 100:.1f} cm"
                  f"  blue-ee xy {((blue_cup_pos_w[0, :2] - ee[:2]) * 100).tolist()} cm"
                  f"  blue-pink {((blue_cup_pos_w[0] - pink_cup_pos_w[0]) * 100).tolist()} cm"
                  f"  dist {torch.linalg.norm(blue_cup_pos_w[0, :2] - pink_cup_pos_w[0, :2]) * 100:.1f} cm"
                  f"  tilt blue {self._tilt_deg(env, _BLUE_CUP_NAME):.1f} pink {self._tilt_deg(env, _PINK_CUP_NAME):.1f} deg"
                  f"  pink_xy {(pink_cup_pos_w[0, :2] - env.scene.env_origins[0, :2]).tolist()}"
                  f"  q {[round(v, 2) for v in self._arm_joint_pos(robot)[0].tolist()]}",
                  flush=True)

        # DART-style labels: the injected error is executed, but the recorder stores the action the
        # error-free script would take in the same state, so the policy never learns to grasp too high.
        self._label_action = None
        if self._retries == 0 and self._grasp_miss_z is not None and self._event in (1, 2) \
                and bool((self._grasp_miss_z > 0).any()):
            shifted = blue_cup_pos_w.clone()
            shifted[:, 2] += self._grasp_miss_z
            exec_pos_w, exec_gripper = self._phase_target(shifted, pink_cup_pos_w, num_envs, device)
            self._label_action = action
            action = self._joint_position_franka_action(env, exec_pos_w, target_quat_w, exec_gripper)
            self._install_label_hook(env)
        elif self._xy_noise is not None and self._event in _XY_NOISE_FADE and bool(self._xy_noise.any()):
            start, end = _XY_NOISE_FADE[self._event]
            frac = self._step_count / self._events_dt[self._event]
            weight = min(max((end - frac) / (end - start), 0.0), 1.0)
            if weight > 0.0:
                exec_pos_w = target_pos_w.clone()
                exec_pos_w[:, :2] += weight * self._xy_noise[:, 0 if self._event == 0 else 1]
                self._label_action = action
                action = self._joint_position_franka_action(env, exec_pos_w, target_quat_w, gripper_cmd)
                self._install_label_hook(env)
        return action

    def _phase_target(self, blue_cup_pos_w, pink_cup_pos_w, num_envs, device):
        if self._event == 0:
            return self._phase_move_above_target(blue_cup_pos_w, num_envs, device)
        if self._event == 1:
            return self._phase_approach_blue(blue_cup_pos_w, num_envs, device)
        if self._event == 2:
            return self._phase_grasp_blue(blue_cup_pos_w, num_envs, device)
        if self._event == 3:
            return self._phase_lift_blue(blue_cup_pos_w, num_envs, device)
        if self._event == 4:
            return self._phase_move_above_pink(pink_cup_pos_w, num_envs, device)
        if _FREEZE_PLACE and self._event in (5, 6):  # latch the pink cup pose once, see _FREEZE_PLACE
            if self._pink_stack_target_w is None:
                self._pink_stack_target_w = pink_cup_pos_w.clone()
            pink_cup_pos_w = self._pink_stack_target_w
        if self._event == 5:
            return self._phase_lower_to_release(pink_cup_pos_w, num_envs, device)
        if self._event == _RETRY_PHASE:
            target_pos_w = blue_cup_pos_w.clone()
            target_pos_w[:, 2] += _HOVER_Z_OFFSET
            return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)
        return self._phase_lift_away(pink_cup_pos_w, num_envs, device)

    def _install_label_hook(self, env) -> None:
        """Make the recorder store self._label_action instead of the executed action. IsaacLab's step() runs
        process_action (which sets the executed joint targets), then record_pre_step (which records
        action_manager.action), then apply_action, so overwriting action_manager.action in between changes
        only what is recorded."""
        manager = env.action_manager
        if getattr(manager, "_cup_sm_label_hook", False):
            return
        original = manager.process_action

        def process_action(action: torch.Tensor) -> None:
            original(action)
            if self._label_action is not None:
                manager._action[:] = self._label_action.to(manager._action.device)

        manager.process_action = process_action
        manager._cup_sm_label_hook = True

    def _phase_move_above_target(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        target_pos_w[:, 2] += _HOVER_Z_OFFSET
        if self._initial_ee_pos_w is not None:
            denom = max(int(_HOVER_REACH_FRACTION * (self._events_dt[0] - 1)), 1)
            alpha = min(self._step_count / denom, 1.0)
            target_pos_w = (1.0 - alpha) * self._initial_ee_pos_w + alpha * target_pos_w
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_approach_blue(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        target_pos_w[:, 2] += _GRASP_Z_OFFSET
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_grasp_blue(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lift_blue(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        target_pos_w[:, 2] += _LIFT_Z_OFFSET
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_move_above_pink(self, pink_cup_pos_w, num_envs, device):
        target_pos_w = pink_cup_pos_w.clone()
        target_pos_w[:, 2] += _LIFT_Z_OFFSET
        #target_pos_w[:, 1] += 0.01 # +y 1cm
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lower_to_release(self, pink_cup_pos_w, num_envs, device):
        target_pos_w = pink_cup_pos_w.clone()
        target_pos_w[:, 2] += _RELEASE_Z_OFFSET
        #target_pos_w[:, 1] += 0.01 # +y 1cm
        if _DESCENT_FRACTION > 0.0:  # lower along a ramp instead of stepping the target straight down
            alpha = min(self._step_count / max(int(_DESCENT_FRACTION * (self._events_dt[5] - 1)), 1), 1.0)
            target_pos_w[:, 2] += (1.0 - alpha) * (_LIFT_Z_OFFSET - _RELEASE_Z_OFFSET)
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lift_away(self, pink_cup_pos_w, num_envs, device):
        target_pos_w = pink_cup_pos_w.clone()
        target_pos_w[:, 2] += _LIFT_Z_OFFSET
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def advance(self) -> None:
        """Advance the scripted timeline."""
        if self._episode_done:
            return

        self._step_count += 1
        if self._step_count < self._events_dt[self._event]:
            return

        self._step_count = 0
        if self._event == _RETRY_PHASE:
            self._event = 1  # retry: approach -> grasp -> lift again
            return
        self._event += 1
        if self._event >= _RETRY_PHASE:
            self._episode_done = True

    def reset(self) -> None:
        """Reset per-episode state while keeping setup-time Franka calibration."""
        self._step_count = 0
        self._episode_done = False
        self._event = 0
        self._initial_ee_pos_w = None
        self._blue_z0 = None
        self._retries = 0
        self._grasp_miss_z = None
        self._xy_noise = None
        self._label_action = None
        self._home_start_pos = None
        self._blue_lift_target_w = None
        self._pink_above_target_w = None
        self._pink_stack_target_w = None
        self._pink_retreat_target_w = None
        self._gripper_down_yaw_w = None
        self._gripper_down_yaw_offset_w = None

    # ------------------------------------------------------------------
    @staticmethod
    def _tilt_deg(env, name: str) -> float:
        up = quat_apply(env.scene[name].data.root_quat_w[:1], torch.tensor([[0.0, 0.0, 1.0]], device=env.device))
        return math.degrees(math.acos(max(-1.0, min(1.0, up[0, 2].item()))))

    def _ee_pos_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_pos_w[:, body_idx, :]

    def _ee_quat_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_quat_w[:, body_idx, :]

    def _joint_position_franka_action(
        self,
        env,
        target_pos_w: torch.Tensor,
        target_quat_w: torch.Tensor,
        gripper_cmd: torch.Tensor,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_w = robot.data.root_quat_w
        root_quat_inv = quat_inv(root_quat_w)

        target_pos_root = quat_apply(root_quat_inv, target_pos_w - root_pos_w)
        ee_pos_root = quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        delta_pos_root = _clamp_delta(target_pos_root - ee_pos_root)

        delta_quat_w = _shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        delta_rot_w = axis_angle_from_quat(delta_quat_w)
        delta_rot_root = _clamp_delta(quat_apply(root_quat_inv, delta_rot_w), _MAX_ROT_DELTA)

        pose_delta_root = torch.cat([delta_pos_root, delta_rot_root], dim=-1)
        joint_pos_target = self._arm_joint_pos(robot) + self._compute_delta_joint_pos(
            pose_delta_root, self._ee_jacobian_root(robot)
        )
        joint_pos_target = self._clamp_arm_joint_pos(robot, joint_pos_target)
        return torch.cat([joint_pos_target, gripper_cmd], dim=-1)

    def _arm_joint_pos(self, robot) -> torch.Tensor:
        if not self._arm_joint_ids:
            raise RuntimeError("CupStackingStateMachine.setup() must run before requesting actions.")
        return robot.data.joint_pos[:, self._arm_joint_ids]

    def _ee_jacobian_root(self, robot) -> torch.Tensor:
        if self._jacobi_body_idx < 0 or not self._jacobi_joint_ids:
            raise RuntimeError("CupStackingStateMachine.setup() must run before requesting actions.")

        jacobian = robot.root_physx_view.get_jacobians()[
            :, self._jacobi_body_idx, :, self._jacobi_joint_ids
        ].clone()
        root_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w))
        jacobian[:, :3, :] = torch.bmm(root_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(root_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    def _compute_delta_joint_pos(self, pose_delta: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        jacobian_t = torch.transpose(jacobian, dim0=1, dim1=2)
        lambda_matrix = (_IK_DLS_LAMBDA**2) * torch.eye(
            jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype
        )
        delta_joint_pos = (
            jacobian_t @ torch.inverse(jacobian @ jacobian_t + lambda_matrix) @ pose_delta.unsqueeze(-1)
        )
        return delta_joint_pos.squeeze(-1)

    def _clamp_arm_joint_pos(self, robot, joint_pos: torch.Tensor) -> torch.Tensor:
        joint_pos_limits = getattr(robot.data, "soft_joint_pos_limits", None)
        if joint_pos_limits is None:
            joint_pos_limits = getattr(robot.data, "joint_pos_limits", None)
        if joint_pos_limits is None:
            return joint_pos

        arm_joint_pos_limits = joint_pos_limits[:, self._arm_joint_ids, :]
        return torch.clamp(joint_pos, arm_joint_pos_limits[..., 0], arm_joint_pos_limits[..., 1])

    def _gripper_down_quat_w(
        self, robot, num_envs: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if self._gripper_down_yaw_w is None or self._gripper_down_yaw_w.shape[0] != num_envs:
            base_yaw = self._current_hand_heading_yaw_w(robot).to(device=device, dtype=dtype)
            self._gripper_down_yaw_offset_w = torch.empty(num_envs, device=device, dtype=dtype).uniform_(
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[0],
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[1],
            )
            self._gripper_down_yaw_w = (base_yaw + self._gripper_down_yaw_offset_w).clone()

        roll = torch.full((num_envs,), _GRIPPER_DOWN_ROLL_W, device=device, dtype=dtype)
        pitch = torch.full((num_envs,), _GRIPPER_DOWN_PITCH_W, device=device, dtype=dtype)
        yaw = self._gripper_down_yaw_w.to(device=device, dtype=dtype)
        return quat_from_euler_xyz(roll, pitch, yaw)

    def _current_hand_heading_yaw_w(self, robot) -> torch.Tensor:
        quat_w = self._ee_quat_w(robot)
        local_x = torch.zeros(quat_w.shape[0], 3, device=quat_w.device, dtype=quat_w.dtype)
        local_y = torch.zeros_like(local_x)
        local_x[:, 0] = 1.0
        local_y[:, 1] = 1.0

        hand_x_w = quat_apply(quat_w, local_x)
        hand_y_w = quat_apply(quat_w, local_y)
        yaw_from_x = torch.atan2(hand_x_w[:, 1], hand_x_w[:, 0])
        yaw_from_y = torch.atan2(hand_y_w[:, 0], -hand_y_w[:, 1])

        x_is_horizontal = torch.linalg.norm(hand_x_w[:, :2], dim=-1) > 1e-4
        return torch.where(x_is_horizontal, yaw_from_x, yaw_from_y)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_episode_done(self) -> bool:
        return self._episode_done

    @property
    def step_count(self) -> int:
        return self._step_count
