# ============================================================
# Developed by: Harish Surya N S
# Internship: Rane Madras Limited
# Project: Synchronization of Two Dobot Nova 5 Collaborative Robots
# Year: 2026
# ============================================================

#!/usr/bin/env python3
"""
XYZ_Points_and_Coordinates.py — Camera-Vision Dual Dobot Nova 5 Teach & Replay Tool

A vision-native teach & replay workflow for a dual Dobot Nova 5 system.
Stores positions as camera-frame XYZ coordinates instead of joint angles.

Hard Requirements:
  - Requires a live RealSense camera stream on startup. Refuses execution if camera fails.
  - All outputs and CSV files stored strictly in:
      /home/harish-surya-n-s/dobot_v4_ws/Antigravity/Point_to_Point/

Data Format (CSV):
  - pointN.csv (independent point):   bot_id, x, y, z (Camera XYZ mm)
  - coordN.csv (synchronized coord):  b1x, b1y, b1z, b2x, b2y, b2z (Camera XYZ mm)
  - homeN.csv  (synchronized home):   b1x, b1y, b1z, b2x, b2y, b2z (Camera XYZ mm)
  - Order_XYZ.csv                     kind, label (recorded teach sequence)

Commands:
  d              toggle drag mode ON / OFF
  s              enable both bots + drag mode
  h              teach next home position (auto: h1, h2, ...) — click Bot1 target + Z, click Bot2 target + Z
  p              teach next point (auto: p1, p2, ...) — click pixel + Z + select bot (1 or 2)
  c              teach next coordinate point (auto: c1, c2, ...) — click Bot1 target + Z, click Bot2 target + Z
  eh1, eh2...    re-teach / overwrite an existing home in place
  ep1, ep2...    re-teach / overwrite an existing point in place
  ec1, ec2...    re-teach / overwrite an existing coordinate in place
  goh1, goh2...  move both bots directly to a specific taught home
  gop1, gop2...  move specified bot directly to a taught point
  goc1, goc2...  move both bots in synchronized motion to a taught coordinate
  points         list all taught points/coordinates, in recorded order
  homes          list all taught homes
  clear          delete all taught points/coordinates (homes NOT affected)
  clearhomes     delete all taught homes (h1 recreated as default)
  run            go to h1 -> replay p's and c's in recorded order
  r              run automated alarm recovery ladder on both bots
  q              EMERGENCY STOP — halt both bots immediately
  exit           quit
"""

import os
import sys
import glob
import time
import re
import math
import csv
import shutil
import select
import termios
import tty
import threading
import argparse
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

import numpy as np
import cv2
import pyrealsense2 as rs

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor

from dobot_msgs_v4.srv import (
    GetPose, MovL, MovJ, ClearError, EnableRobot, DisableRobot, RequestControl,
    RobotMode, StartDrag, StopDrag, SpeedFactor, ServoJ, GetAngle, InverseKin
)

from recover import RecoveryEngine

try:
    from dobot_msgs_v4.srv import EmergencyStop
except ImportError:
    EmergencyStop = None

try:
    from dobot_msgs_v4.srv import Stop
except ImportError:
    Stop = None

try:
    from dobot_msgs_v4.srv import GetErrorID
except ImportError:
    GetErrorID = None


# ── Configuration & Paths ──────────────────────────────────────────────────
BASE_DIR = Path("/home/harish-surya-n-s/dobot_v4_ws/Antigravity/Point_to_Point/XYZ_Vision_Points")
ORDER_PATH = BASE_DIR / "Order_XYZ.csv"

CALIB_DIR = Path("/home/harish-surya-n-s/dobot_v4_ws/Antigravity/Calibration/CalibrationData/Data2")
CALIB_PATHS = {
    1: CALIB_DIR / "bot1" / "calib_bot1_eye2hand.npy",
    2: CALIB_DIR / "bot2" / "calib_bot2_eye2hand.npy",
}

TOOL_INDEX = {1: 2, 2: 2}
NS = {1: "/bot1", 2: "/bot2"}
MOVE_SPEED = 30  # Motion speed percentage (%)

# Hardware Safety Boundaries (mm in robot base frame, matching Cobot_Calibration_Check.py)
CAMERA_HEIGHT_MM  = 665.0  # HARD CEILING PLANE REFERENCE
Z_MIN_TABLE_FLOOR = 10.0   # HARD FLOOR REFERENCE

WORKSPACE_BOUNDS = {
    'X': (-650.0, 650.0),
    'Y': (-850.0, 850.0),
    'Z': (Z_MIN_TABLE_FLOOR, CAMERA_HEIGHT_MM),
}

# Candidate stream configs for RealSense
STREAM_CANDIDATES = [
    (1280, 720, 30),
    (1280, 720, 15),
    (848, 480, 30),
    (640, 480, 30),
]

SAFE_MODES = {5, 6, 7, 8}
WATCH_POLL_DT = 0.25

# Default Home Camera XYZ positions (mm) for Bot 1 and Bot 2 if home1.csv does not exist
DEFAULT_HOME_B1_CAM = (150.0, -200.0, 500.0)
DEFAULT_HOME_B2_CAM = (-150.0, -200.0, 500.0)


# ── RealSense Camera Helper ────────────────────────────────────────────────
def start_realsense_pipeline():
    """Starts RealSense color & depth streams with resolution/FPS fallback. Returns (pipeline, profile, intrinsics) or raises RuntimeError."""
    pipeline = rs.pipeline()
    config = rs.config()

    profile = None
    for w, h, fps in STREAM_CANDIDATES:
        try:
            config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
            config.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
            profile = pipeline.start(config)
            print(f"[REALSENSE] Successfully started Color & Depth stream at {w}x{h} ({fps} FPS)")
            break
        except Exception:
            config = rs.config()
            continue

    if profile is None:
        try:
            profile = pipeline.start()
            print("[REALSENSE] Started default RealSense pipeline profile.")
        except Exception as e:
            raise RuntimeError(f"RealSense camera failed to start: {e}")

    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intrinsics = color_stream.get_intrinsics()
    return pipeline, profile, intrinsics


# ── Transform & Workspace Functions ───────────────────────────────────────
def load_calibration_matrix(bot_id: int) -> np.ndarray:
    """Loads 4x4 eye-to-hand transformation matrix for specified bot_id."""
    matrix_path = CALIB_PATHS[bot_id]
    if not matrix_path.exists():
        raise FileNotFoundError(f"Calibration matrix for Bot {bot_id} not found at: {matrix_path}")

    H = np.load(matrix_path)
    if H.shape != (4, 4):
        raise ValueError(f"Matrix at {matrix_path} has shape {H.shape}, expected (4, 4)")
    return H


def camera_to_robot_base(x_cam: float, y_cam: float, z_cam: float, H_cam2base: np.ndarray) -> Tuple[float, float, float]:
    """Transforms 3D camera coordinates (mm) to robot base coordinates (mm)."""
    p_cam_hom = np.array([x_cam, y_cam, z_cam, 1.0], dtype=np.float64)
    p_robot_hom = H_cam2base @ p_cam_hom
    return float(p_robot_hom[0]), float(p_robot_hom[1]), float(p_robot_hom[2])


def robot_base_to_camera(x_bot: float, y_bot: float, z_bot: float, H_cam2base: np.ndarray) -> Tuple[float, float, float]:
    """Transforms 3D robot base coordinates (mm) back to camera coordinates (mm)."""
    H_inv = np.linalg.inv(H_cam2base)
    p_bot_hom = np.array([x_bot, y_bot, z_bot, 1.0], dtype=np.float64)
    p_cam_hom = H_inv @ p_bot_hom
    return float(p_cam_hom[0]), float(p_cam_hom[1]), float(p_cam_hom[2])


def clamp_and_check_workspace(x: float, y: float, z_raw: float, z_offset_mm: float, bot_id: int):
    """Evaluates workspace safety boundaries and returns (valid_bounds, bounds_msg, z_safe)."""
    z_safe = z_raw + z_offset_mm

    x_min, x_max = WORKSPACE_BOUNDS['X']
    y_min, y_max = WORKSPACE_BOUNDS['Y']
    z_min, z_max = WORKSPACE_BOUNDS['Z']

    reasons = []
    if not (x_min <= x <= x_max):
        reasons.append(f"X ({x:.1f}mm) out of range [{x_min}, {x_max}]")
    if not (y_min <= y <= y_max):
        reasons.append(f"Y ({y:.1f}mm) out of range [{y_min}, {y_max}]")
    if z_safe < z_min:
        reasons.append(f"Z ({z_safe:.1f}mm) below minimum floor table height ({z_min}mm)")
    if z_safe > z_max:
        reasons.append(f"Z ({z_safe:.1f}mm) exceeds camera height ceiling ({z_max}mm)")

    valid = len(reasons) == 0
    msg = "; ".join(reasons) if not valid else "OK"
    return valid, msg, z_safe


# ── CSV File Helpers ───────────────────────────────────────────────────────
def write_xyz_csv(path: Path, b1x: float, b1y: float, b1z: float, b2x: float, b2y: float, b2z: float):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["b1x", "b1y", "b1z", "b2x", "b2y", "b2z"])
        w.writerow([f"{b1x:.4f}", f"{b1y:.4f}", f"{b1z:.4f}", f"{b2x:.4f}", f"{b2y:.4f}", f"{b2z:.4f}"])


def read_xyz_csv(path: Path) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    with open(path, "r", newline="") as f:
        row = next(csv.DictReader(f))
    b1 = (float(row["b1x"]), float(row["b1y"]), float(row["b1z"]))
    b2 = (float(row["b2x"]), float(row["b2y"]), float(row["b2z"]))
    return b1, b2


# ── Single Robot Interface Class ──────────────────────────────────────────
class Bot:
    """Client interface for a single Dobot Nova 5 robot arm."""

    def __init__(self, node: Node, bot_id: int):
        self.node = node
        self.bot_id = bot_id
        self.ns = NS[bot_id]
        self.label = f"Bot{bot_id}"

        def create_cli(srv_type, srv_name: str):
            return node.create_client(srv_type, f"{self.ns}/srv/{srv_name}")

        self.cli_request = create_cli(RequestControl, "RequestControl")
        self.cli_enable = create_cli(EnableRobot, "EnableRobot")
        self.cli_disable = create_cli(DisableRobot, "DisableRobot")
        self.cli_startdrag = create_cli(StartDrag, "StartDrag")
        self.cli_stopdrag = create_cli(StopDrag, "StopDrag")
        self.cli_movl = create_cli(MovL, "MovL")
        self.cli_movj = create_cli(MovJ, "MovJ")
        self.cli_getpose = create_cli(GetPose, "GetPose")
        self.cli_getangle = create_cli(GetAngle, "GetAngle")
        self.cli_ik = create_cli(InverseKin, "InverseKin")
        self.cli_servoj = create_cli(ServoJ, "ServoJ")
        self.cli_speed = create_cli(SpeedFactor, "SpeedFactor")
        self.cli_mode = create_cli(RobotMode, "RobotMode")
        self.cli_clear = create_cli(ClearError, "ClearError")
        self.cli_estop = create_cli(EmergencyStop, "EmergencyStop") if EmergencyStop else None
        self.cli_stop = create_cli(Stop, "Stop") if Stop else None
        self.cli_errid = create_cli(GetErrorID, "GetErrorID") if GetErrorID else None

    def _call(self, cli, req, timeout: float = 5.0):
        if cli is None:
            return None
        if not cli.wait_for_service(timeout_sec=timeout):
            print(f"[{self.label}] Service unavailable: {cli.srv_name}")
            return None
        fut = cli.call_async(req)
        deadline = time.monotonic() + timeout
        while not fut.done():
            if time.monotonic() > deadline:
                print(f"[{self.label}] Service call timed out: {cli.srv_name}")
                return None
            time.sleep(0.005)
        return fut.result()

    def enable(self) -> bool:
        res = self._call(self.cli_request, RequestControl.Request())
        if res is None or res.res != 0:
            return False
        time.sleep(0.2)
        res = self._call(self.cli_enable, EnableRobot.Request(), timeout=12.0)
        return res is not None and res.res == 0

    def start_drag(self) -> bool:
        res = self._call(self.cli_startdrag, StartDrag.Request())
        return res is not None and res.res == 0

    def stop_drag(self) -> bool:
        res = self._call(self.cli_stopdrag, StopDrag.Request())
        return res is not None and res.res == 0

    def set_speed(self, pct: int) -> bool:
        req = SpeedFactor.Request()
        req.ratio = int(pct)
        res = self._call(self.cli_speed, req)
        return res is not None and res.res == 0

    def mode(self) -> Optional[int]:
        res = self._call(self.cli_mode, RobotMode.Request(), timeout=2.0)
        if res is None or res.res != 0:
            return None
        try:
            return int(res.robot_return.strip().strip("{}"))
        except Exception:
            return None

    def read_tcp(self) -> Optional[List[float]]:
        res = self._call(self.cli_getpose, GetPose.Request(user=0, tool=int(TOOL_INDEX.get(self.bot_id, 0))), timeout=3.0)
        if res and res.res == 0 and res.robot_return:
            match = re.search(r'\{([^}]+)\}', res.robot_return)
            if match:
                raw_items = [x.strip() for x in match.group(1).split(',') if x.strip()]
                if len(raw_items) >= 6:
                    try:
                        return [float(x) for x in raw_items[:6]]
                    except ValueError:
                        pass
            nums = re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', res.robot_return)
            if len(nums) == 7:
                return [float(n) for n in nums[1:7]]
            elif len(nums) >= 6:
                return [float(n) for n in nums[:6]]
        return None

    def send_motion_cmd(self, target_pose: List[float], use_movj: bool = True, timeout: float = 12.0) -> bool:
        """Sends Cartesian motion command (MovJ or MovL)."""
        cli = self.cli_movj if use_movj else self.cli_movl
        req = MovJ.Request() if use_movj else MovL.Request()
        req.mode = False  # False = Cartesian coordinate mode (X, Y, Z, Rx, Ry, Rz)
        req.a = float(target_pose[0])
        req.b = float(target_pose[1])
        req.c = float(target_pose[2])
        req.d = float(target_pose[3])
        req.e = float(target_pose[4])
        req.f = float(target_pose[5])
        req.param_value = []

        res = self._call(cli, req, timeout=timeout)
        return res is not None and res.res == 0

    def get_angle(self, timeout: float = 5.0) -> Optional[Tuple[float, ...]]:
        res = self._call(self.cli_getangle, GetAngle.Request(), timeout=timeout)
        if res is None or res.res != 0 or not res.robot_return:
            return None
        try:
            match = re.search(r'\{([^}]+)\}', res.robot_return)
            raw_str = match.group(1) if match else res.robot_return
            nums = [float(n) for n in re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', raw_str)]
            if len(nums) == 7:
                return tuple(nums[1:7])
            elif len(nums) >= 6:
                return tuple(nums[:6])
        except Exception:
            pass
        return None

    def inverse_kin(self, target_pose: List[float]) -> Optional[Tuple[float, ...]]:
        """Compute Inverse Kinematics for Cartesian pose [X, Y, Z, Rx, Ry, Rz]."""
        if self.cli_ik is None:
            return None
        req = InverseKin.Request()
        req.x = float(target_pose[0])
        req.y = float(target_pose[1])
        req.z = float(target_pose[2])
        req.rx = float(target_pose[3])
        req.ry = float(target_pose[4])
        req.rz = float(target_pose[5])
        req.use_joint_near = ""
        req.user = "0"
        req.tool = str(TOOL_INDEX.get(self.bot_id, 0))

        res = self._call(self.cli_ik, req, timeout=3.0)
        if res and res.res == 0 and res.robot_return:
            try:
                match = re.search(r'\{([^}]+)\}', res.robot_return)
                raw_str = match.group(1) if match else res.robot_return
                nums = [float(n) for n in re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', raw_str)]
                if len(nums) == 7:
                    return tuple(nums[1:7])
                elif len(nums) >= 6:
                    return tuple(nums[:6])
            except Exception:
                pass
        return None

    def servoj_async(self, pt: Tuple[float, ...]):
        """Asynchronous ServoJ call for lockstep streaming."""
        if self.cli_servoj is None or not self.cli_servoj.service_is_ready():
            return None
        req = ServoJ.Request()
        req.a, req.b, req.c, req.d, req.e, req.f = pt
        req.param_value = []
        return self.cli_servoj.call_async(req)

    def servoj_blocking(self, pt: Tuple[float, ...], timeout: float = 3.0) -> bool:
        """Blocking ServoJ call to prime streaming connection."""
        req = ServoJ.Request()
        req.a, req.b, req.c, req.d, req.e, req.f = pt
        req.param_value = []
        res = self._call(self.cli_servoj, req, timeout=timeout)
        return res is not None and res.res == 0

    def emergency_stop(self) -> bool:
        """Halt robot immediately using EmergencyStop(1) and Stop() queue flush."""
        ok = False
        if self.cli_estop is not None and rclpy.ok():
            req = EmergencyStop.Request()
            req.value = 1
            res = self._call(self.cli_estop, req, timeout=2.0)
            if res is not None and getattr(res, "res", 0) == 0:
                ok = True

        if self.cli_stop is not None and rclpy.ok():
            self._call(self.cli_stop, Stop.Request(), timeout=2.0)

        print(f"[{self.label}] EmergencyStop {'sent' if ok else 'FAILED to send'}")
        return ok


# ── Main Controller Node Class ───────────────────────────────────────────────
class XYZTeachRepeatController(Node):
    """Main Vision-Native XYZ Teach & Replay Controller Node."""

    def __init__(self, pipeline, intrinsics):
        super().__init__("xyz_points_and_coordinates")
        self.pipeline = pipeline
        self.intrinsics = intrinsics

        self.bot1 = Bot(self, 1)
        self.bot2 = Bot(self, 2)
        self.bots = {1: self.bot1, 2: self.bot2}

        self.H_cam2base = {
            1: load_calibration_matrix(1),
            2: load_calibration_matrix(2),
        }

        self.drag_active = False
        self.recovery_engine = RecoveryEngine(self)

        BASE_DIR.mkdir(parents=True, exist_ok=True)

        self.homes = self._load_homes()
        if not self.homes:
            b1_default_cam = robot_base_to_camera(-250.0, 350.0, 200.0, self.H_cam2base[1])
            b2_default_cam = robot_base_to_camera(250.0, 350.0, 200.0, self.H_cam2base[2])
            write_xyz_csv(BASE_DIR / "h1.csv", *b1_default_cam, *b2_default_cam)
            self.homes = [("h1", b1_default_cam, b2_default_cam)]
            print(f"No saved homes found — created default 'h1.csv' in {BASE_DIR}")

        self.points = self._load_points()

    def parallel(self, fn):
        out = [None, None]

        def run(i, b):
            out[i] = fn(b)

        ts = [threading.Thread(target=run, args=(i, b)) for i, b in enumerate([self.bot1, self.bot2])]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return out

    def cmd_toggle_drag(self):
        if not self.drag_active:
            print("Enabling robots and starting Drag mode...")
            if not all(self.parallel(lambda b: b.enable())):
                print("Enable failed on one or both bots")
                return
            if not all(self.parallel(lambda b: b.start_drag())):
                print("Drag mode failed on one or both bots")
                return
            self.drag_active = True
            print("Drag mode: ON. Move freely by hand, then type 'p', 'c', 'h', or 'ep<N>', 'ec<N>', 'eh<N>' to teach/edit.")
        else:
            print("Disabling Drag mode...")
            self.parallel(lambda b: b.stop_drag())
            self.drag_active = False
            print("Drag mode: OFF. Robots locked.")

    def get_projected_tcp_pixel(self, bot_id: int) -> Tuple[Optional[int], Optional[int]]:
        """Reads live TCP pose for bot_id, converts base XYZ to camera XYZ, and projects to 2D pixel coordinates."""
        try:
            bot = self.bots[bot_id]
            H = self.H_cam2base[bot_id]
            tcp = bot.read_tcp()
            if tcp is None:
                return None, None
            x_bot, y_bot, z_bot = tcp[0], tcp[1], tcp[2]
            x_cam, y_cam, z_cam = robot_base_to_camera(x_bot, y_bot, z_bot, H)
            if z_cam <= 0:
                return None, None
            px = int((x_cam * self.intrinsics.fx / z_cam) + self.intrinsics.ppx)
            py = int((y_cam * self.intrinsics.fy / z_cam) + self.intrinsics.ppy)
            return px, py
        except Exception:
            return None, None

    def cmd_s(self):
        self.cmd_toggle_drag()

    def cmd_estop(self):
        print("\n*** EMERGENCY STOP TRIGGERED ***")
        self.parallel(lambda b: b.emergency_stop())
        self.drag_active = False

    def cmd_recover(self):
        print("\nRunning automated alarm recovery ladder...")
        success = self.recovery_engine.recover_both(max_attempts=5)
        if success:
            self.drag_active = False
            print("✔ Recovery successful. Both bots enabled (Mode 5).")
        else:
            print("⚠ Recovery uncompleted on one or both bots.")

    def _watch(self, abort_flag: threading.Event, stop_event: threading.Event):
        while not stop_event.is_set() and not abort_flag.is_set():
            m1 = self.bot1.mode()
            m2 = self.bot2.mode()
            if m1 not in SAFE_MODES or m2 not in SAFE_MODES:
                print(f"\n*** STOP/FAULT DETECTED (Bot1 mode={m1}, Bot2 mode={m2}) — aborting both bots ***")
                abort_flag.set()
                self.parallel(lambda b: b.emergency_stop())
                return
            time.sleep(WATCH_POLL_DT)

    def _run_watched(self, work_fn):
        abort_flag = threading.Event()
        stop_event = threading.Event()
        watchdog = threading.Thread(target=self._watch, args=(abort_flag, stop_event))
        watchdog.start()

        def _instant_key_listener():
            if not sys.stdin.isatty():
                return
            try:
                old_settings = termios.tcgetattr(sys.stdin)
                tty.setcbreak(sys.stdin.fileno())
                while not stop_event.is_set() and not abort_flag.is_set():
                    rlist, _, _ = select.select([sys.stdin], [], [], 0.05)
                    if rlist:
                        ch = sys.stdin.read(1)
                        if ch.lower() in ("q", " "):
                            print("\n*** INSTANT EMERGENCY STOP TRIGGERED ***")
                            abort_flag.set()
                            self.parallel(lambda b: b.emergency_stop())
                            break
            except Exception:
                pass
            finally:
                try:
                    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
                except Exception:
                    pass

        key_thread = threading.Thread(target=_instant_key_listener, daemon=True)
        key_thread.start()

        result = work_fn(abort_flag)
        stop_event.set()
        watchdog.join()
        key_thread.join(timeout=0.2)
        return result, abort_flag.is_set()

    # ── Physical Drag-Mode Capture Helper ─────────────────────────────────
    def _capture_current_xyz(self) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
        """Reads current TCP pose for Bot 1 & Bot 2 and converts robot base XYZ to camera XYZ."""
        tcp1 = self.bot1.read_tcp()
        tcp2 = self.bot2.read_tcp()
        if tcp1 is None or tcp2 is None:
            print("[ERROR] Failed to read current TCP pose for one or both bots!")
            return None

        b1_cam = robot_base_to_camera(tcp1[0], tcp1[1], tcp1[2], self.H_cam2base[1])
        b2_cam = robot_base_to_camera(tcp2[0], tcp2[1], tcp2[2], self.H_cam2base[2])

        print(f"  Bot 1 Base XYZ: [{tcp1[0]:.1f}, {tcp1[1]:.1f}, {tcp1[2]:.1f}] mm -> Camera XYZ: [{b1_cam[0]:.1f}, {b1_cam[1]:.1f}, {b1_cam[2]:.1f}] mm")
        print(f"  Bot 2 Base XYZ: [{tcp2[0]:.1f}, {tcp2[1]:.1f}, {tcp2[2]:.1f}] mm -> Camera XYZ: [{b2_cam[0]:.1f}, {b2_cam[1]:.1f}, {b2_cam[2]:.1f}] mm")

        return b1_cam, b2_cam

    # ── Data File Load / Sync Helpers ─────────────────────────────────────
    def _load_homes(self):
        homes = []
        for path in sorted(BASE_DIR.glob("h*.csv")):
            m = re.match(r"h(\d+)\.csv$", path.name)
            if not m:
                continue
            label = f"h{m.group(1)}"
            try:
                b1, b2 = read_xyz_csv(path)
                homes.append((label, b1, b2))
            except Exception as e:
                print(f"Warning: Could not read {path}: {e}")
        homes.sort(key=lambda h: int(re.match(r"h(\d+)$", h[0]).group(1)))
        return homes

    def _next_home_label(self):
        existing = [int(m.group(1)) for lbl, _, _ in self.homes for m in [re.match(r"h(\d+)$", lbl)] if m]
        n = (max(existing) + 1) if existing else 1
        return f"h{n}"

    def _load_points(self):
        pts = []
        loaded_labels = set()

        if ORDER_PATH.exists():
            try:
                with open(ORDER_PATH, "r", newline="") as f:
                    for row in csv.reader(f):
                        if not row or len(row) < 2:
                            continue
                        kind, label = row[0].strip(), row[1].strip()
                        path = BASE_DIR / f"{label}.csv"
                        if not path.exists():
                            print(f"Warning: {path} listed in {ORDER_PATH.name} but missing — skipping")
                            continue
                        b1, b2 = read_xyz_csv(path)
                        pts.append((kind, label, (b1, b2)))
                        loaded_labels.add(label)
            except Exception as e:
                print(f"Warning: Failed reading {ORDER_PATH}: {e}")

        unlisted = []
        for path in BASE_DIR.glob("*.csv"):
            if path.name.lower() in ("order.csv", "order_xyz.csv") or path.name.startswith("h"):
                continue
            m = re.match(r"^(p|c)(\d+)\.csv$", path.name)
            if m:
                label = f"{m.group(1)}{m.group(2)}"
                if label not in loaded_labels:
                    unlisted.append((m.group(1), int(m.group(2)), label, path))

        if unlisted:
            unlisted.sort(key=lambda x: (x[0], x[1]))
            newly_added = False
            for prefix, num, label, path in unlisted:
                kind = "point" if prefix == "p" else "coord"
                try:
                    b1, b2 = read_xyz_csv(path)
                    pts.append((kind, label, (b1, b2)))
                    loaded_labels.add(label)
                    newly_added = True
                except Exception as e:
                    print(f"Warning: Could not read auto-discovered {path}: {e}")

            if newly_added:
                print(f"Auto-discovered point/coord CSV files. Synced {ORDER_PATH.name}.")
                self._rewrite_order(pts)

        return pts

    def _rewrite_order(self, pts):
        try:
            with open(ORDER_PATH, "w", newline="") as f:
                w = csv.writer(f)
                for kind, label, _ in pts:
                    w.writerow([kind, label])
        except Exception as e:
            print(f"Warning: Could not update {ORDER_PATH}: {e}")

    def _append_order(self, kind: str, label: str):
        with open(ORDER_PATH, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([kind, label])

    def _next_label(self, kind: str) -> str:
        prefix = "p" if kind == "point" else "c"
        existing = [int(m.group(1)) for lbl in (l for k, l, _ in self.points if k == kind) for m in [re.match(rf"{prefix}(\d+)$", lbl)] if m]
        n = (max(existing) + 1) if existing else 1
        return f"{prefix}{n}"

    # ── Menu Command Implementations ──────────────────────────────────────
    def cmd_teach_home(self):
        label = self._next_home_label()
        print(f"\n[TEACH HOME] Capturing Drag-Mode Home Pose '{label}'...")
        res = self._capture_current_xyz()
        if res is None:
            return
        b1_cam, b2_cam = res
        write_xyz_csv(BASE_DIR / f"{label}.csv", *b1_cam, *b2_cam)
        self.homes.append((label, b1_cam, b2_cam))
        print(f"Saved {label} -> {BASE_DIR / (label + '.csv')} ({len(self.homes)} homes saved)")

    def cmd_teach_point(self):
        label = self._next_label("point")
        print(f"\n[TEACH POINT] Capturing Drag-Mode Independent Point '{label}'...")
        res = self._capture_current_xyz()
        if res is None:
            return
        b1_cam, b2_cam = res
        write_xyz_csv(BASE_DIR / f"{label}.csv", *b1_cam, *b2_cam)
        self.points.append(("point", label, (b1_cam, b2_cam)))
        self._append_order("point", label)

        n_p = sum(1 for k, *_ in self.points if k == "point")
        n_c = sum(1 for k, *_ in self.points if k == "coord")
        print(f"Saved {label} -> {BASE_DIR / (label + '.csv')} ({n_p} points, {n_c} coords saved)")

    def cmd_teach_coord(self):
        label = self._next_label("coord")
        print(f"\n[TEACH COORD] Capturing Drag-Mode Synchronized Coordinate Point '{label}'...")
        res = self._capture_current_xyz()
        if res is None:
            return
        b1_cam, b2_cam = res
        write_xyz_csv(BASE_DIR / f"{label}.csv", *b1_cam, *b2_cam)
        self.points.append(("coord", label, (b1_cam, b2_cam)))
        self._append_order("coord", label)

        n_p = sum(1 for k, *_ in self.points if k == "point")
        n_c = sum(1 for k, *_ in self.points if k == "coord")
        print(f"Saved {label} -> {BASE_DIR / (label + '.csv')} ({n_p} points, {n_c} coords saved)")

    def cmd_edit(self, kind: str, label: str):
        if kind == "home":
            existing_idx = next((i for i, (lbl, _, _) in enumerate(self.homes) if lbl == label), None)
            if existing_idx is None:
                print(f"No home named '{label}' to edit. Teach it first with 'h'.")
                return
            print(f"\n[EDIT HOME] Re-teaching Home Pose '{label}'...")
            res = self._capture_current_xyz()
            if res is None:
                return
            b1_cam, b2_cam = res
            write_xyz_csv(BASE_DIR / f"{label}.csv", *b1_cam, *b2_cam)
            self.homes[existing_idx] = (label, b1_cam, b2_cam)
            print(f"Overwrote {label} -> {BASE_DIR / (label + '.csv')}")
        else:
            existing_idx = next((i for i, (k, lbl, _) in enumerate(self.points) if lbl == label), None)
            if existing_idx is None:
                tag = "point" if kind == "point" else "coordinate"
                cmd_hint = "p" if kind == "point" else "c"
                print(f"No {tag} named '{label}' to edit. Teach it first with '{cmd_hint}'.")
                return
            print(f"\n[EDIT {kind.upper()}] Re-teaching '{label}'...")
            res = self._capture_current_xyz()
            if res is None:
                return
            b1_cam, b2_cam = res
            write_xyz_csv(BASE_DIR / f"{label}.csv", *b1_cam, *b2_cam)
            orig_kind = self.points[existing_idx][0]
            self.points[existing_idx] = (orig_kind, label, (b1_cam, b2_cam))
            print(f"Overwrote {label} -> {BASE_DIR / (label + '.csv')}")

    def cmd_list_homes(self):
        if not self.homes:
            print("No homes taught.")
            return
        print("\n--- TAUGHT HOMES (CAMERA XYZ mm) ---")
        for label, b1, b2 in self.homes:
            print(f"  {label}: Bot1 Camera XYZ={[round(v,1) for v in b1]}  Bot2 Camera XYZ={[round(v,1) for v in b2]}")

    def cmd_list_points(self):
        if not self.points:
            print("Nothing taught yet. Use 'd' or 's' then 'p' or 'c' to teach.")
            return
        print("\n--- TAUGHT POINTS & COORDINATES (CAMERA XYZ mm) ---")
        for kind, label, (b1, b2) in self.points:
            tag = "POINT" if kind == "point" else "COORD"
            print(f"  [{tag}] {label}: Bot1 Camera XYZ={[round(v,1) for v in b1]}  Bot2 Camera XYZ={[round(v,1) for v in b2]}")
        n_p = sum(1 for k, *_ in self.points if k == "point")
        n_c = sum(1 for k, *_ in self.points if k == "coord")
        print(f"Total: {n_p} points, {n_c} coordinates, {len(self.points)} steps overall.")

    def cmd_clear_homes(self):
        for path in BASE_DIR.glob("h*.csv"):
            path.unlink()
        b1_default_cam = robot_base_to_camera(-250.0, 350.0, 200.0, self.H_cam2base[1])
        b2_default_cam = robot_base_to_camera(250.0, 350.0, 200.0, self.H_cam2base[2])
        write_xyz_csv(BASE_DIR / "h1.csv", *b1_default_cam, *b2_default_cam)
        self.homes = [("h1", b1_default_cam, b2_default_cam)]
        print("All homes cleared — 'h1.csv' recreated as default home.")

    def cmd_clear(self):
        files_to_delete = list(BASE_DIR.glob("p*.csv")) + list(BASE_DIR.glob("c*.csv"))
        if ORDER_PATH.exists():
            files_to_delete.append(ORDER_PATH)
        if not files_to_delete and not self.points:
            print("No points or coordinates to clear.")
            return

        backup_dir = BASE_DIR / "backups" / time.strftime("cleared_%Y%m%d_%H%M%S")
        backup_dir.mkdir(parents=True, exist_ok=True)
        for path in files_to_delete:
            if path.exists():
                shutil.copy2(path, backup_dir / path.name)
                path.unlink()
        self.points = []
        print(f"All points and coordinates cleared (backed up to {backup_dir.name}). Homes were not affected.")

    # ── Motion Replay Engine ──────────────────────────────────────────────
    def _execute_point_replay(self, bot_id: int, cam_xyz: Tuple[float, float, float], abort_flag: threading.Event, z_offset_mm: float = 0.0) -> bool:
        """Executes straight point-to-point motion to converted robot base XYZ for single bot."""
        if abort_flag.is_set():
            return False

        bot = self.bots[bot_id]
        H = self.H_cam2base[bot_id]

        x_bot, y_bot, z_bot_raw = camera_to_robot_base(cam_xyz[0], cam_xyz[1], cam_xyz[2], H)
        valid, msg, z_bot = clamp_and_check_workspace(x_bot, y_bot, z_bot_raw, z_offset_mm, bot_id)

        if not valid:
            print(f"[SAFETY REJECT] Bot {bot_id} target position out of workspace bounds: {msg}")
            return False

        current_pose = bot.read_tcp()
        if current_pose is None:
            print(f"[ERROR] Could not read TCP pose for Bot {bot_id}")
            return False

        # Downward tool orientation (Rx=180, Ry=0, Rz=current)
        rx, ry, rz = 180.0, 0.0, current_pose[5]
        target_pose = [x_bot, y_bot, z_bot, rx, ry, rz]

        print(f"  -> Moving Bot {bot_id} to Robot Base XYZ [{x_bot:.1f}, {y_bot:.1f}, {z_bot:.1f}] mm...")
        return bot.send_motion_cmd(target_pose, use_movj=True)

    def _execute_coord_replay(self, b1_cam: Tuple[float, float, float], b2_cam: Tuple[float, float, float], abort_flag: threading.Event, z_offset_mm: float = 0.0) -> bool:
        """Executes true synchronized lockstep motion for both bots to converted target XYZs."""
        if abort_flag.is_set():
            return False

        x1_bot, y1_bot, z1_bot_raw = camera_to_robot_base(b1_cam[0], b1_cam[1], b1_cam[2], self.H_cam2base[1])
        valid1, msg1, z1_bot = clamp_and_check_workspace(x1_bot, y1_bot, z1_bot_raw, z_offset_mm, 1)

        x2_bot, y2_bot, z2_bot_raw = camera_to_robot_base(b2_cam[0], b2_cam[1], b2_cam[2], self.H_cam2base[2])
        valid2, msg2, z2_bot = clamp_and_check_workspace(x2_bot, y2_bot, z2_bot_raw, z_offset_mm, 2)

        if not valid1 or not valid2:
            if not valid1:
                print(f"[SAFETY REJECT] Bot 1 target out of bounds: {msg1}")
            if not valid2:
                print(f"[SAFETY REJECT] Bot 2 target out of bounds: {msg2}")
            return False

        current_pose1 = self.bot1.read_tcp()
        current_pose2 = self.bot2.read_tcp()
        if current_pose1 is None or current_pose2 is None:
            print("[ERROR] Could not read TCP pose for one or both bots")
            return False

        target_pose1 = [x1_bot, y1_bot, z1_bot, 180.0, 0.0, current_pose1[5]]
        target_pose2 = [x2_bot, y2_bot, z2_bot, 180.0, 0.0, current_pose2[5]]

        start_j1 = self.bot1.get_angle()
        start_j2 = self.bot2.get_angle()

        target_j1 = self.bot1.inverse_kin(target_pose1)
        target_j2 = self.bot2.inverse_kin(target_pose2)

        if start_j1 is None or start_j2 is None or target_j1 is None or target_j2 is None:
            print("[LOCKSTEP] Inverse Kinematics or GetAngle unavailable — fallback to parallel MovJ motion.")
            res = [False, False]
            def move_bot(idx, bot_id, target):
                res[idx] = self.bots[bot_id].send_motion_cmd(target, use_movj=True)
            ts = [
                threading.Thread(target=move_bot, args=(0, 1, target_pose1)),
                threading.Thread(target=move_bot, args=(1, 2, target_pose2)),
            ]
            for t in ts: t.start()
            for t in ts: t.join()
            return all(res)

        d1 = [target_j1[i] - start_j1[i] for i in range(6)]
        d2 = [target_j2[i] - start_j2[i] for i in range(6)]
        biggest = max(max(abs(d) for d in d1), max(abs(d) for d in d2))

        target_deg_per_sec = (MOVE_SPEED / 100.0) * 35.0 + 5.0
        duration_sec = max(1.2, (biggest / target_deg_per_sec) * 1.2)
        n_steps = max(24, int(math.ceil(duration_sec / C_STEP_DT)))

        print(f"  [LOCKSTEP STREAMING] Replaying synchronized coordinate for Bot1 & Bot2 in {n_steps} steps...")

        prime_ok = [None, None]
        def prime(i, bot, pt):
            prime_ok[i] = bot.servoj_blocking(pt, timeout=5.0)

        ts = [
            threading.Thread(target=prime, args=(0, self.bot1, start_j1)),
            threading.Thread(target=prime, args=(1, self.bot2, start_j2)),
        ]
        for t in ts: t.start()
        for t in ts: t.join()

        if not all(prime_ok):
            print("[LOCKSTEP ERROR] ServoJ priming failed on one or both bots")
            return False

        start_time = time.monotonic()
        for s in range(1, n_steps + 1):
            if abort_flag.is_set():
                return False

            target_time = start_time + (s * C_STEP_DT)
            frac = smootherstep(s / n_steps)
            pt1 = tuple(start_j1[i] + d1[i] * frac for i in range(6))
            pt2 = tuple(start_j2[i] + d2[i] * frac for i in range(6))

            self.bot1.servoj_async(pt1)
            self.bot2.servoj_async(pt2)

            now = time.monotonic()
            sleep_dur = target_time - now
            if sleep_dur > 0:
                time.sleep(sleep_dur)

        return True

    def cmd_goto_home(self, label: str):
        home = next((h for h in self.homes if h[0] == label), None)
        if home is None:
            print(f"No home named '{label}'. Use 'homes' to list what's taught.")
            return
        m1, m2 = self.bot1.mode(), self.bot2.mode()
        if m1 not in SAFE_MODES or m2 not in SAFE_MODES:
            print(f"One or both bots not ready (Bot1={m1}, Bot2={m2}). Run 'r' to recover.")
            return

        self.parallel(lambda b: b.set_speed(MOVE_SPEED))
        print(f"Moving to {label}...")
        _, b1_cam, b2_cam = home
        results, aborted = self._run_watched(lambda af: self._execute_coord_replay(b1_cam, b2_cam, af))
        if aborted:
            print("Aborted due to fault/stop.")
        else:
            print(f"At {label}." if results else f"Failed to reach {label}")

    def cmd_goto_point(self, label: str):
        pt = next((p for p in self.points if p[1] == label), None)
        if pt is None:
            print(f"No point/coordinate named '{label}'. Use 'points' to list what's taught.")
            return
        m1, m2 = self.bot1.mode(), self.bot2.mode()
        if m1 not in SAFE_MODES or m2 not in SAFE_MODES:
            print(f"One or both bots not ready (Bot1={m1}, Bot2={m2}). Run 'r' to recover.")
            return

        kind, _, (b1_cam, b2_cam) = pt
        self.parallel(lambda b: b.set_speed(MOVE_SPEED))
        print(f"Moving to {label} ({'independent P2P' if kind == 'point' else 'synchronized'})...")

        if kind == "point":
            def move_both_p2p(af):
                res = [False, False]
                def m1(): res[0] = self._execute_point_replay(1, b1_cam, af)
                def m2(): res[1] = self._execute_point_replay(2, b2_cam, af)
                t1, t2 = threading.Thread(target=m1), threading.Thread(target=m2)
                t1.start(); t2.start()
                t1.join(); t2.join()
                return all(res)
            results, aborted = self._run_watched(move_both_p2p)
        else:
            results, aborted = self._run_watched(lambda af: self._execute_coord_replay(b1_cam, b2_cam, af))

        if aborted:
            print("Aborted due to fault/stop.")
        else:
            print(f"At {label}." if results else f"Failed to reach {label}")

    def cmd_run(self):
        if not self.points:
            print("Nothing taught yet. Use 'd' or 's' then 'p' / 'c' first.")
            return

        m1, m2 = self.bot1.mode(), self.bot2.mode()
        if m1 not in SAFE_MODES or m2 not in SAFE_MODES:
            print(f"One or both bots not ready (Bot1={m1}, Bot2={m2}). Run 'r' to recover.")
            return

        self.parallel(lambda b: b.set_speed(MOVE_SPEED))

        # 1. Move to home (h1)
        h1_label, b1_home, b2_home = self.homes[0]
        print(f"Moving to starting Home ({h1_label})...")
        ok, aborted = self._run_watched(lambda af: self._execute_coord_replay(b1_home, b2_home, af))
        if aborted or not ok:
            print("Failed to reach home — aborting sequence.")
            return

        # 2. Sequential replay of taught p's and c's
        for kind, label, (b1_cam, b2_cam) in self.points:
            if kind == "point":
                print(f"Replaying {label} (independent point)...")
                def move_both_p2p(af, p1=b1_cam, p2=b2_cam):
                    res = [False, False]
                    def m1(): res[0] = self._execute_point_replay(1, p1, af)
                    def m2(): res[1] = self._execute_point_replay(2, p2, af)
                    t1, t2 = threading.Thread(target=m1), threading.Thread(target=m2)
                    t1.start(); t2.start()
                    t1.join(); t2.join()
                    return all(res)
                ok, aborted = self._run_watched(move_both_p2p)
            else:
                print(f"Replaying {label} (synchronized coordinate)...")
                ok, aborted = self._run_watched(lambda af, p1=b1_cam, p2=b2_cam: self._execute_coord_replay(p1, p2, af))

            if aborted or not ok:
                print(f"Aborted sequence at step {label}.")
                return

        print("\n✔ All sequence points executed successfully.")


COMMANDS = [
    ("d", "Toggle Drag (teach) mode ON / OFF"),
    ("s", "Enable both bots + start Drag mode"),
    ("h", "Teach next home (auto: h1, h2, ...) — captures both bots"),
    ("p", "Teach next point (auto: p1, p2, ...) — captures both bots"),
    ("c", "Teach next coordinate (auto: c1, c2, ...) — captures both bots"),
    ("eh1, eh2..", "Re-teach / overwrite an existing home in place"),
    ("ep1, ep2..", "Re-teach / overwrite an existing point in place"),
    ("ec1, ec2..", "Re-teach / overwrite an existing coordinate in place"),
    ("goh1, goh2..", "Move both bots directly to a specific taught home"),
    ("gop1, gop2..", "Move both bots directly (P2P) to a taught point"),
    ("goc1, goc2..", "Move both bots synchronized to a taught coordinate"),
    ("points", "List all taught points and coordinates in recorded order"),
    ("homes", "List all taught homes"),
    ("clear", "Delete all points/coordinates (homes NOT affected)"),
    ("clearhomes", "Delete all taught homes (h1 recreated as default)"),
    ("run", "Go to h1 -> replay p's and c's in recorded order"),
    ("r", "Run automated alarm recovery ladder on both bots"),
    ("q", "EMERGENCY STOP — halt both bots immediately"),
    ("exit", "Quit"),
]


def print_menu():
    width = max(len(f"{c:<14} {d}") for c, d in COMMANDS) + 4
    title = "Vision-Native XYZ Teach & Repeat — Dual Dobot Nova 5"
    width = max(width, len(title) + 2)
    print("+" + "-" * width + "+")
    print("| " + title.ljust(width - 1) + "|")
    print("+" + "-" * width + "+")
    for c, d in COMMANDS:
        print("| " + f"{c:<14} {d}".ljust(width - 1) + "|")
    print("+" + "-" * width + "+")
    print(f"Data files stored in: {BASE_DIR}")


GOTO_HOME_RE = re.compile(r"^goh(\d+)$")
GOTO_POINT_RE = re.compile(r"^gop(\d+)$")
GOTO_COORD_RE = re.compile(r"^goc(\d+)$")

EDIT_POINT_RE = re.compile(r"^ep(\d+)$")
EDIT_COORD_RE = re.compile(r"^ec(\d+)$")
EDIT_HOME_RE = re.compile(r"^eh(\d+)$")


# Color Segmentation Thresholds (Blue Tray & Tool Tip Overlay)
HSV_BLUE_LOW     = np.array([95, 100, 50])
HSV_BLUE_HIGH    = np.array([130, 255, 255])
MIN_TRAY_AREA_PX = 4000

HSV_RED_LOW1     = np.array([0, 100, 100])
HSV_RED_HIGH1    = np.array([10, 255, 255])
HSV_RED_LOW2     = np.array([160, 100, 100])
HSV_RED_HIGH2    = np.array([180, 255, 255])
MIN_TOOL_AREA_PX = 200

C_STEP_DT = 0.05

def smootherstep(frac: float) -> float:
    frac = max(0.0, min(1.0, frac))
    return frac * frac * frac * (frac * (frac * 6.0 - 15.0) + 10.0)


def render_detection_overlay(display_img: np.ndarray, b1_pixel: Tuple[Optional[int], Optional[int]], b2_pixel: Tuple[Optional[int], Optional[int]]) -> np.ndarray:
    """Renders non-blocking live detection overlay:
       - Blue Tray bounding box, center pick point, and Bot 1 / Bot 2 approach '+' markers.
       - Calibration-projected 2D pixel markers for Bot 1 & Bot 2 TCPs (colored distinctly).
    """
    h, w = display_img.shape[:2]
    hsv = cv2.cvtColor(display_img, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    # 1. Blue Tray Detection & Edge Approach Points
    mask_blue = cv2.inRange(hsv, HSV_BLUE_LOW, HSV_BLUE_HIGH)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, kernel)
    contours_blue, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_trays = [c for c in contours_blue if cv2.contourArea(c) >= MIN_TRAY_AREA_PX]
    if valid_trays:
        largest_tray = max(valid_trays, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest_tray)
        box = np.int32(cv2.boxPoints(rect))
        cv2.drawContours(display_img, [box], 0, (255, 150, 0), 2)

        # Center Pick Point (Yellow)
        cx, cy = int(rect[0][0]), int(rect[0][1])
        cv2.drawMarker(display_img, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(display_img, f"Blue Tray Center ({cx}, {cy})", (max(10, cx - 90), max(25, cy - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        # Compute Tray Edge Approach Points for Bot 1 (left) and Bot 2 (right)
        sorted_box = sorted(box.tolist(), key=lambda p: p[0])
        p_l1, p_l2 = sorted_box[0], sorted_box[1]
        ax1, ay1 = int((p_l1[0] + p_l2[0]) / 2), int((p_l1[1] + p_l2[1]) / 2)

        p_r1, p_r2 = sorted_box[2], sorted_box[3]
        ax2, ay2 = int((p_r1[0] + p_r2[0]) / 2), int((p_r1[1] + p_r2[1]) / 2)

        # Draw '+' crosshair markers at approach points (Green for Bot1, Magenta for Bot2)
        cv2.drawMarker(display_img, (ax1, ay1), (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
        cv2.putText(display_img, f"Bot1 Approach ({ax1}, {ay1})", (max(10, ax1 - 110), max(25, ay1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.drawMarker(display_img, (ax2, ay2), (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
        cv2.putText(display_img, f"Bot2 Approach ({ax2}, {ay2})", (max(10, ax2 + 15), max(25, ay2 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

    # 2. Calibration-Projected Live Bot TCP Markers (Bot1 = Green, Bot2 = Magenta)
    px1, py1 = b1_pixel
    if px1 is not None and py1 is not None and 0 <= px1 < w and 0 <= py1 < h:
        cv2.circle(display_img, (px1, py1), 9, (0, 255, 0), 2)
        cv2.drawMarker(display_img, (px1, py1), (0, 255, 0), cv2.MARKER_TRIANGLE_DOWN, 15, 2)
        cv2.putText(display_img, f"Bot1 ({px1}, {py1})", (max(10, px1 - 35), max(25, py1 - 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    px2, py2 = b2_pixel
    if px2 is not None and py2 is not None and 0 <= px2 < w and 0 <= py2 < h:
        cv2.circle(display_img, (px2, py2), 9, (255, 0, 255), 2)
        cv2.drawMarker(display_img, (px2, py2), (255, 0, 255), cv2.MARKER_TRIANGLE_DOWN, 15, 2)
        cv2.putText(display_img, f"Bot2 ({px2}, {py2})", (max(10, px2 - 35), max(25, py2 - 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)

    return display_img


class CameraViewerThread(threading.Thread):
    """Dedicated background thread for non-blocking RealSense camera stream & overlay rendering."""

    def __init__(self, pipeline, ctrl):
        super().__init__(daemon=True)
        self.pipeline = pipeline
        self.ctrl = ctrl
        self.running = True

    def run(self):
        cv2.namedWindow("XYZ Teach & Repeat — Live Camera Stream", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("XYZ Teach & Repeat — Live Camera Stream", 1280, 720)

        while self.running:
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=1000)
                color_frame = frames.get_color_frame()
                if not color_frame:
                    continue

                color_img = np.asanyarray(color_frame.get_data())

                # Live calibration-projection of Bot 1 and Bot 2 TCP poses
                b1_pixel = self.ctrl.get_projected_tcp_pixel(1)
                b2_pixel = self.ctrl.get_projected_tcp_pixel(2)

                display_img = render_detection_overlay(color_img.copy(), b1_pixel, b2_pixel)

                cv2.imshow("XYZ Teach & Repeat — Live Camera Stream", display_img)
                cv2.waitKey(1)
            except Exception:
                time.sleep(0.01)

        cv2.destroyAllWindows()

    def stop(self):
        self.running = False


def main():
    print("""
===========================================================================
  VISION-NATIVE XYZ TEACH & REPEAT TOOL — DUAL DOBOT NOVA 5
===========================================================================
""")

    # Hard Camera Dependency Verification
    print("[STARTUP] Initializing RealSense Camera Pipeline...")
    try:
        pipeline, profile, intrinsics = start_realsense_pipeline()
    except Exception as e:
        print(f"\n[CRITICAL HARDWARE ERROR] Camera initialization failed!\n{e}")
        print("[ABORT] XYZ_Points_and_Coordinates.py requires a live RealSense camera stream to operate. Exiting.")
        sys.exit(1)

    rclpy.init()
    ctrl = XYZTeachRepeatController(pipeline, intrinsics)
    ex = MultiThreadedExecutor()
    ex.add_node(ctrl)
    threading.Thread(target=ex.spin, daemon=True).start()

    print_menu()
    viewer_thread = CameraViewerThread(pipeline, ctrl)
    viewer_thread.start()

    try:
        while True:
            try:
                cmd = input("\n> ").strip().lower()
            except EOFError:
                break

            m_h = GOTO_HOME_RE.match(cmd)
            m_p = GOTO_POINT_RE.match(cmd)
            m_c = GOTO_COORD_RE.match(cmd)
            m_ep = EDIT_POINT_RE.match(cmd)
            m_ec = EDIT_COORD_RE.match(cmd)
            m_eh = EDIT_HOME_RE.match(cmd)

            if cmd == "s":
                ctrl.cmd_s()
            elif cmd == "d":
                ctrl.cmd_toggle_drag()
            elif cmd == "q":
                ctrl.cmd_estop()
            elif cmd == "r":
                ctrl.cmd_recover()
            elif cmd in ("exit", "quit"):
                break
            elif cmd == "h":
                ctrl.cmd_teach_home()
            elif cmd == "homes":
                ctrl.cmd_list_homes()
            elif cmd == "clearhomes":
                ctrl.cmd_clear_homes()
            elif cmd == "p":
                ctrl.cmd_teach_point()
            elif cmd == "c":
                ctrl.cmd_teach_coord()
            elif cmd == "points":
                ctrl.cmd_list_points()
            elif cmd == "clear":
                ctrl.cmd_clear()
            elif cmd == "run":
                ctrl.cmd_run()
            elif m_ep:
                ctrl.cmd_edit("point", f"p{m_ep.group(1)}")
            elif m_ec:
                ctrl.cmd_edit("coord", f"c{m_ec.group(1)}")
            elif m_eh:
                ctrl.cmd_edit("home", f"h{m_eh.group(1)}")
            elif m_h:
                ctrl.cmd_goto_home(f"h{m_h.group(1)}")
            elif m_p:
                ctrl.cmd_goto_point(f"p{m_p.group(1)}")
            elif m_c:
                ctrl.cmd_goto_point(f"c{m_c.group(1)}")
            else:
                print(f"Unknown command: '{cmd}'")
                print_menu()

    finally:
        viewer_thread.stop()
        ex.shutdown()
        ctrl.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print("\n[INFO] Cleanup completed. Terminated.")


if __name__ == "__main__":
    main()
