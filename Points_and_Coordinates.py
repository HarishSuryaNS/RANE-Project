# ============================================================
# Developed by: Harish Surya N S
# Internship: Rane Madras Limited
# Project: Synchronization of Two Dobot Nova 5 Collaborative Robots
# Year: 2026
# ============================================================

#!/usr/bin/env python3
"""
Dobot Nova 5 — Dual Point-to-Point + Coordinate-Locked Teach & Repeat

Commands:
  d              toggle drag mode ON / OFF
  s              enable both bots + drag mode
  h              teach next home position (auto: h1, h2, h3, ...)
  p              teach next point (auto: p1, p2, ...) — independent motion
  c              teach next coordinate-locked point (auto: c1, c2, ...) —
                 synchronized motion, for segments where both bots are
                 rigidly connected (e.g. carrying a shared object)
  eh1, eh2...    re-teach / overwrite an existing home in place
  ep1, ep2...    re-teach / overwrite an existing point in place
  ec1, ec2...    re-teach / overwrite an existing coordinate in place
  goh1, goh2,... move both bots directly to a specific taught home
  gop1, gop2,... move both bots directly (MovJ, no sync) to a taught point
  goc1, goc2,... move both bots directly (MovJ, no sync) to a taught coordinate
  points         list all taught points/coordinates, in recorded order
  homes          list all taught homes
  clear          delete all taught points/coordinates (p's and c's) — homes
                 are NOT affected
  clearhomes     delete all taught homes (h1 gets recreated as default)
  run            go to h1 -> replay p's (independent) and c's (locked), in order
  r              run automated alarm recovery ladder on both bots
  q              EMERGENCY STOP — halt both bots immediately
  exit           quit

STORAGE
-------
Every home, point, and coordinate is saved as its OWN csv file in BASE_DIR:
    h1.csv, h2.csv, ...
    p1.csv, p2.csv, ...
    c1.csv, c2.csv, ...
Each file holds one row: b1j1..b1j6,b2j1..b2j6 (Bot1's 6 joints, then Bot2's).

The sequence of (kind,label) is recorded in order.csv.
"""

import sys
import select
import termios
import tty
import csv
import re
import time
import math
import shutil
import threading
from pathlib import Path
from typing import Optional, Tuple, List

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import JointState

from dobot_msgs_v4.srv import (
    StartDrag, StopDrag, EnableRobot, RequestControl,
    SpeedFactor, RobotMode, RelJointMovJ, GetAngle, ServoJ,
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


# --- Smart Path Resolution ---
SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_points_dir() -> Path:
    """Locate point CSV dataset directory (prefer data/points if present, fallback to local directory)."""
    target = SCRIPT_DIR / "data" / "points"
    if target.exists():
        return target
    return SCRIPT_DIR


BASE_DIR = resolve_points_dir()
ORDER_PATH = BASE_DIR / "order.csv"

# --- Configuration Constants ---
NS = {"bot1": "/bot1", "bot2": "/bot2"}
MOVE_SPEED = 30  # Default motion speed percentage (%)

# --- Lockstep ('c') Move Tuning ---
C_MAX_STEP_DEG = 1.0  # Max degrees any joint moves per lockstep tick
C_STEP_DT = 0.05       # Lockstep tick period (20Hz streaming)

# 5 = Enabled Idle (Ready), 6 = Backdrive (Drag Mode), 7 = Running, 8 = Active Jogging
SAFE_MODES = {5, 6, 7, 8}

# --- Watchdog & Query Parameters ---
WATCH_POLL_DT = 0.25  # Watchdog polling period in seconds

# Retry/backoff parameters for GetAngle queries to avoid TCP queue contention
GET_ANGLE_RETRIES = 5
GET_ANGLE_TIMEOUT = 5.0
GET_ANGLE_RETRY_SLEEP = 0.3

# Default Home positions (joint angles in degrees)
DEFAULT_HOME_B1 = (34.1, 43.4, 96.0, 7.9, -190.6, -132.0)
DEFAULT_HOME_B2 = (333.1, -33.9, -107.5, -1.3, -169.9, -129.7)


def rad2deg(r: float) -> float:
    return r * 180.0 / math.pi


def smootherstep(frac: float) -> float:
    """Ken Perlin's smootherstep — smooth S-curve ease-in/ease-out interpolation."""
    frac = max(0.0, min(1.0, frac))
    return frac * frac * frac * (frac * (frac * 6.0 - 15.0) + 10.0)


def write_pose_csv(path: Path, j1: Tuple[float, ...], j2: Tuple[float, ...]):
    """Save joint angles for Bot1 and Bot2 to a CSV file."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"b1j{i}" for i in range(1, 7)] + [f"b2j{i}" for i in range(1, 7)])
        w.writerow([f"{v:.4f}" for v in j1] + [f"{v:.4f}" for v in j2])


def read_pose_csv(path: Path) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Read joint angles for Bot1 and Bot2 from a CSV file."""
    with open(path, "r", newline="") as f:
        row = next(csv.DictReader(f))
    j1 = tuple(float(row[f"b1j{i}"]) for i in range(1, 7))
    j2 = tuple(float(row[f"b2j{i}"]) for i in range(1, 7))
    return j1, j2


class Bot:
    """Client interface for a single Dobot Nova 5 robot arm."""

    def __init__(self, node: Node, ns: str, label: str):
        self.node = node
        self.ns = ns
        self.label = label
        self._joints = None
        self._lock = threading.Lock()

        def create_cli(srv_type, srv_name: str):
            return node.create_client(srv_type, f"{ns}/srv/{srv_name}")

        self.cli_request = create_cli(RequestControl, "RequestControl")
        self.cli_enable = create_cli(EnableRobot, "EnableRobot")
        self.cli_startdrag = create_cli(StartDrag, "StartDrag")
        self.cli_stopdrag = create_cli(StopDrag, "StopDrag")
        self.cli_reljointmovj = create_cli(RelJointMovJ, "RelJointMovJ")
        self.cli_servoj = create_cli(ServoJ, "ServoJ")
        self.cli_getangle = create_cli(GetAngle, "GetAngle")
        self.cli_speed = create_cli(SpeedFactor, "SpeedFactor")
        self.cli_mode = create_cli(RobotMode, "RobotMode")
        self.cli_estop = create_cli(EmergencyStop, "EmergencyStop") if EmergencyStop else None
        self.cli_stop = create_cli(Stop, "Stop") if Stop else None
        self.cli_errid = create_cli(GetErrorID, "GetErrorID") if GetErrorID else None

        node.create_subscription(JointState, f"{ns}/joint_states_robot", self._joint_cb, 10)

    def _joint_cb(self, msg: JointState):
        with self._lock:
            self._joints = tuple(rad2deg(p) for p in msg.position[:6])

    def joints(self) -> Optional[Tuple[float, ...]]:
        with self._lock:
            return self._joints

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

    def get_angle(self, timeout: float = GET_ANGLE_TIMEOUT) -> Optional[Tuple[float, ...]]:
        res = self._call(self.cli_getangle, GetAngle.Request(), timeout=timeout)
        if res is None or res.res != 0:
            return None
        try:
            raw = res.robot_return.strip().strip("{}")
            vals = [float(x) for x in raw.split(",")]
            if len(vals) != 6:
                return None
            return tuple(vals)
        except Exception:
            return None

    def joint_movj(self, target: Tuple[float, ...], timeout: float = 15.0, abort_flag: Optional[threading.Event] = None) -> bool:
        """Independent controller-planned relative move to target joint pose."""
        current = None
        for attempt in range(1, GET_ANGLE_RETRIES + 1):
            if abort_flag is not None and abort_flag.is_set():
                return False
            current = self.get_angle(timeout=GET_ANGLE_TIMEOUT)
            if current is not None:
                break
            print(f"[{self.label}] GetAngle attempt {attempt}/{GET_ANGLE_RETRIES} timed out — retrying")
            time.sleep(GET_ANGLE_RETRY_SLEEP)

        if current is None:
            print(f"[{self.label}] GetAngle failed after {GET_ANGLE_RETRIES} attempts — cannot compute move")
            return False

        delta = tuple(target[i] - current[i] for i in range(6))
        max_delta = max(abs(d) for d in delta)

        # If already at target (< 0.1 deg delta), skip redundant zero-distance RelJointMovJ call
        if max_delta < 0.1:
            time.sleep(0.15)
            return True

        req = RelJointMovJ.Request()
        req.a, req.b, req.c, req.d, req.e, req.f = delta
        req.param_value = []

        res = self._call(self.cli_reljointmovj, req, timeout=timeout)
        if res is None or res.res != 0:
            return False

        time.sleep(0.15)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if abort_flag is not None and abort_flag.is_set():
                return False
            now = self.joints()
            if now:
                err = max(abs(now[i] - target[i]) for i in range(6))
                if err < 1.0:
                    time.sleep(0.15)
                    return True
            time.sleep(0.1)
        return True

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

    def mode(self) -> Optional[int]:
        res = self._call(self.cli_mode, RobotMode.Request(), timeout=2.0)
        if res is None or res.res != 0:
            return None
        try:
            return int(res.robot_return.strip().strip("{}"))
        except Exception:
            return None

    def error_id(self) -> Optional[str]:
        if self.cli_errid is None:
            return None
        res = self._call(self.cli_errid, GetErrorID.Request(), timeout=2.0)
        if res is None:
            return None
        try:
            return res.robot_return.strip()
        except Exception:
            return None

    def emergency_stop(self) -> bool:
        """Halt robot immediately using EmergencyStop(1) and Stop() queue flush."""
        ok = False
        if self.cli_estop is not None and rclpy.ok():
            req = EmergencyStop.Request()
            req.value = 1  # 1 = Trigger hardware Emergency Stop
            res = self._call(self.cli_estop, req, timeout=2.0)
            if res is not None and getattr(res, "res", 0) == 0:
                ok = True

        if self.cli_stop is not None and rclpy.ok():
            self._call(self.cli_stop, Stop.Request(), timeout=2.0)

        print(f"[{self.label}] EmergencyStop {'sent' if ok else 'FAILED to send'}")
        return ok


class Controller(Node):
    """Main Teach & Replay controller node."""

    def __init__(self):
        super().__init__("p2p_teach_repeat")
        self.bot1 = Bot(self, NS["bot1"], "Bot1")
        self.bot2 = Bot(self, NS["bot2"], "Bot2")
        self.bots = [self.bot1, self.bot2]

        self.drag_active = False
        self.recovery_engine = RecoveryEngine(self)

        BASE_DIR.mkdir(parents=True, exist_ok=True)

        self.homes = self._load_homes()
        if not self.homes:
            write_pose_csv(BASE_DIR / "h1.csv", DEFAULT_HOME_B1, DEFAULT_HOME_B2)
            self.homes = [("h1", DEFAULT_HOME_B1, DEFAULT_HOME_B2)]
            print(f"No saved homes found — created default 'h1.csv' in {BASE_DIR}")

        self.points = self._load_points()

    def parallel(self, fn):
        out = [None, None]

        def run(i, b):
            out[i] = fn(b)

        ts = [threading.Thread(target=run, args=(i, b)) for i, b in enumerate(self.bots)]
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

    def _print_bot_status(self, bot: Bot):
        m = bot.mode()
        if m not in SAFE_MODES:
            eid = bot.error_id()
            print(f"[{bot.label}] mode={m} (FAULT/STOP){' errors=' + eid if eid else ''}")
        else:
            print(f"[{bot.label}] mode={m}")

    def _watch(self, abort_flag: threading.Event, stop_event: threading.Event):
        while not stop_event.is_set() and not abort_flag.is_set():
            m1 = self.bot1.mode()
            m2 = self.bot2.mode()
            if m1 not in SAFE_MODES or m2 not in SAFE_MODES:
                eid1 = self.bot1.error_id()
                eid2 = self.bot2.error_id()
                err1 = f" (error={eid1})" if eid1 else ""
                err2 = f" (error={eid2})" if eid2 else ""
                print(f"\n*** STOP/FAULT DETECTED (Bot1 mode={m1}{err1}, Bot2 mode={m2}{err2}) — aborting both bots ***")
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

    def _independent_move(self, pt1, pt2, abort_flag):
        results = [None, None]

        def go(i, bot, pt):
            results[i] = bot.joint_movj(pt, abort_flag=abort_flag)

        ts = [
            threading.Thread(target=go, args=(0, self.bot1, pt1)),
            threading.Thread(target=go, args=(1, self.bot2, pt2)),
        ]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return results

    def _lockstep_move(self, start1, target1, start2, target2, abort_flag, prime_first: bool = True):
        """Ultra-smooth synchronized lockstep joint-space motion for coordinate ('c') points."""
        act1 = self.bot1.joints()
        act2 = self.bot2.joints()
        if act1 and act2:
            start1, start2 = act1, act2

        d1 = [target1[i] - start1[i] for i in range(6)]
        d2 = [target2[i] - start2[i] for i in range(6)]
        biggest = max(max(abs(d) for d in d1), max(abs(d) for d in d2))

        # Smooth velocity profile scaling according to MOVE_SPEED (e.g. 30%)
        target_deg_per_sec = (MOVE_SPEED / 100.0) * 35.0 + 5.0
        duration_sec = max(1.2, (biggest / target_deg_per_sec) * 1.2)
        n_steps = max(24, int(math.ceil(duration_sec / C_STEP_DT)))

        if prime_first:
            prime_ok = [None, None]

            def prime(i, bot, pt):
                prime_ok[i] = bot.servoj_blocking(pt, timeout=5.0)

            ts = [
                threading.Thread(target=prime, args=(0, self.bot1, start1)),
                threading.Thread(target=prime, args=(1, self.bot2, start2)),
            ]
            for t in ts:
                t.start()
            for t in ts:
                t.join()

            if not all(prime_ok):
                print("Lockstep priming ServoJ call failed on one bot")
                return False

        start_time = time.monotonic()
        for s in range(1, n_steps + 1):
            if abort_flag.is_set():
                return False

            target_time = start_time + (s * C_STEP_DT)
            frac = smootherstep(s / n_steps)
            pt1 = tuple(start1[i] + d1[i] * frac for i in range(6))
            pt2 = tuple(start2[i] + d2[i] * frac for i in range(6))

            self.bot1.servoj_async(pt1)
            self.bot2.servoj_async(pt2)

            now = time.monotonic()
            sleep_dur = target_time - now
            if sleep_dur > 0:
                time.sleep(sleep_dur)

        return True

    def _load_homes(self):
        homes = []
        for path in sorted(BASE_DIR.glob("h*.csv")):
            m = re.match(r"h(\d+)\.csv$", path.name)
            if not m:
                continue
            label = f"h{m.group(1)}"
            try:
                j1, j2 = read_pose_csv(path)
                homes.append((label, j1, j2))
            except Exception as e:
                print(f"Warning: Could not read {path}: {e}")
        homes.sort(key=lambda h: int(re.match(r"h(\d+)$", h[0]).group(1)))
        return homes

    def _next_home_label(self):
        existing = [int(m.group(1)) for lbl, _, _ in self.homes for m in [re.match(r"h(\d+)$", lbl)] if m]
        n = (max(existing) + 1) if existing else 1
        return f"h{n}"

    def cmd_teach_home(self):
        j1, j2 = self.bot1.joints(), self.bot2.joints()
        if not j1 or not j2:
            print("No joint data yet — wait a second and retry")
            return
        label = self._next_home_label()
        write_pose_csv(BASE_DIR / f"{label}.csv", j1, j2)
        self.homes.append((label, j1, j2))
        print(f"Saved {label} -> {BASE_DIR / (label + '.csv')} ({len(self.homes)} homes saved)")

    def cmd_list_homes(self):
        if not self.homes:
            print("No homes taught.")
            return
        for label, j1, j2 in self.homes:
            print(f"  {label}: Bot1={[round(v, 2) for v in j1]}  Bot2={[round(v, 2) for v in j2]}")

    def cmd_clear_homes(self):
        for path in BASE_DIR.glob("h*.csv"):
            path.unlink()
        write_pose_csv(BASE_DIR / "h1.csv", DEFAULT_HOME_B1, DEFAULT_HOME_B2)
        self.homes = [("h1", DEFAULT_HOME_B1, DEFAULT_HOME_B2)]
        print("All homes cleared — 'h1.csv' recreated as default home.")

    def _find_home(self, label: str):
        for lbl, j1, j2 in self.homes:
            if lbl == label:
                return j1, j2
        return None

    def cmd_goto_home(self, label: str):
        home = self._find_home(label)
        if home is None:
            print(f"No home named '{label}'. Use 'homes' to list what's taught.")
            return
        alarms = self.parallel(lambda b: b.mode() not in SAFE_MODES)
        if any(alarms):
            print("One or both bots not in a safe state — recover before moving")
            self._print_bot_status(self.bot1)
            self._print_bot_status(self.bot2)
            return
        h1, h2 = home
        self.parallel(lambda b: b.set_speed(MOVE_SPEED))
        print(f"Moving to {label}...")
        results, aborted = self._run_watched(lambda af: self._independent_move(h1, h2, af))
        if aborted:
            print("Aborted due to fault/stop.")
        else:
            print(f"At {label}." if all(results) else f"Failed to reach {label}")

    def _rewrite_order(self, pts):
        try:
            with open(ORDER_PATH, "w", newline="") as f:
                w = csv.writer(f)
                for kind, label, _, _ in pts:
                    w.writerow([kind, label])
        except Exception as e:
            print(f"Warning: Could not update {ORDER_PATH}: {e}")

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
                            print(f"Warning: {path} listed in order.csv but missing — skipping")
                            continue
                        j1, j2 = read_pose_csv(path)
                        pts.append((kind, label, j1, j2))
                        loaded_labels.add(label)
            except Exception as e:
                print(f"Warning: Failed reading {ORDER_PATH}: {e}")

        unlisted = []
        for path in BASE_DIR.glob("*.csv"):
            if path.name == "order.csv" or path.name.startswith("h"):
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
                    j1, j2 = read_pose_csv(path)
                    pts.append((kind, label, j1, j2))
                    loaded_labels.add(label)
                    newly_added = True
                except Exception as e:
                    print(f"Warning: Could not read auto-discovered {path}: {e}")

            if newly_added:
                print(f"Auto-discovered point/coord CSV files. Synced {ORDER_PATH.name}.")
                self._rewrite_order(pts)

        return pts

    def _append_order(self, kind: str, label: str):
        with open(ORDER_PATH, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([kind, label])

    def _next_label(self, kind: str) -> str:
        prefix = "p" if kind == "point" else "c"
        existing = [int(m.group(1)) for lbl in (l for k, l, _, _ in self.points if k == kind) for m in [re.match(rf"{prefix}(\d+)$", lbl)] if m]
        n = (max(existing) + 1) if existing else 1
        return f"{prefix}{n}"

    def _teach(self, kind: str):
        j1, j2 = self.bot1.joints(), self.bot2.joints()
        if not j1 or not j2:
            print("No joint data yet — wait a second and retry")
            return
        label = self._next_label(kind)
        write_pose_csv(BASE_DIR / f"{label}.csv", j1, j2)
        self.points.append((kind, label, j1, j2))
        self._append_order(kind, label)
        n_p = sum(1 for k, *_ in self.points if k == "point")
        n_c = sum(1 for k, *_ in self.points if k == "coord")
        print(f"Saved {label} -> {BASE_DIR / (label + '.csv')} ({n_p} points, {n_c} coordinates saved)")

    def cmd_teach_point(self):
        self._teach("point")

    def cmd_teach_coord(self):
        self._teach("coord")

    def cmd_edit(self, kind: str, label: str):
        """Edit and overwrite an existing point, coord, or home in place."""
        if kind == "home":
            existing_idx = next((i for i, (lbl, _, _) in enumerate(self.homes) if lbl == label), None)
            if existing_idx is None:
                print(f"No home named '{label}' to edit. Teach it first with 'h'.")
                return
        else:
            existing_idx = next((i for i, (_, lbl, _, _) in enumerate(self.points) if lbl == label), None)
            if existing_idx is None:
                tag = "point" if kind == "point" else "coordinate"
                cmd_hint = "p" if kind == "point" else "c"
                print(f"No {tag} named '{label}' to edit. Teach it first with '{cmd_hint}'.")
                return

        j1, j2 = self.bot1.joints(), self.bot2.joints()
        if not j1 or not j2:
            print("No joint data yet — wait a second and retry")
            return

        path = BASE_DIR / f"{label}.csv"
        write_pose_csv(path, j1, j2)

        if kind == "home":
            self.homes[existing_idx] = (label, j1, j2)
        else:
            orig_kind = self.points[existing_idx][0]
            self.points[existing_idx] = (orig_kind, label, j1, j2)

        print(f"Overwrote {label} -> {path}")

    def cmd_list_points(self):
        if not self.points:
            print("Nothing taught yet. Use 'd' or 's' to enter drag mode, then 'p' or 'c' to teach points.")
            return
        for kind, label, j1, j2 in self.points:
            tag = "POINT" if kind == "point" else "COORD"
            print(f"  [{tag}] {label}: Bot1={[round(v, 2) for v in j1]}  Bot2={[round(v, 2) for v in j2]}")
        n_p = sum(1 for k, *_ in self.points if k == "point")
        n_c = sum(1 for k, *_ in self.points if k == "coord")
        print(f"Total: {n_p} points, {n_c} coordinates, {len(self.points)} steps overall.")

    def cmd_clear(self):
        """Deletes all taught points/coordinates (p*.csv, c*.csv, order.csv) with automatic backup. Homes are untouched."""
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

    def _find_point(self, label: str):
        for kind, lbl, j1, j2 in self.points:
            if lbl == label:
                return j1, j2
        return None

    def cmd_goto_point(self, label: str):
        pt = self._find_point(label)
        if pt is None:
            print(f"No point/coordinate named '{label}'. Use 'points' to list what's taught.")
            return
        alarms = self.parallel(lambda b: b.mode() not in SAFE_MODES)
        if any(alarms):
            print("One or both bots not in a safe state — recover before moving")
            self._print_bot_status(self.bot1)
            self._print_bot_status(self.bot2)
            return
        pt1, pt2 = pt
        self.parallel(lambda b: b.set_speed(MOVE_SPEED))
        print(f"Moving directly to {label}...")
        results, aborted = self._run_watched(lambda af: self._independent_move(pt1, pt2, af))
        if aborted:
            print("Aborted due to fault/stop.")
        else:
            print(f"At {label}." if all(results) else f"Failed to reach {label}")

    def cmd_run(self):
        if not self.points:
            print("Nothing taught yet. Use 'd' or 's' then 'p' / 'c' first.")
            return

        alarms = self.parallel(lambda b: b.mode() not in SAFE_MODES)
        if any(alarms):
            print("One or both bots not in a safe state — recover before running")
            self._print_bot_status(self.bot1)
            self._print_bot_status(self.bot2)
            return

        self.parallel(lambda b: b.set_speed(MOVE_SPEED))

        h1, h2 = self.homes[0][1], self.homes[0][2]
        print(f"Moving to {self.homes[0][0]}...")
        results, aborted = self._run_watched(lambda af: self._independent_move(h1, h2, af))
        if aborted:
            print("Aborted due to fault/stop while moving home.")
            return
        if not all(results):
            print("Failed to reach home position")
            return

        cur1, cur2 = h1, h2
        in_lockstep_stream = False

        for kind, label, j1, j2 in self.points:
            if kind == "point":
                if in_lockstep_stream:
                    time.sleep(0.3)
                    in_lockstep_stream = False
                print(f"Moving to {label} (independent)...")
                results, aborted = self._run_watched(lambda af, j1=j1, j2=j2: self._independent_move(j1, j2, af))
                if aborted:
                    print(f"Aborted due to fault/stop at {label}.")
                    return
                if not all(results):
                    print(f"Failed to reach {label}")
                    return
            else:
                print(f"Moving to {label} (coordinate-locked / synchronized)...")
                prime_needed = not in_lockstep_stream
                ok, aborted = self._run_watched(lambda af, cur1=cur1, cur2=cur2, j1=j1, j2=j2, prime=prime_needed: self._lockstep_move(cur1, j1, cur2, j2, af, prime_first=prime))
                if aborted:
                    print(f"Aborted due to fault/stop at {label}.")
                    return
                if not ok:
                    print(f"Failed to reach {label}")
                    return
                in_lockstep_stream = True

            cur1, cur2 = j1, j2

        print("All points complete.")


COMMANDS = [
    ("d", "Toggle Drag (teach) mode ON / OFF"),
    ("s", "Enable both bots + start Drag mode"),
    ("h", "Teach next home (auto-numbered h1, h2, ...)"),
    ("p", "Teach next point (auto p1, p2, ...) — independent motion"),
    ("c", "Teach next coordinate-locked point (auto c1, c2, ...) — synchronized"),
    ("eh1, eh2..", "Re-teach / overwrite an existing home in place"),
    ("ep1, ep2..", "Re-teach / overwrite an existing point in place"),
    ("ec1, ec2..", "Re-teach / overwrite an existing coordinate in place"),
    ("goh1, goh2..", "Move both bots directly to a specific taught home"),
    ("gop1, gop2..", "Move both bots directly (MovJ, no sync) to a taught point"),
    ("goc1, goc2..", "Move both bots directly (MovJ, no sync) to a taught coordinate"),
    ("points", "List everything taught, in recorded order, with counts"),
    ("homes", "List all taught homes"),
    ("clear", "Delete all points/coordinates (homes are NOT affected)"),
    ("clearhomes", "Delete all taught homes (h1 recreated as default)"),
    ("run", "Go to h1 -> replay p's (independent) and c's (locked), in order"),
    ("r", "Run automated alarm recovery ladder on both bots"),
    ("q", "EMERGENCY STOP — halt both bots immediately"),
    ("exit", "Quit"),
]


def print_menu():
    width = max(len(f"{c:<14} {d}") for c, d in COMMANDS) + 4
    title = "Dobot Nova 5 — Point + Coordinate-Locked Teach & Repeat"
    width = max(width, len(title) + 2)
    print("+" + "-" * width + "+")
    print("| " + title.ljust(width - 1) + "|")
    print("+" + "-" * width + "+")
    for c, d in COMMANDS:
        print("| " + f"{c:<14} {d}".ljust(width - 1) + "|")
    print("+" + "-" * width + "+")
    print(f"Files are stored in: {BASE_DIR}")


GOTO_HOME_RE = re.compile(r"^goh(\d+)$")
GOTO_POINT_RE = re.compile(r"^gop(\d+)$")
GOTO_COORD_RE = re.compile(r"^goc(\d+)$")

EDIT_POINT_RE = re.compile(r"^ep(\d+)$")
EDIT_COORD_RE = re.compile(r"^ec(\d+)$")
EDIT_HOME_RE = re.compile(r"^eh(\d+)$")


def main():
    rclpy.init()
    ctrl = Controller()
    ex = MultiThreadedExecutor()
    ex.add_node(ctrl)
    threading.Thread(target=ex.spin, daemon=True).start()

    print_menu()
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

    ex.shutdown()
    ctrl.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()