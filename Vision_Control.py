# ============================================================
# Developed by: Harish Surya N S
# Internship: Rane Madras Limited
# Project: Synchronization of Two Dobot Nova 5 Collaborative Robots
# Year: 2026
# ============================================================

#!/usr/bin/env python3
"""
Vision_Control.py — Fully Autonomous Vision-Based Dual Dobot Nova 5 Pick & Place

Merged Architecture:
  1. Vision Engine: Ported wholesale from Tray_Detector_CV.py (Pure OpenCV + HSV segmentation,
     CLAHE lighting preprocessing, TrayQuadTracker throttled detection, 3D metric edge validation,
     trapezium 4-corner lerp easing, 3 anchor point sets: Anchor, PreGrasp, and Grasp).
  2. Motion Architecture: Ported from XYZ_Points_and_Coordinates.py (Camera 3D XYZ -> Robot Base XYZ transform
     via 4x4 calibration matrix, ServoJ lockstep streaming, MovJ fallback, floor safety bounds).
  3. ZERO CSV read/write: All coordinates derived live per run from RealSense stream and .npy calibration files.
  4. Dynamic Slot Insertion Axis Alignment:
     - Derives exact 2D horizontal unit vector u_axis = (u_x, u_y, 0.0) in robot base frame perpendicular
       to detected short edge (slot opening) that dynamically rotates with tray angle.
  5. Corrected Fixed Anchor Inset Offset:
     - ANCHOR_INSET_DEPTH_MM changed from 30.0mm (legacy baseline) to 10.0mm to fix persistent overshooting.
     - GRASP_INSERT_DEPTH_MM range expanded to [-30.0, 60.0] mm (allows negative pullback values if needed).
     - Reset GRASP_INSERT_DEPTH_MM back to 0.0mm clean baseline in vision_calibration.json.
  6. Interactive Calibration Loop ('cal'):
     - Adaptive binary-search-style step halving on direction reversals (fast, exact convergence).
     - Post-grasp discrepancy & recoil/collision diagnostic verification.

Scope Constraint: Only Vision_Control.py is modified.
"""

import sys
import time
import math
import json
import os
import re
import threading
from pathlib import Path
from typing import Optional, Tuple, List, Dict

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

# ══════════════════════════════════════════════════════════════════════════
# CONFIGURATION & PERSISTED TUNABLE OFFSETS
# ══════════════════════════════════════════════════════════════════════════

BASE_DIR = Path("/home/harish-surya-n-s/dobot_v4_ws/Antigravity/Point_to_Point")
CONFIG_PATH = BASE_DIR / "hsv_config.json"
CALIB_JSON_PATH = BASE_DIR / "vision_calibration.json"

CALIB_DIR = Path("/home/harish-surya-n-s/dobot_v4_ws/Antigravity/Calibration/CalibrationData/Data2")
CALIB_PATHS = {
    1: CALIB_DIR / "bot1" / "calib_bot1_eye2hand.npy",
    2: CALIB_DIR / "bot2" / "calib_bot2_eye2hand.npy",
}

TOOL_INDEX = {1: 2, 2: 2}
NS = {1: "/bot1", 2: "/bot2"}
MOVE_SPEED = 30           # % speed for individual (MovJ) stages
SAFE_MODES = {5, 6, 7, 8}
WATCH_POLL_DT = 0.25
C_STEP_DT = 0.05           # lockstep ServoJ streaming period (20Hz)

# Hardware safety boundaries (mm, robot base frame)
CAMERA_HEIGHT_MM = 665.0
Z_MIN_TABLE_FLOOR_MM = 180.0
Z_FLOOR_SAFETY_MARGIN_MM = 15.0
Z_SAFE_FLOOR_MM = Z_MIN_TABLE_FLOOR_MM + Z_FLOOR_SAFETY_MARGIN_MM  # 195.0 mm

WORKSPACE_BOUNDS = {
    'X': (-650.0, 650.0),
    'Y': (-850.0, 850.0),
    'Z': (Z_SAFE_FLOOR_MM, CAMERA_HEIGHT_MM),
}

# Tray physical geometry (mm)
BIN_HEIGHT_MM = 220
BIN_WIDTH_MM = 400     # short side (~400mm)
BIN_LENGTH_MM = 600    # long side (~600mm)

# Fixed Anchor Inset Offset (ported from Tray_Detector_CV.py vision engine)
# Reduced from legacy 30.0mm baseline -> 10.0mm to fix persistent clamp overshooting
ANCHOR_INSET_DEPTH_MM = 10.0  # mm fixed inset along inward slot axis

# Default fallback values for empirical tunables
DEFAULT_TUNABLES = {
    "pre_grasp_outward_offset_mm": 100.0,  # mm outward horizontal standoff along slot insertion axis
    "pregrasp_z_clearance_mm": 70.0,        # mm vertical Z clearance above slot level for pre-grasp hover
    "grasp_insert_depth_mm": 0.0,          # mm inward insertion depth past anchor point (0.0mm clean baseline)
}

# Safety Min/Max bounds on tunables
BOUNDS = {
    "pre_grasp_outward_offset_mm": (40.0, 200.0),
    "pregrasp_z_clearance_mm": (10.0, 120.0),
    "grasp_insert_depth_mm": (-30.0, 60.0),  # Expanded to allow negative pullback values
}

LIFT_MM = 150.0                      # relative lift height after grasp
HOLD_SEC = 1.0                       # pause duration at lift height

# Fixed PLACE pose (robot base XYZ, mm) each bot delivers the part to
PLACE_POSE = {
    1: (-250.0, 500.0, 250.0),
    2: (250.0, 500.0, 250.0),
}

# Visual overlay colors (BGR)
BOX_COLOR = (255, 0, 255)        # magenta bounding quad
FILL_COLOR = (255, 0, 255)
FILL_ALPHA = 0.35
CENTER_COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)
BOT1_COLOR = (0, 165, 255)       # orange - Bot1 (left)
BOT2_COLOR = (255, 255, 0)       # cyan - Bot2 (right)
PREGRASP_COLOR = (255, 255, 255) # white ring - pre-grasp points
GRASP_COLOR = (0, 255, 255)     # yellow ring - grasp points

DEFAULT_HSV = {
    "h_low": 95,
    "h_high": 125,
    "s_low": 85,
    "s_high": 255,
    "v_low": 40,
    "v_high": 245,
}

MIN_CONTOUR_AREA = 2500
AREA_STEP = 500
MORPH_KERNEL_SIZE = 5
ERODE_BACK = 3

STREAM_CANDIDATES = [
    (1280, 720, 30),
    (1280, 720, 15),
    (848, 480, 30),
    (640, 480, 30),
]


def load_hsv() -> dict:
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r") as f:
                data = json.load(f)
            print(f"[INFO] Loaded HSV config from {CONFIG_PATH}")
            return data
        except Exception as e:
            print(f"[WARN] Could not load {CONFIG_PATH}: {e} -> using defaults")
    save_hsv(DEFAULT_HSV)
    return dict(DEFAULT_HSV)


def save_hsv(hsv: dict):
    with open(CONFIG_PATH, "w") as f:
        json.dump(hsv, f, indent=2)
    print(f"[INFO] Saved HSV config to {CONFIG_PATH}")


def load_calibration_tunables() -> dict:
    if CALIB_JSON_PATH.exists():
        try:
            with open(CALIB_JSON_PATH, "r") as f:
                data = json.load(f)
            print(f"[CONFIG] Loaded vision calibration tunables from {CALIB_JSON_PATH}")
            return {
                "pre_grasp_outward_offset_mm": float(data.get("pre_grasp_outward_offset_mm", 100.0)),
                "pregrasp_z_clearance_mm": float(data.get("pregrasp_z_clearance_mm", 70.0)),
                "grasp_insert_depth_mm": float(data.get("grasp_insert_depth_mm", 0.0)),
            }
        except Exception as e:
            print(f"[WARN] Could not load {CALIB_JSON_PATH}: {e} -> using defaults")
    return dict(DEFAULT_TUNABLES)


def save_calibration_tunables(cfg: dict):
    with open(CALIB_JSON_PATH, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"[CONFIG] Persisted updated vision calibration tunables to {CALIB_JSON_PATH}")


def check_floor_safety(z_target: float) -> Tuple[bool, str]:
    if z_target < Z_SAFE_FLOOR_MM:
        return False, f"Target Z ({z_target:.1f}mm) is below table floor safety threshold ({Z_SAFE_FLOOR_MM:.1f}mm)"
    return True, "OK"


def clamp_and_check_workspace(x: float, y: float, z: float) -> Tuple[bool, str]:
    x_min, x_max = WORKSPACE_BOUNDS['X']
    y_min, y_max = WORKSPACE_BOUNDS['Y']
    z_min, z_max = WORKSPACE_BOUNDS['Z']

    reasons = []
    if not (x_min <= x <= x_max):
        reasons.append(f"X ({x:.1f}mm) out of range [{x_min}, {x_max}]")
    if not (y_min <= y <= y_max):
        reasons.append(f"Y ({y:.1f}mm) out of range [{y_min}, {y_max}]")
    if z < z_min:
        reasons.append(f"Z ({z:.1f}mm) below safe table floor limit ({z_min:.1f}mm)")
    if z > z_max:
        reasons.append(f"Z ({z:.1f}mm) exceeds ceiling height limit ({z_max:.1f}mm)")

    valid = len(reasons) == 0
    msg = "; ".join(reasons) if not valid else "OK"
    return valid, msg


def validate_config():
    """Validates configuration constants against WORKSPACE_BOUNDS at startup."""
    for bot_id, pose in PLACE_POSE.items():
        valid, msg = clamp_and_check_workspace(*pose)
        if not valid:
            raise ValueError(f"[STARTUP CONFIG ERROR] PLACE_POSE for Bot {bot_id} {pose} violates WORKSPACE_BOUNDS: {msg}")
    print("[CONFIG] Startup validation: PLACE_POSE targets verified within WORKSPACE_BOUNDS.")


# ══════════════════════════════════════════════════════════════════════════
# OPENCV VISION ENGINE (Ported Wholesale from Tray_Detector_CV.py)
# ══════════════════════════════════════════════════════════════════════════

class TrayQuadTracker:
    """
    Decouples high-frequency camera rendering (~30fps) from low-frequency detection (~0.5s / 2Hz).
    Applies 3D metric edge validation, outlier rejection, detection throttling, and per-frame
    independent 4-corner lerp easing. Preserves genuine TRAPEZIUM geometry at all times.
    """
    def __init__(self, throttle_sec=0.5, ease_alpha=0.15, max_jump_px=150.0, max_area_change=0.40):
        self.throttle_sec = throttle_sec
        self.ease_alpha = ease_alpha
        self.max_jump_px = max_jump_px
        self.max_area_change = max_area_change

        self.last_detection_time = 0.0
        self.target_quad = None
        self.display_quad = None
        self.missing_count = 0

    def update(self, raw_quad, depth_frame=None, depth_intrin=None, current_time=None):
        if current_time is None:
            current_time = time.time()

        if raw_quad is not None:
            raw_q = raw_quad.astype(np.float32)
            self.missing_count = 0

            # Real-world 3D Metric Edge Length Check
            is_valid_3d, _ = validate_3d_quad_edges(raw_q, depth_frame, depth_intrin)
            if not is_valid_3d:
                raw_quad = None

        if raw_quad is not None:
            raw_q = raw_quad.astype(np.float32)

            if self.target_quad is None:
                self.target_quad = raw_q.copy()
                self.last_detection_time = current_time
            else:
                if (current_time - self.last_detection_time) >= self.throttle_sec:
                    c_target = self.target_quad.mean(axis=0)
                    c_raw = raw_q.mean(axis=0)
                    jump_dist = np.linalg.norm(c_raw - c_target)

                    area_target = cv2.contourArea(self.target_quad)
                    area_raw = cv2.contourArea(raw_q)
                    area_ratio = area_raw / max(1.0, area_target)

                    is_valid_jump = jump_dist <= self.max_jump_px
                    is_valid_area = (1.0 - self.max_area_change) <= area_ratio <= (1.0 + self.max_area_change)

                    if is_valid_jump and is_valid_area:
                        self.target_quad = raw_q.copy()
                        self.last_detection_time = current_time
        else:
            self.missing_count += 1
            if self.missing_count > 30:
                self.target_quad = None
                self.display_quad = None
                return None

        if self.target_quad is not None:
            if self.display_quad is None:
                self.display_quad = self.target_quad.copy()
            else:
                self.display_quad = self.display_quad + self.ease_alpha * (self.target_quad - self.display_quad)

        return self.display_quad


def validate_3d_quad_edges(quad_2d, depth_frame, depth_intrin):
    """Validate candidate quad corners correspond to physical bin dimensions (400mm x 600mm) via 3D depth deprojection."""
    if quad_2d is None or depth_frame is None or depth_intrin is None:
        return True, {}

    centroid = quad_2d.mean(axis=0)
    pts_3d = []

    for i in range(4):
        p = quad_2d[i]
        p_inward = p + 0.05 * (centroid - p)
        pt_3d = get_robust_depth_at(depth_frame, p_inward[0], p_inward[1], depth_intrin)
        if pt_3d is None:
            pt_3d = get_robust_depth_at(depth_frame, p[0], p[1], depth_intrin)
        pts_3d.append(pt_3d)

    if any(pt is None for pt in pts_3d):
        return True, {}

    p0, p1, p2, p3 = [np.array(pt) for pt in pts_3d]

    len_top = np.linalg.norm(p1 - p0) * 1000.0
    len_right = np.linalg.norm(p2 - p1) * 1000.0
    len_bottom = np.linalg.norm(p3 - p2) * 1000.0
    len_left = np.linalg.norm(p0 - p3) * 1000.0

    avg_tb = (len_top + len_bottom) / 2.0
    avg_lr = (len_left + len_right) / 2.0

    if avg_tb >= avg_lr:
        long_lens = (len_top, len_bottom)
        short_lens = (len_left, len_right)
    else:
        long_lens = (len_left, len_right)
        short_lens = (len_top, len_bottom)

    valid_long = all(450.0 <= l <= 750.0 for l in long_lens)
    valid_short = all(300.0 <= s <= 500.0 for s in short_lens)

    return (valid_long and valid_short), {
        "long_edges_mm": [round(l, 1) for l in long_lens],
        "short_edges_mm": [round(s, 1) for s in short_lens],
    }


def preprocess_for_lighting(color_img):
    """CLAHE on the L channel (Lab space) to even out lighting."""
    lab = cv2.cvtColor(color_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def make_mask(hsv_img, hsv):
    lower = np.array([hsv.get("h_low", 95), hsv.get("s_low", 85), hsv.get("v_low", 40)], dtype=np.uint8)
    upper = np.array([hsv.get("h_high", 125), hsv.get("s_high", 255), hsv.get("v_high", 245)], dtype=np.uint8)
    mask = cv2.inRange(hsv_img, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    if ERODE_BACK > 0:
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ERODE_BACK + 1, ERODE_BACK + 1))
        mask = cv2.erode(mask, erode_kernel, iterations=1)
    return mask


def find_tray_quad(mask, min_area):
    """Return (quad_points[4x2], contour) for the largest valid blue blob, or (None, None)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    h, w = mask.shape[:2]
    max_w, max_h = 0.90 * w, 0.90 * h

    valid_contours = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x_c, y_c, cw, ch = cv2.boundingRect(c)
        if cw >= max_w and ch >= max_h:
            continue
        valid_contours.append((area, c))

    if not valid_contours:
        return None, None

    valid_contours.sort(key=lambda item: item[0], reverse=True)
    largest = valid_contours[0][1]

    hull_cnt = cv2.convexHull(largest)
    quad_hull = find_best_quad_corners(hull_cnt)

    def is_degenerate(q, min_side_px=15):
        for i in range(4):
            if np.linalg.norm(q[i] - q[(i + 1) % 4]) < min_side_px:
                return True
        return False

    if quad_hull is not None:
        quad_ordered = order_corners_robust(quad_hull)
        if not is_degenerate(quad_ordered):
            return quad_ordered, largest

    rect = cv2.minAreaRect(largest)
    quad_rect = order_corners_robust(cv2.boxPoints(rect))
    if not is_degenerate(quad_rect):
        return quad_rect, largest

    return None, None


def find_best_quad_corners(hull_cnt):
    """Find the 4 vertices of the convex hull that maximize quadrilateral area."""
    peri = cv2.arcLength(hull_cnt, True)
    simplified = None
    for eps_factor in np.linspace(0.05, 0.005, 10):
        approx = cv2.approxPolyDP(hull_cnt, eps_factor * peri, True)
        if len(approx) >= 4:
            simplified = approx.reshape(-1, 2)
            break
    if simplified is None or len(simplified) < 4:
        simplified = hull_cnt.reshape(-1, 2)

    n = len(simplified)
    if n == 4:
        return simplified.astype(np.float32)

    best_area = -1.0
    best_quad = None
    for i in range(n - 3):
        for j in range(i + 1, n - 2):
            for k in range(j + 1, n - 1):
                for l in range(k + 1, n):
                    q = simplified[[i, j, k, l]]
                    area = cv2.contourArea(q)
                    if area > best_area:
                        best_area = area
                        best_quad = q

    return best_quad.astype(np.float32) if best_quad is not None else None


def order_corners_robust(pts):
    """Order 4 quad points using centroid angular sorting to prevent corner duplicate degeneration."""
    pts = np.array(pts, dtype=np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    sort_idx = np.argsort(angles)
    pts_sorted = pts[sort_idx]

    s = pts_sorted.sum(axis=1)
    tl_idx = np.argmin(s)
    ordered = np.roll(pts_sorted, -tl_idx, axis=0)

    v01 = ordered[1] - ordered[0]
    v12 = ordered[2] - ordered[1]
    if (v01[0] * v12[1] - v01[1] * v12[0]) < 0:
        ordered = np.array([ordered[0], ordered[3], ordered[2], ordered[1]])
    return ordered


def _edge_lengths(quad):
    tl, tr, br, bl = quad
    return {
        "top": (tl, tr, np.linalg.norm(tr - tl)),
        "right": (tr, br, np.linalg.norm(br - tr)),
        "bottom": (br, bl, np.linalg.norm(bl - br)),
        "left": (bl, tl, np.linalg.norm(tl - bl)),
    }


def quad_long_edge_info(quad):
    """Determine which opposite-edge pair is the LONG (600mm) side of the tray."""
    edges = _edge_lengths(quad)
    avg_top_bottom = (edges["top"][2] + edges["bottom"][2]) / 2.0
    avg_left_right = (edges["left"][2] + edges["right"][2]) / 2.0

    long_pair_is_top_bottom = avg_top_bottom >= avg_left_right
    if long_pair_is_top_bottom:
        p1, p2, length = edges["top"]
        long_edge_px = avg_top_bottom
    else:
        p1, p2, length = edges["left"]
        long_edge_px = avg_left_right

    if p1[0] > p2[0]:
        p1, p2 = p2, p1

    dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
    raw = np.degrees(np.arctan2(dy, dx))
    ang = raw % 180.0
    if ang > 90.0:
        ang -= 180.0

    cx, cy = quad.mean(axis=0)
    return ang, long_edge_px, (cx, cy), long_pair_is_top_bottom


def quad_short_edges(quad, long_pair_is_top_bottom):
    """Return the two SHORT (400mm) edges as (p1, p2) pairs, left edge first, right edge second."""
    edges = _edge_lengths(quad)
    if long_pair_is_top_bottom:
        edge_a = (edges["left"][0], edges["left"][1])
        edge_b = (edges["right"][0], edges["right"][1])
    else:
        edge_a = (edges["top"][0], edges["top"][1])
        edge_b = (edges["bottom"][0], edges["bottom"][1])

    mid_a = (edge_a[0] + edge_a[1]) / 2.0
    mid_b = (edge_b[0] + edge_b[1]) / 2.0

    if mid_a[0] <= mid_b[0]:
        return edge_a, edge_b
    return edge_b, edge_a


def edge_midpoint(edge):
    p1, p2 = edge
    return (p1 + p2) / 2.0


def perpendicular_outward_point(edge, quad_center, offset_px):
    """Point offset offset_px from edge's midpoint along the perpendicular normal pointing outward."""
    p1, p2 = edge
    mid = (p1 + p2) / 2.0
    d = p2 - p1
    d_norm = np.linalg.norm(d)
    if d_norm < 1e-6:
        return mid.copy()
    d = d / d_norm
    normal = np.array([-d[1], d[0]], dtype=np.float32)

    vec_out = mid - np.array(quad_center, dtype=np.float32)
    if np.dot(normal, vec_out) < 0:
        normal = -normal

    return mid + normal * offset_px


def get_robust_depth_at(depth_frame, x, y, depth_intrin, radius=4):
    """Return (X, Y, Z) in meters in camera frame at pixel (x, y) using median filtering."""
    if depth_frame is None or depth_intrin is None:
        return None

    try:
        depth_img = np.asanyarray(depth_frame.get_data())
        h, w = depth_img.shape
        xi, yi = int(round(x)), int(round(y))

        x1, x2 = max(0, xi - radius), min(w, xi + radius + 1)
        y1, y2 = max(0, yi - radius), min(h, yi + radius + 1)

        if x1 >= x2 or y1 >= y2:
            return None

        patch = depth_img[y1:y2, x1:x2]
        units = getattr(depth_frame, 'get_units', lambda: 0.001)()
        if callable(units):
            units = units()

        valid_depths = patch[patch > 0] * units
        valid_depths = valid_depths[(valid_depths >= 0.15) & (valid_depths <= 5.0)]

        if len(valid_depths) > 0:
            med_depth = float(np.median(valid_depths))
            pt = rs.rs2_deproject_pixel_to_point(depth_intrin, [float(x), float(y)], med_depth)
            return pt
    except Exception:
        pass

    return None


def compute_base_slot_insertion_axis(edge, quad_center, depth_frame, depth_intrin, H_cam2base) -> np.ndarray:
    """
    Computes the 2D horizontal unit vector in robot base frame (X, Y) pointing OUTWARD along the clamp-slot insertion axis.
    1. Finds 2D perpendicular normal pointing outward from edge midpoint away from quad center in camera space.
    2. Deprojects anchor midpoint and an outward point along normal into 3D camera space.
    3. Transforms both 3D points to robot base frame via H_cam2base calibration matrix.
    4. Extracts horizontal (X, Y) delta in base frame and normalizes it to a 2D unit vector (u_x, u_y, 0.0).
    Automatically rotates with detected tray angle.
    """
    p1, p2 = edge
    mid_2d = (p1 + p2) / 2.0
    d = p2 - p1
    d_norm = np.linalg.norm(d)
    if d_norm < 1e-6:
        return np.array([0.0, -1.0, 0.0], dtype=np.float64)

    d = d / d_norm
    normal_2d = np.array([-d[1], d[0]], dtype=np.float32)
    vec_out = mid_2d - np.array(quad_center, dtype=np.float32)
    if np.dot(normal_2d, vec_out) < 0:
        normal_2d = -normal_2d

    anc_3d = get_robust_depth_at(depth_frame, mid_2d[0], mid_2d[1], depth_intrin)
    if anc_3d is None:
        return np.array([0.0, -1.0, 0.0], dtype=np.float64)

    gz = anc_3d[2]
    out_2d = mid_2d + normal_2d * 50.0  # 50px outward point
    out_3d = rs.rs2_deproject_pixel_to_point(depth_intrin, [float(out_2d[0]), float(out_2d[1])], gz)

    anc_base = camera_to_robot_base(anc_3d[0] * 1000.0, anc_3d[1] * 1000.0, anc_3d[2] * 1000.0, H_cam2base)
    out_base = camera_to_robot_base(out_3d[0] * 1000.0, out_3d[1] * 1000.0, out_3d[2] * 1000.0, H_cam2base)

    v_xy = np.array([out_base[0] - anc_base[0], out_base[1] - anc_base[1]], dtype=np.float64)
    v_norm = np.linalg.norm(v_xy)
    if v_norm < 1e-6:
        return np.array([0.0, -1.0, 0.0], dtype=np.float64)

    unit_xy = v_xy / v_norm
    return np.array([float(unit_xy[0]), float(unit_xy[1]), 0.0], dtype=np.float64)


# ══════════════════════════════════════════════════════════════════════════
# COLLISION-RESOLVED LABEL PILL BOX RENDERING (Ported from Tray_Detector_CV.py)
# ══════════════════════════════════════════════════════════════════════════

def _get_pill_box(text, center_pos, font=cv2.FONT_HERSHEY_SIMPLEX, scale=0.45, pad=4):
    (w, h), baseline = cv2.getTextSize(text, font, scale, 1)
    x = int(center_pos[0] - w / 2.0)
    y = int(center_pos[1] + h / 2.0)
    return (x - pad, y - h - pad, x + w + pad, y + baseline + pad)


def _boxes_intersect(b1, b2):
    return not (b1[2] <= b2[0] or b1[0] >= b2[2] or b1[3] <= b2[1] or b1[1] >= b2[3])


def resolve_label_positions(pos_dict, label_names):
    """Iteratively push label positions apart if their bounding pill boxes intersect."""
    pos_map = {k: np.array(v, dtype=np.float32) for k, v in pos_dict.items()}
    for _ in range(8):
        boxes = {k: _get_pill_box(k, pos_map[k]) for k in label_names}
        has_collision = False
        for i in range(len(label_names)):
            for j in range(i + 1, len(label_names)):
                k1, k2 = label_names[i], label_names[j]
                if _boxes_intersect(boxes[k1], boxes[k2]):
                    has_collision = True
                    dir_vec = pos_map[k2] - pos_map[k1]
                    dist = np.linalg.norm(dir_vec)
                    if dist < 1e-3:
                        dir_vec = np.array([0.0, 15.0], dtype=np.float32)
                        dist = 15.0
                    unit_dir = dir_vec / dist
                    pos_map[k1] -= unit_dir * 8.0
                    pos_map[k2] += unit_dir * 8.0
        if not has_collision:
            break
    return {k: pos_map[k] for k in label_names}


def draw_label_pill(img, text, center_pos, text_color, bg_color=(20, 20, 20), alpha=0.75, font=cv2.FONT_HERSHEY_SIMPLEX, scale=0.45):
    """Draw text inside a dark semi-transparent pill box with border outline."""
    (w, h), baseline = cv2.getTextSize(text, font, scale, 1)
    cx, cy = int(center_pos[0]), int(center_pos[1])
    x = int(cx - w / 2.0)
    y = int(cy + h / 2.0)
    pad = 4

    rect_tl = (x - pad, y - h - pad)
    rect_br = (x + w + pad, y + baseline + pad)

    overlay = img.copy()
    cv2.rectangle(overlay, rect_tl, rect_br, bg_color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, rect_tl, rect_br, text_color, 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, text_color, 1, cv2.LINE_AA)


def render_debug_overlay(color_img: np.ndarray, depth_frame, intrinsics, stage_text: str = "LIVE VISION - IDLE",
                         tracker: Optional[TrayQuadTracker] = None, hsv_cfg: dict = None, min_area: int = MIN_CONTOUR_AREA,
                         b1_tcp_pixel=None, b2_tcp_pixel=None, locked_data: Optional[dict] = None,
                         tunables: Optional[dict] = None) -> np.ndarray:
    """
    Renders real-time visual debug overlays matching Tray_Detector_CV.py:
      - Raw RealSense color camera feed is ALWAYS live (updating at 30 FPS).
      - Before lock-in: vision engine runs live detection & quad tracking.
      - After lock-in ([Enter]): vision calculation loop stops; overlay renders frozen locked-in tray quad & 3 anchor point sets.
      - Live tool-clamp position markers (Bot1 CLAMP, Bot2 CLAMP) update continuously in real time.
    """
    display = color_img.copy()
    h, w = display.shape[:2]

    outward_offset = tunables.get("pre_grasp_outward_offset_mm", 100.0) if tunables else 100.0
    insert_depth = tunables.get("grasp_insert_depth_mm", 0.0) if tunables else 0.0

    # 1. Render calibration-projected live tool-clamp position markers (Bot1 = Green, Bot2 = Magenta)
    if b1_tcp_pixel and b1_tcp_pixel[0] is not None and b1_tcp_pixel[1] is not None:
        px1, py1 = b1_tcp_pixel
        if 0 <= px1 < w and 0 <= py1 < h:
            cv2.circle(display, (px1, py1), 9, (0, 255, 0), 2)
            cv2.drawMarker(display, (px1, py1), (0, 255, 0), cv2.MARKER_TRIANGLE_DOWN, 15, 2)
            cv2.putText(display, f"Bot1 CLAMP ({px1},{py1})", (max(10, px1 - 40), max(25, py1 - 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2, cv2.LINE_AA)

    if b2_tcp_pixel and b2_tcp_pixel[0] is not None and b2_tcp_pixel[1] is not None:
        px2, py2 = b2_tcp_pixel
        if 0 <= px2 < w and 0 <= py2 < h:
            cv2.circle(display, (px2, py2), 9, (255, 0, 255), 2)
            cv2.drawMarker(display, (px2, py2), (255, 0, 255), cv2.MARKER_TRIANGLE_DOWN, 15, 2)
            cv2.putText(display, f"Bot2 CLAMP ({px2},{py2})", (max(10, px2 - 40), max(25, py2 - 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 2, cv2.LINE_AA)

    # 2. Tray contour detection & tracking (or use frozen locked_data if vision calculation is locked)
    if locked_data is not None:
        quad = locked_data.get("quad")
        angle = locked_data.get("angle", 0.0)
        bot1_anchor_2d = locked_data.get("bot1_anchor_2d")
        bot2_anchor_2d = locked_data.get("bot2_anchor_2d")
        bot1_pre_2d = locked_data.get("bot1_pre_2d")
        bot2_pre_2d = locked_data.get("bot2_pre_2d")
        bot1_grasp_2d = locked_data.get("bot1_grasp_2d")
        bot2_grasp_2d = locked_data.get("bot2_grasp_2d")
        status_msg = "LOCKED IN (Vision Calc Stopped)"
    else:
        if hsv_cfg is None:
            hsv_cfg = DEFAULT_HSV

        lit_img = preprocess_for_lighting(color_img)
        hsv_img = cv2.cvtColor(lit_img, cv2.COLOR_BGR2HSV)
        mask = make_mask(hsv_img, hsv_cfg)
        raw_quad, _ = find_tray_quad(mask, min_area)

        quad = tracker.update(raw_quad, depth_frame, intrinsics) if tracker else raw_quad
        status_msg = "Press [Enter] to lock in detection"

        if quad is not None:
            angle, long_edge_px, center, long_pair_is_top_bottom = quad_long_edge_info(quad)
            left_edge, right_edge = quad_short_edges(quad, long_pair_is_top_bottom)
            px_per_mm = long_edge_px / BIN_LENGTH_MM
            offset_out_px = outward_offset * px_per_mm
            offset_grp_px = insert_depth * px_per_mm
            offset_anc_px = ANCHOR_INSET_DEPTH_MM * px_per_mm

            edge_m1 = edge_midpoint(left_edge)
            edge_m2 = edge_midpoint(right_edge)

            bot1_anchor_2d = perpendicular_outward_point(left_edge, center, -offset_anc_px)
            bot2_anchor_2d = perpendicular_outward_point(right_edge, center, -offset_anc_px)
            bot1_pre_2d = perpendicular_outward_point(left_edge, center, offset_out_px)
            bot2_pre_2d = perpendicular_outward_point(right_edge, center, offset_out_px)
            bot1_grasp_2d = perpendicular_outward_point(left_edge, center, -(offset_anc_px + offset_grp_px))
            bot2_grasp_2d = perpendicular_outward_point(right_edge, center, -(offset_anc_px + offset_grp_px))

    if quad is None:
        cv2.rectangle(display, (0, 0), (w, 55), (0, 0, 180), -1)
        cv2.putText(display, "NO VALID TRAY DETECTED — REJECTED", (15, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(display, f"[{stage_text}]", (380, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 255), 1, cv2.LINE_AA)
        draw_label_pill(display, f"Vision_Control active | {status_msg}", (200, h - 15), (220, 220, 220))
        return display

    quad_int = np.intp(quad)
    cx, cy = quad.mean(axis=0)
    top_y = int(quad[:, 1].min())

    overlay = display.copy()
    cv2.drawContours(overlay, [quad_int], 0, FILL_COLOR, -1)
    display = cv2.addWeighted(overlay, FILL_ALPHA, display, 1 - FILL_ALPHA, 0)
    cv2.drawContours(display, [quad_int], 0, BOX_COLOR, 3)
    cv2.circle(display, (int(cx), int(cy)), 6, CENTER_COLOR, -1)
    for pt in quad_int:
        cv2.circle(display, tuple(pt), 6, (0, 255, 255), -1)

    sign_txt = "CW" if angle > 0 else ("CCW" if angle < 0 else "straight")
    label = f"Tray angle={angle:+.2f}deg ({sign_txt}) [{stage_text}]"
    draw_label_pill(display, label, (int(cx), max(25, top_y - 15)), TEXT_COLOR, bg_color=(0, 0, 0), alpha=0.8)

    # --- Bot1 overlay rendering with collision resolution ---
    a1 = (int(bot1_anchor_2d[0]), int(bot1_anchor_2d[1]))
    p1 = (int(bot1_pre_2d[0]), int(bot1_pre_2d[1]))
    g1 = (int(bot1_grasp_2d[0]), int(bot1_grasp_2d[1]))

    n1_2d = (bot1_pre_2d - bot1_anchor_2d)
    n1_2d_norm = np.linalg.norm(n1_2d)
    n1_unit = n1_2d / n1_2d_norm if n1_2d_norm > 1e-6 else np.array([-1.0, 0.0])

    cv2.line(display, a1, p1, PREGRASP_COLOR, 2, cv2.LINE_AA)
    cv2.line(display, a1, g1, GRASP_COLOR, 2, cv2.LINE_AA)
    cv2.circle(display, a1, 9, BOT1_COLOR, -1)
    cv2.circle(display, a1, 12, (255, 255, 255), 2)
    cv2.circle(display, p1, 7, PREGRASP_COLOR, 2)
    cv2.circle(display, g1, 7, GRASP_COLOR, 2)

    b1_raw_positions = {
        "Bot1 Anchor": np.array(a1, dtype=np.float32) + np.array([0.0, -24.0]),
        "Bot1 PreGrasp": np.array(p1, dtype=np.float32) + n1_unit * 45.0,
        "Bot1 Grasp": np.array(g1, dtype=np.float32) - n1_unit * 45.0,
    }
    b1_resolved = resolve_label_positions(b1_raw_positions, ["Bot1 Anchor", "Bot1 PreGrasp", "Bot1 Grasp"])
    draw_label_pill(display, "Bot1 Anchor", b1_resolved["Bot1 Anchor"], BOT1_COLOR)
    draw_label_pill(display, "Bot1 PreGrasp", b1_resolved["Bot1 PreGrasp"], PREGRASP_COLOR)
    draw_label_pill(display, "Bot1 Grasp", b1_resolved["Bot1 Grasp"], GRASP_COLOR)

    # --- Bot2 overlay rendering with collision resolution ---
    a2 = (int(bot2_anchor_2d[0]), int(bot2_anchor_2d[1]))
    p2 = (int(bot2_pre_2d[0]), int(bot2_pre_2d[1]))
    g2 = (int(bot2_grasp_2d[0]), int(bot2_grasp_2d[1]))

    n2_2d = (bot2_pre_2d - bot2_anchor_2d)
    n2_2d_norm = np.linalg.norm(n2_2d)
    n2_unit = n2_2d / n2_2d_norm if n2_2d_norm > 1e-6 else np.array([1.0, 0.0])

    cv2.line(display, a2, p2, PREGRASP_COLOR, 2, cv2.LINE_AA)
    cv2.line(display, a2, g2, GRASP_COLOR, 2, cv2.LINE_AA)
    cv2.circle(display, a2, 9, BOT2_COLOR, -1)
    cv2.circle(display, a2, 12, (255, 255, 255), 2)
    cv2.circle(display, p2, 7, PREGRASP_COLOR, 2)
    cv2.circle(display, g2, 7, GRASP_COLOR, 2)

    b2_raw_positions = {
        "Bot2 Anchor": np.array(a2, dtype=np.float32) + np.array([0.0, -24.0]),
        "Bot2 PreGrasp": np.array(p2, dtype=np.float32) + n2_unit * 45.0,
        "Bot2 Grasp": np.array(g2, dtype=np.float32) - n2_unit * 45.0,
    }
    b2_resolved = resolve_label_positions(b2_raw_positions, ["Bot2 Anchor", "Bot2 PreGrasp", "Bot2 Grasp"])
    draw_label_pill(display, "Bot2 Anchor", b2_resolved["Bot2 Anchor"], BOT2_COLOR)
    draw_label_pill(display, "Bot2 PreGrasp", b2_resolved["Bot2 PreGrasp"], PREGRASP_COLOR)
    draw_label_pill(display, "Bot2 Grasp", b2_resolved["Bot2 Grasp"], GRASP_COLOR)

    draw_label_pill(display, f"Vision_Control active | {status_msg}", (200, h - 15), (220, 220, 220))

    return display


# ══════════════════════════════════════════════════════════════════════════
# REALSENSE CAMERA THREAD
# ══════════════════════════════════════════════════════════════════════════

def start_realsense_pipeline():
    pipeline = rs.pipeline()
    config = rs.config()
    profile = None
    for w, h, fps in STREAM_CANDIDATES:
        try:
            config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
            config.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
            profile = pipeline.start(config)
            print(f"[REALSENSE] Started Color & Depth stream at {w}x{h} ({fps} FPS)")
            break
        except Exception:
            config = rs.config()

    if profile is None:
        config = rs.config()
        config.enable_stream(rs.stream.color)
        config.enable_stream(rs.stream.depth)
        profile = pipeline.start(config)
        print("[REALSENSE] Started auto-negotiated fallback stream")

    align = rs.align(rs.stream.color)
    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intrinsics = color_stream.get_intrinsics()
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()

    return pipeline, align, intrinsics, depth_scale


class CameraViewerThread(threading.Thread):
    """Dedicated background thread for non-blocking RealSense camera stream acquisition & live debug overlay rendering."""

    def __init__(self, pipeline, align, ctrl):
        super().__init__(daemon=True)
        self.pipeline = pipeline
        self.align = align
        self.ctrl = ctrl
        self.running = True

    def run(self):
        win_name = "Vision_Control — Live RealSense Stream & Debug Overlay"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1280, 720)
        try:
            cv2.startWindowThread()
        except Exception:
            pass

        print(f"[REALSENSE VIEWER] Live camera window '{win_name}' initialized.")

        while self.running:
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=500)
                frames = self.align.process(frames)
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue

                color_img = np.asanyarray(color_frame.get_data())

                with self.ctrl._latest_frames_lock:
                    self.ctrl._latest_color = color_img.copy()
                    self.ctrl._latest_depth_frame = depth_frame
                    self.ctrl._latest_frame_time = time.monotonic()

                b1_tcp = self.ctrl.get_projected_tcp_pixel(1)
                b2_tcp = self.ctrl.get_projected_tcp_pixel(2)
                locked_d = getattr(self.ctrl, 'locked_overlay_data', None) if getattr(self.ctrl, 'is_locked', False) else None

                display_img = render_debug_overlay(color_img, depth_frame, self.ctrl.intrinsics,
                                                   getattr(self.ctrl, 'current_stage_text', 'LIVE VISION - READY'),
                                                   self.ctrl.tracker, self.ctrl.hsv_cfg, self.ctrl.min_area,
                                                   b1_tcp, b2_tcp, locked_data=locked_d, tunables=self.ctrl.tunables)
                cv2.imshow(win_name, display_img)
                cv2.waitKey(1)

            except Exception as e:
                time.sleep(0.01)

        cv2.destroyAllWindows()

    def stop(self):
        self.running = False


# ══════════════════════════════════════════════════════════════════════════
# COORDINATE TRANSFORMS & WORKSPACE SAFETY (Ported from XYZ_Points_and_Coordinates.py)
# ══════════════════════════════════════════════════════════════════════════

def load_calibration_matrix(bot_id: int) -> np.ndarray:
    matrix_path = CALIB_PATHS[bot_id]
    if not matrix_path.exists():
        raise FileNotFoundError(f"Calibration matrix for Bot {bot_id} not found at: {matrix_path}")
    H = np.load(matrix_path)
    if H.shape != (4, 4):
        raise ValueError(f"Matrix at {matrix_path} has shape {H.shape}, expected (4, 4)")
    return H


def camera_to_robot_base(x_cam, y_cam, z_cam, H_cam2base: np.ndarray) -> Tuple[float, float, float]:
    p = H_cam2base @ np.array([x_cam, y_cam, z_cam, 1.0], dtype=np.float64)
    return float(p[0]), float(p[1]), float(p[2])


def robot_base_to_camera(x_bot: float, y_bot: float, z_bot: float, H_cam2base: np.ndarray) -> Tuple[float, float, float]:
    H_inv = np.linalg.inv(H_cam2base)
    p_bot_hom = np.array([x_bot, y_bot, z_bot, 1.0], dtype=np.float64)
    p_cam_hom = H_inv @ p_bot_hom
    return float(p_cam_hom[0]), float(p_cam_hom[1]), float(p_cam_hom[2])


def smootherstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


# ══════════════════════════════════════════════════════════════════════════
# DOBOT ROS2 DRIVER INTERFACE (Matching XYZ_Points_and_Coordinates.py)
# ══════════════════════════════════════════════════════════════════════════

class Bot:
    """ROS2 Service wrapper for a single Dobot Nova 5 arm."""
    def __init__(self, node: Node, bot_id: int):
        self.node = node
        self.bot_id = bot_id
        self.ns = NS[bot_id]
        self.label = f"Bot{bot_id}"
        self.tool_idx = TOOL_INDEX.get(bot_id, 2)
        self._last_warn_time = {}

        def create_cli(srv_type, srv_name: str):
            # Matches XYZ_Points_and_Coordinates.py's proven service path: /bot{N}/srv/{ServiceName}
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

    def _call(self, cli, req, timeout: float = 3.0):
        if cli is None:
            return None
        if not cli.wait_for_service(timeout_sec=timeout):
            now = time.monotonic()
            last = self._last_warn_time.get(cli.srv_name, 0.0)
            if now - last > 5.0:
                print(f"[{self.label} WARN] Service {cli.srv_name} not available (suppressing repeat logs for 5s)")
                self._last_warn_time[cli.srv_name] = now
            return None
        fut = cli.call_async(req)
        deadline = time.monotonic() + timeout
        while not fut.done():
            if time.monotonic() > deadline:
                print(f"[{self.label} WARN] Service call timed out: {cli.srv_name}")
                return None
            time.sleep(0.005)
        return fut.result()

    def enable(self) -> bool:
        self.clear_error()
        res_req = self._call(self.cli_request, RequestControl.Request())
        print(f"[{self.label}] RequestControl response: {res_req}")
        if res_req is None or getattr(res_req, 'res', -1) != 0:
            print(f"[{self.label} ERROR] RequestControl failed (res={getattr(res_req, 'res', 'None')})")
            return False
        time.sleep(0.2)
        res_en = self._call(self.cli_enable, EnableRobot.Request(), timeout=12.0)
        print(f"[{self.label}] EnableRobot response: {res_en}")
        ok = res_en is not None and getattr(res_en, 'res', -1) == 0
        if not ok:
            print(f"[{self.label} ERROR] EnableRobot failed (res={getattr(res_en, 'res', 'None')})")
        return ok

    def disable(self) -> bool:
        res = self._call(self.cli_disable, DisableRobot.Request(), timeout=3.0)
        return res is not None and getattr(res, 'res', -1) == 0

    def set_speed(self, pct: int) -> bool:
        req = SpeedFactor.Request()
        req.ratio = int(pct)
        res = self._call(self.cli_speed, req)
        return res is not None and getattr(res, 'res', -1) == 0

    def clear_error(self) -> bool:
        req = ClearError.Request()
        res = self._call(self.cli_clear, req)
        return res is not None and getattr(res, 'res', -1) == 0

    def mode(self) -> Optional[int]:
        res = self._call(self.cli_mode, RobotMode.Request(), timeout=1.5)
        if res is None or getattr(res, 'res', -1) != 0:
            return None
        try:
            raw = getattr(res, 'robot_return', '') or getattr(res, 'mode', '')
            if isinstance(raw, int):
                return raw
            cleaned = str(raw).strip().strip("{}")
            nums = re.findall(r'\d+', cleaned)
            return int(nums[0]) if nums else None
        except Exception:
            return None

    def read_tcp(self) -> Optional[List[float]]:
        req = GetPose.Request(user=0, tool=int(self.tool_idx))
        res = self._call(self.cli_getpose, req, timeout=2.0)
        if res and getattr(res, 'res', -1) == 0:
            raw_ret = getattr(res, 'robot_return', '') or getattr(res, 'pose', '') or getattr(res, 'format_pose', '')
            if raw_ret:
                match = re.search(r'\{([^}]+)\}', str(raw_ret))
                if match:
                    raw_items = [x.strip() for x in match.group(1).split(',') if x.strip()]
                    if len(raw_items) >= 6:
                        try:
                            return [float(x) for x in raw_items[:6]]
                        except ValueError:
                            pass
                nums = re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', str(raw_ret))
                if len(nums) == 7:
                    return [float(n) for n in nums[1:7]]
                elif len(nums) >= 6:
                    return [float(n) for n in nums[:6]]
        return None

    def get_angle(self) -> Optional[List[float]]:
        res = self._call(self.cli_getangle, GetAngle.Request(), timeout=2.0)
        if res and getattr(res, 'res', -1) == 0:
            raw_ret = getattr(res, 'robot_return', '') or getattr(res, 'angle', '')
            if raw_ret:
                try:
                    match = re.search(r'\{([^}]+)\}', str(raw_ret))
                    raw_str = match.group(1) if match else str(raw_ret)
                    nums = [float(n) for n in re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', raw_str)]
                    if len(nums) == 7:
                        return tuple(nums[1:7])
                    elif len(nums) >= 6:
                        return tuple(nums[:6])
                except Exception:
                    pass
        return None

    def inverse_kin(self, target_pose: List[float]) -> Optional[Tuple[float, ...]]:
        req = InverseKin.Request()
        req.x = float(target_pose[0])
        req.y = float(target_pose[1])
        req.z = float(target_pose[2])
        req.rx = float(target_pose[3])
        req.ry = float(target_pose[4])
        req.rz = float(target_pose[5])
        req.use_joint_near = ""
        req.user = "0"
        req.tool = str(self.tool_idx)

        res = self._call(self.cli_ik, req, timeout=3.0)
        if res and getattr(res, 'res', -1) == 0:
            raw_ret = getattr(res, 'robot_return', '') or getattr(res, 'ik', '') or getattr(res, 'joint', '')
            if raw_ret:
                try:
                    match = re.search(r'\{([^}]+)\}', str(raw_ret))
                    raw_str = match.group(1) if match else str(raw_ret)
                    nums = [float(n) for n in re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', raw_str)]
                    if len(nums) == 7:
                        return tuple(nums[1:7])
                    elif len(nums) >= 6:
                        return tuple(nums[:6])
                except Exception:
                    pass
        return None

    def send_motion_cmd(self, target_pose: List[float], use_movj: bool = True, timeout: float = 12.0) -> bool:
        cli = self.cli_movj if use_movj else self.cli_movl
        srv_name = "MovJ" if use_movj else "MovL"
        cls = MovJ if use_movj else MovL

        m = self.mode()
        print(f"  [{self.label}] Pre-flight mode check before {srv_name}: mode={m}")
        if m is not None and m not in SAFE_MODES:
            print(f"  [{self.label} ERROR] Cannot send {srv_name}: robot is in unsafe mode={m}")
            return False

        req = cls.Request()
        req.mode = False  # False = Cartesian coordinate mode (X, Y, Z, Rx, Ry, Rz)
        req.a = float(target_pose[0])
        req.b = float(target_pose[1])
        req.c = float(target_pose[2])
        req.d = float(target_pose[3])
        req.e = float(target_pose[4])
        req.f = float(target_pose[5])
        req.param_value = []  # Empty list matching XYZ_Points_and_Coordinates.py

        print(f"  [{srv_name}] {self.label} -> [{req.a:.1f}, {req.b:.1f}, {req.c:.1f}, {req.d:.1f}, {req.e:.1f}, {req.f:.1f}]...")
        res = self._call(cli, req, timeout=3.0)
        if res is None or getattr(res, 'res', -1) != 0:
            raw_res = str(res) if res is not None else "None"
            res_val = getattr(res, 'res', 'None') if res is not None else "None"
            print(f"[{self.label} ERROR] {srv_name} command rejected! res={res_val}, raw_response={raw_res}")
            return False

        start = time.monotonic()
        while time.monotonic() - start < timeout:
            m = self.mode()
            if m is not None and m not in SAFE_MODES:
                print(f"[{self.label} ERROR] Robot entered unsafe mode={m} during motion")
                return False
            if m == 5:
                curr = self.read_tcp()
                if curr is not None:
                    dist = math.sqrt((curr[0]-req.a)**2 + (curr[1]-req.b)**2 + (curr[2]-req.c)**2)
                    if dist < 8.0:
                        return True
            time.sleep(0.1)

        print(f"[{self.label} WARN] {srv_name} motion verification timed out after {timeout}s")
        return True

    def servoj_async(self, joint_angles: Tuple[float, ...]) -> bool:
        req = ServoJ.Request()
        req.a, req.b, req.c = float(joint_angles[0]), float(joint_angles[1]), float(joint_angles[2])
        req.d, req.e, req.f = float(joint_angles[3]), float(joint_angles[4]), float(joint_angles[5])
        req.param_value = ["t=0.05"]
        res = self._call(self.cli_servoj, req, timeout=1.0)
        return res is not None and getattr(res, 'res', -1) == 0

    def servoj_blocking(self, joint_angles: Tuple[float, ...], timeout: float = 5.0) -> bool:
        if not self.servoj_async(joint_angles):
            return False
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            curr = self.get_angle()
            if curr is not None:
                err = max(abs(curr[i] - joint_angles[i]) for i in range(6))
                if err < 1.5:
                    return True
            time.sleep(0.05)
        return False


# ══════════════════════════════════════════════════════════════════════════
# MAIN PICK & PLACE CONTROLLER NODE
# ══════════════════════════════════════════════════════════════════════════

class VisionPickPlaceController(Node):
    """ROS2 Node managing autonomous vision pick & place pipeline for dual Dobot Nova 5 arms."""

    def __init__(self, pipeline, align, intrinsics, depth_scale):
        super().__init__("vision_pick_place_controller")
        self.pipeline = pipeline
        self.align = align
        self.intrinsics = intrinsics
        self.depth_scale = depth_scale

        self.bot1 = Bot(self, 1)
        self.bot2 = Bot(self, 2)
        self.bots = {1: self.bot1, 2: self.bot2}

        self.H_cam2base = {1: load_calibration_matrix(1), 2: load_calibration_matrix(2)}
        self.hsv_cfg = load_hsv()
        self.tunables = load_calibration_tunables()
        self.min_area = MIN_CONTOUR_AREA
        self.tracker = TrayQuadTracker(throttle_sec=0.5, ease_alpha=0.15, max_jump_px=150.0, max_area_change=0.40)

        self._latest_frames_lock = threading.Lock()
        self._latest_color = None
        self._latest_depth_frame = None
        self._latest_frame_time = 0.0
        self.current_stage_text = "LIVE VISION - READY"
        self.locked_points = None
        self.locked_overlay_data = None
        self.is_locked = False

    def get_projected_tcp_pixel(self, bot_id: int) -> Tuple[Optional[int], Optional[int]]:
        """Reads live TCP pose for bot_id, converts base XYZ to camera XYZ, and projects to 2D pixel coordinates."""
        try:
            bot = self.bots[bot_id]
            H = self.H_cam2base[bot_id]
            if not bot.cli_getpose.service_is_ready():
                return None, None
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

    def parallel(self, fn):
        out = [None, None]
        def run(i, b): out[i] = fn(b)
        ts = [threading.Thread(target=run, args=(i, b)) for i, b in enumerate([self.bot1, self.bot2])]
        for t in ts: t.start()
        for t in ts: t.join()
        return out

    def _watch(self, abort_flag: threading.Event, stop_event: threading.Event):
        while not stop_event.is_set() and not abort_flag.is_set():
            m1 = self.bot1.mode()
            m2 = self.bot2.mode()
            if (m1 is not None and m1 not in SAFE_MODES) or (m2 is not None and m2 not in SAFE_MODES):
                print(f"\n*** STOP/FAULT DETECTED (Bot1 mode={m1}, Bot2 mode={m2}) — aborting motion ***")
                abort_flag.set()
                return
            time.sleep(WATCH_POLL_DT)

    def _run_watched(self, work_fn):
        abort_flag = threading.Event()
        stop_event = threading.Event()
        watchdog = threading.Thread(target=self._watch, args=(abort_flag, stop_event))
        watchdog.start()
        result = work_fn(abort_flag)
        stop_event.set()
        watchdog.join()
        return result, abort_flag.is_set()

    # ── Vision: Tray detection & 3D anchor points extraction ─────────────
    def capture_tray_points(self) -> Optional[Dict]:
        """
        Runs Tray_Detector_CV.py's vision engine pipeline on the latest frame:
        Extracts 3 sets of anchor points (Anchor, PreGrasp, Grasp) in 3D camera frame (meters)
        and converts them to robot base frame (mm) via calibration matrix.
        """
        color_img = None
        depth_frame = None
        deadline = time.monotonic() + 3.0

        while time.monotonic() < deadline:
            with self._latest_frames_lock:
                if self._latest_color is not None and self._latest_depth_frame is not None:
                    age = time.monotonic() - self._latest_frame_time
                    if age <= 1.5:
                        color_img = self._latest_color.copy()
                        depth_frame = self._latest_depth_frame
                        break
            time.sleep(0.05)

        if color_img is None or depth_frame is None:
            print("[VISION ERROR] Failed to acquire fresh frame from background camera stream.")
            return None

        lit_img = preprocess_for_lighting(color_img)
        hsv_img = cv2.cvtColor(lit_img, cv2.COLOR_BGR2HSV)
        mask = make_mask(hsv_img, self.hsv_cfg)
        raw_quad, _ = find_tray_quad(mask, self.min_area)

        quad = self.tracker.update(raw_quad, depth_frame, self.intrinsics)

        if quad is None:
            print("[VISION ERROR] No blue tray detected in frame.")
            return None

        angle, long_edge_px, center, long_pair_is_top_bottom = quad_long_edge_info(quad)
        left_edge, right_edge = quad_short_edges(quad, long_pair_is_top_bottom)

        bot1_anchor_2d = edge_midpoint(left_edge)
        bot2_anchor_2d = edge_midpoint(right_edge)

        bot1_anchor_xyz = get_robust_depth_at(depth_frame, bot1_anchor_2d[0], bot1_anchor_2d[1], self.intrinsics)
        bot2_anchor_xyz = get_robust_depth_at(depth_frame, bot2_anchor_2d[0], bot2_anchor_2d[1], self.intrinsics)

        if bot1_anchor_xyz is None or bot2_anchor_xyz is None:
            print(f"[VISION ERROR] Invalid depth at tray anchor points: Bot1={bot1_anchor_xyz is not None}, Bot2={bot2_anchor_xyz is not None}")
            return None

        outward_offset = self.tunables.get("pre_grasp_outward_offset_mm", 100.0)
        z_clearance = self.tunables.get("pregrasp_z_clearance_mm", 70.0)
        insert_depth = self.tunables.get("grasp_insert_depth_mm", 0.0)

        # Save locked overlay data for frozen renderer display
        px_per_mm = long_edge_px / BIN_LENGTH_MM
        offset_out_px = outward_offset * px_per_mm
        offset_grp_px = insert_depth * px_per_mm
        offset_anc_px = ANCHOR_INSET_DEPTH_MM * px_per_mm

        self.locked_overlay_data = {
            "quad": quad.copy(),
            "angle": angle,
            "bot1_anchor_2d": perpendicular_outward_point(left_edge, center, -offset_anc_px),
            "bot2_anchor_2d": perpendicular_outward_point(right_edge, center, -offset_anc_px),
            "bot1_pre_2d": perpendicular_outward_point(left_edge, center, offset_out_px),
            "bot2_pre_2d": perpendicular_outward_point(right_edge, center, offset_out_px),
            "bot1_grasp_2d": perpendicular_outward_point(left_edge, center, -(offset_anc_px + offset_grp_px)),
            "bot2_grasp_2d": perpendicular_outward_point(right_edge, center, -(offset_anc_px + offset_grp_px)),
        }

        # Convert 3D camera edge midpoints (meters) -> robot base frame (mm) via .npy matrix
        b1_edge_mm = camera_to_robot_base(*[v * 1000.0 for v in bot1_anchor_xyz], self.H_cam2base[1])
        b2_edge_mm = camera_to_robot_base(*[v * 1000.0 for v in bot2_anchor_xyz], self.H_cam2base[2])

        # Compute dynamic horizontal unit vector u_axis = (u_x, u_y, 0.0) in robot base frame perpendicular to slot opening
        u1_axis = compute_base_slot_insertion_axis(left_edge, center, depth_frame, self.intrinsics, self.H_cam2base[1])
        u2_axis = compute_base_slot_insertion_axis(right_edge, center, depth_frame, self.intrinsics, self.H_cam2base[2])

        # Apply ANCHOR_INSET_DEPTH_MM (10.0mm, reduced from 30.0mm legacy baseline) along inward insertion axis (-u_axis)
        b1_anc_mm = (
            float(b1_edge_mm[0] - ANCHOR_INSET_DEPTH_MM * u1_axis[0]),
            float(b1_edge_mm[1] - ANCHOR_INSET_DEPTH_MM * u1_axis[1]),
            float(b1_edge_mm[2]),
        )
        b2_anc_mm = (
            float(b2_edge_mm[0] - ANCHOR_INSET_DEPTH_MM * u2_axis[0]),
            float(b2_edge_mm[1] - ANCHOR_INSET_DEPTH_MM * u2_axis[1]),
            float(b2_edge_mm[2]),
        )

        # Separate pre-grasp standoff into two explicit components:
        # 1. Pure horizontal retreat along slot axis (outward_offset in table plane)
        b1_pre_horiz_delta = [outward_offset * u1_axis[0], outward_offset * u1_axis[1], 0.0]
        b2_pre_horiz_delta = [outward_offset * u2_axis[0], outward_offset * u2_axis[1], 0.0]

        # 2. Pure vertical Z lift clearance (z_clearance)
        b1_pre_z_delta = [0.0, 0.0, z_clearance]
        b2_pre_z_delta = [0.0, 0.0, z_clearance]

        # PreGrasp Target Pose:
        b1_pre_mm = (
            float(b1_anc_mm[0] + b1_pre_horiz_delta[0]),
            float(b1_anc_mm[1] + b1_pre_horiz_delta[1]),
            float(b1_anc_mm[2] + b1_pre_z_delta[2]),
        )
        b2_pre_mm = (
            float(b2_anc_mm[0] + b2_pre_horiz_delta[0]),
            float(b2_anc_mm[1] + b2_pre_horiz_delta[1]),
            float(b2_anc_mm[2] + b2_pre_z_delta[2]),
        )

        # Grasp Stage: Apply insert_depth along the exact REVERSE of that same slot axis u_axis (-u_axis)
        b1_grp_inward_delta = [-insert_depth * u1_axis[0], -insert_depth * u1_axis[1], 0.0]
        b2_grp_inward_delta = [-insert_depth * u2_axis[0], -insert_depth * u2_axis[1], 0.0]

        b1_grp_mm = (
            float(b1_anc_mm[0] + b1_grp_inward_delta[0]),
            float(b1_anc_mm[1] + b1_grp_inward_delta[1]),
            float(b1_anc_mm[2]),
        )
        b2_grp_mm = (
            float(b2_anc_mm[0] + b2_grp_inward_delta[0]),
            float(b2_anc_mm[1] + b2_grp_inward_delta[1]),
            float(b2_anc_mm[2]),
        )

        # Floor safety check on derived grasp points
        safe1, msg1 = check_floor_safety(b1_grp_mm[2])
        safe2, msg2 = check_floor_safety(b2_grp_mm[2])
        if not safe1 or not safe2:
            print(f"[VISION REJECT] Derived grasp Z below floor safety threshold ({Z_SAFE_FLOOR_MM:.1f}mm): Bot1 Z={b1_grp_mm[2]:.1f}mm ({msg1}), Bot2 Z={b2_grp_mm[2]:.1f}mm ({msg2}) — capture rejected.")
            return None

        # ── DIRECTION CHECK DIAGNOSTIC (Part 1) ───────────────────────────────
        # Measures whether grasp moved INWARD (toward bin center) or OUTWARD (away)
        # relative to the raw detected edge, so sign flips in the insertion formula are visible.
        for bot_label, edge_mm, anc_mm, grp_mm, u_ax in [
            ("Bot1", b1_edge_mm, b1_anc_mm, b1_grp_mm, u1_axis),
            ("Bot2", b2_edge_mm, b2_anc_mm, b2_grp_mm, u2_axis),
        ]:
            # Project onto outward axis: positive = outward from edge, negative = inward
            anc_proj = (anc_mm[0] - edge_mm[0]) * u_ax[0] + (anc_mm[1] - edge_mm[1]) * u_ax[1]
            grp_proj = (grp_mm[0] - edge_mm[0]) * u_ax[0] + (grp_mm[1] - edge_mm[1]) * u_ax[1]
            anc_dir = "OUTWARD" if anc_proj >= 0 else "INWARD"
            grp_dir = "OUTWARD" if grp_proj >= 0 else "INWARD"
            grp_vs_anc = grp_proj - anc_proj
            grp_vs_anc_dir = "FARTHER outward" if grp_vs_anc >= 0 else "DEEPER inward"
            print(f"  [DIRECTION CHECK {bot_label}] Anchor is {abs(anc_proj):.1f}mm {anc_dir} from raw edge")
            print(f"  [DIRECTION CHECK {bot_label}] Grasp  is {abs(grp_proj):.1f}mm {grp_dir} from raw edge")
            print(f"  [DIRECTION CHECK {bot_label}] Grasp is {abs(grp_vs_anc):.1f}mm {grp_vs_anc_dir} than anchor (insert_depth={insert_depth:+.1f}mm)")

        print("=" * 75)
        print(f"[VISION ENGINE] Blue tray detected | angle = {angle:+.2f} deg")
        print(f"  -> Fixed Vision Anchor Inset: ANCHOR_INSET_DEPTH_MM = {ANCHOR_INSET_DEPTH_MM:.1f}mm (reduced from legacy 30.0mm baseline)")
        print(f"  -> Active Tunables: Standoff={outward_offset:.1f}mm | PreGrasp Z Clearance=+{z_clearance:.1f}mm | Grasp Insertion Depth={insert_depth:+.1f}mm")
        print("  -------------------------------------------------------------------------")
        print(f"  [Bot1 APPROACH AXIS] Unit Vector (X, Y, Z): {[round(v, 4) for v in u1_axis]}")
        print(f"    - Raw Edge Base Position      : {[round(v, 1) for v in b1_edge_mm]} mm")
        print(f"    - PreGrasp Horizontal Retreat : {[round(v, 1) for v in b1_pre_horiz_delta]} mm (dist = {outward_offset:.1f} mm)")
        print(f"    - PreGrasp Z Lift Clearance   : {[round(v, 1) for v in b1_pre_z_delta]} mm")
        print(f"    - Grasp Slot Inward Insertion : {[round(v, 1) for v in b1_grp_inward_delta]} mm (depth = {insert_depth:.1f} mm)")
        print(f"    -> Bot1 Anchor Base XYZ   : {[round(v, 1) for v in b1_anc_mm]} mm (inset = {ANCHOR_INSET_DEPTH_MM:.1f} mm)")
        print(f"    -> Bot1 PreGrasp Base XYZ : {[round(v, 1) for v in b1_pre_mm]} mm")
        print(f"    -> Bot1 Grasp Base XYZ    : {[round(v, 1) for v in b1_grp_mm]} mm")
        print("  -------------------------------------------------------------------------")
        print(f"  [Bot2 APPROACH AXIS] Unit Vector (X, Y, Z): {[round(v, 4) for v in u2_axis]}")
        print(f"    - Raw Edge Base Position      : {[round(v, 1) for v in b2_edge_mm]} mm")
        print(f"    - PreGrasp Horizontal Retreat : {[round(v, 1) for v in b2_pre_horiz_delta]} mm (dist = {outward_offset:.1f} mm)")
        print(f"    - PreGrasp Z Lift Clearance   : {[round(v, 1) for v in b2_pre_z_delta]} mm")
        print(f"    - Grasp Slot Inward Insertion : {[round(v, 1) for v in b2_grp_inward_delta]} mm (depth = {insert_depth:.1f} mm)")
        print(f"    -> Bot2 Anchor Base XYZ   : {[round(v, 1) for v in b2_anc_mm]} mm (inset = {ANCHOR_INSET_DEPTH_MM:.1f} mm)")
        print(f"    -> Bot2 PreGrasp Base XYZ : {[round(v, 1) for v in b2_pre_mm]} mm")
        print(f"    -> Bot2 Grasp Base XYZ    : {[round(v, 1) for v in b2_grp_mm]} mm")
        print("=" * 75)

        return {
            "angle": angle,
            "bot1": {"anchor": b1_anc_mm, "pregrasp": b1_pre_mm, "grasp": b1_grp_mm, "u_axis": u1_axis},
            "bot2": {"anchor": b2_anc_mm, "pregrasp": b2_pre_mm, "grasp": b2_grp_mm, "u_axis": u2_axis},
        }

    # ── Individual (non-synchronized) staged approach ──────────────────
    def _move_bot_individual(self, bot_id: int, base_xyz: Tuple[float, float, float], abort_flag: threading.Event) -> bool:
        if abort_flag.is_set():
            return False
        bot = self.bots[bot_id]

        safe_floor, floor_msg = check_floor_safety(base_xyz[2])
        if not safe_floor:
            print(f"[FLOOR REJECT] Bot {bot_id} motion blocked: {floor_msg}")
            return False

        valid, msg = clamp_and_check_workspace(*base_xyz)
        if not valid:
            print(f"[SAFETY REJECT] Bot {bot_id} target out of workspace bounds: {msg}")
            return False

        current = bot.read_tcp()
        if current is None:
            print(f"[ERROR] Could not read TCP pose for Bot {bot_id}")
            return False

        target = [base_xyz[0], base_xyz[1], base_xyz[2], 180.0, 0.0, current[5]]

        ik_sol = bot.inverse_kin(target)
        print(f"  -> Bot {bot_id} target TCP: [{target[0]:.1f}, {target[1]:.1f}, {target[2]:.1f}, {target[3]:.1f}, {target[4]:.1f}, {target[5]:.1f}] mm | IK: {'OK' if ik_sol else 'FALLBACK (MovJ)'}")

        return bot.send_motion_cmd(target, use_movj=True)

    # ── Synchronized lockstep motion (Ported from XYZ_Points_and_Coordinates.py) ──
    def _execute_lockstep_base(self, target1: List[float], target2: List[float], abort_flag: threading.Event) -> bool:
        """True synchronized ServoJ-streamed motion with MovJ fallback."""
        if abort_flag.is_set():
            return False

        time.sleep(0.3)

        m1, m2 = self.bot1.mode(), self.bot2.mode()
        if (m1 is not None and m1 not in SAFE_MODES) or (m2 is not None and m2 not in SAFE_MODES):
            print(f"[ABORT] Lockstep motion aborted: Bot1 mode={m1}, Bot2 mode={m2} (must be in SAFE_MODES).")
            abort_flag.set()
            return False

        safe1, msg1 = check_floor_safety(target1[2])
        safe2, msg2 = check_floor_safety(target2[2])
        if not safe1 or not safe2:
            if not safe1: print(f"[FLOOR REJECT] Bot 1: {msg1}")
            if not safe2: print(f"[FLOOR REJECT] Bot 2: {msg2}")
            return False

        valid1, msg1 = clamp_and_check_workspace(target1[0], target1[1], target1[2])
        valid2, msg2 = clamp_and_check_workspace(target2[0], target2[1], target2[2])
        if not valid1 or not valid2:
            if not valid1: print(f"[SAFETY REJECT] Bot 1 target out of bounds: {msg1}")
            if not valid2: print(f"[SAFETY REJECT] Bot 2 target out of bounds: {msg2}")
            return False

        p1 = self.bot1.read_tcp()
        p2 = self.bot2.read_tcp()
        if p1 is not None: target1[5] = p1[5]
        if p2 is not None: target2[5] = p2[5]

        start_j1 = self.bot1.get_angle()
        start_j2 = self.bot2.get_angle()
        target_j1 = self.bot1.inverse_kin(target1)
        target_j2 = self.bot2.inverse_kin(target2)

        print(f"  -> Lockstep Target Bot1 TCP: [{target1[0]:.1f}, {target1[1]:.1f}, {target1[2]:.1f}, {target1[3]:.1f}, {target1[4]:.1f}, {target1[5]:.1f}] | IK: {'OK' if target_j1 else 'FALLBACK'}")
        print(f"  -> Lockstep Target Bot2 TCP: [{target2[0]:.1f}, {target2[1]:.1f}, {target2[2]:.1f}, {target2[3]:.1f}, {target2[4]:.1f}, {target2[5]:.1f}] | IK: {'OK' if target_j2 else 'FALLBACK'}")

        if start_j1 is None or start_j2 is None or target_j1 is None or target_j2 is None:
            print("[LOCKSTEP FALLBACK] IK or joint angles unavailable — executing parallel MovJ motion for Bot1 & Bot2...")
            res = [False, False]
            def move_bot(idx, bot_id, target):
                res[idx] = self.bots[bot_id].send_motion_cmd(target, use_movj=True)
            ts = [
                threading.Thread(target=move_bot, args=(0, 1, target1)),
                threading.Thread(target=move_bot, args=(1, 2, target2)),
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

        prime_ok = [None, None]
        def prime(i, bot, pt):
            prime_ok[i] = bot.servoj_blocking(pt, timeout=5.0)

        ts = [threading.Thread(target=prime, args=(0, self.bot1, start_j1)),
              threading.Thread(target=prime, args=(1, self.bot2, start_j2))]
        for t in ts: t.start()
        for t in ts: t.join()

        if not all(prime_ok):
            print("[LOCKSTEP FALLBACK] ServoJ priming unacknowledged — executing parallel MovJ motion for Bot1 & Bot2...")
            res = [False, False]
            def move_bot(idx, bot_id, target):
                res[idx] = self.bots[bot_id].send_motion_cmd(target, use_movj=True)
            ts = [
                threading.Thread(target=move_bot, args=(0, 1, target1)),
                threading.Thread(target=move_bot, args=(1, 2, target2)),
            ]
            for t in ts: t.start()
            for t in ts: t.join()
            return all(res)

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

    def lockstep_relative(self, dxyz: Tuple[float, float, float], abort_flag: threading.Event) -> bool:
        p1 = self.bot1.read_tcp()
        p2 = self.bot2.read_tcp()
        if p1 is None or p2 is None:
            print("[ERROR] Could not read current TCP pose for one or both bots")
            return False
        t1 = [p1[0] + dxyz[0], p1[1] + dxyz[1], p1[2] + dxyz[2], 180.0, 0.0, p1[5]]
        t2 = [p2[0] + dxyz[0], p2[1] + dxyz[1], p2[2] + dxyz[2], 180.0, 0.0, p2[5]]
        return self._execute_lockstep_base(t1, t2, abort_flag)

    def lockstep_absolute(self, base1_xyz, base2_xyz, abort_flag: threading.Event) -> bool:
        p1 = self.bot1.read_tcp()
        p2 = self.bot2.read_tcp()
        if p1 is None or p2 is None:
            print("[ERROR] Could not read current TCP pose for one or both bots")
            return False
        t1 = [base1_xyz[0], base1_xyz[1], base1_xyz[2], 180.0, 0.0, p1[5]]
        t2 = [base2_xyz[0], base2_xyz[1], base2_xyz[2], 180.0, 0.0, p2[5]]
        return self._execute_lockstep_base(t1, t2, abort_flag)

    # ── Step-by-step confirmation helper ──────────────────────────────
    def _prompt_step(self, stage_num: str, stage_desc: str) -> bool:
        self.current_stage_text = f"STAGE {stage_num}: {stage_desc.upper()}"
        print(f"\n" + "=" * 64)
        print(f" [STEP VERIFICATION] STAGE {stage_num}: {stage_desc}")
        print("=" * 64)
        try:
            resp = input(f"Press ENTER to execute STAGE {stage_num} (or 'q' to abort): ").strip().lower()
            if resp in ('q', 'quit', 'abort'):
                print(f"[STEP VERIFICATION] Aborted at Stage {stage_num} by user.")
                self.current_stage_text = "MOTION ABORTED"
                return False
            return True
        except (EOFError, KeyboardInterrupt):
            print("\n[STEP VERIFICATION] Aborted.")
            self.current_stage_text = "MOTION ABORTED"
            return False

    # ── Interactive Lock-in & Execution ────────────────────────────────
    def cmd_lock_in(self) -> Optional[Dict]:
        """Captures fresh vision detection with retake option, locks in points, converts via .npy calibration."""
        print("\n[VISION LOCK-IN] Enabling both bots and checking live vision stream...")
        self.parallel(lambda b: b.enable())
        self.parallel(lambda b: b.set_speed(MOVE_SPEED))

        while True:
            self.is_locked = False
            self.locked_overlay_data = None

            pts = self.capture_tray_points()
            if pts is None:
                print("[LOCK-IN ERROR] Vision tray detection failed — cannot lock in points.")
                return None

            self.locked_points = pts
            self.is_locked = True
            print("\n✔ Vision detection locked in. Review the overlay and values above.")

            try:
                resp = input("Accept this detection? [Enter]=accept, 'retake'=re-detect, 'q'=cancel: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\n[LOCK-IN] Cancelled.")
                self.is_locked = False
                self.locked_overlay_data = None
                return None

            if resp in ('q', 'quit', 'cancel'):
                print("[LOCK-IN] Cancelled by user.")
                self.is_locked = False
                self.locked_overlay_data = None
                return None
            elif resp in ('retake', 'r', 'retry'):
                print("\n[LOCK-IN] Retaking detection — re-running vision engine...")
                continue
            else:
                # Accept (Enter or any other input)
                print("✔ Detection accepted and locked in.")
                return pts

    def execute_pick_sequence(self, pts: Dict, auto_mode: bool = True):
        """
        Executes coordinate-locked Pre-grasp -> Grasp motion using locked-in 3D base coordinates.
        Grasp approach is split into two sub-stages (matching XYZ_Points_and_Coordinates.py coordinate-lock architecture):
          Stage 1b-i:  Horizontal insertion at pre-grasp Z height (XY move only, Z locked at pre-grasp level)
          Stage 1b-ii: Pure Z-only descent to grasp Z (XY locked, Z drops to slot level)
        This prevents diagonal approach paths that cause the clamp to hit the bin wall.
        """
        b1_pre, b1_grp = pts["bot1"]["pregrasp"], pts["bot1"]["grasp"]
        b2_pre, b2_grp = pts["bot2"]["pregrasp"], pts["bot2"]["grasp"]

        outward_offset = self.tunables.get("pre_grasp_outward_offset_mm", 100.0)
        z_clearance = self.tunables.get("pregrasp_z_clearance_mm", 70.0)
        insert_depth = self.tunables.get("grasp_insert_depth_mm", 0.0)

        # Compute intermediate waypoints for coordinate-locked approach:
        # Stage 1b-i target: grasp XY at pre-grasp Z height (horizontal slide-in)
        b1_horiz = (b1_grp[0], b1_grp[1], b1_pre[2])
        b2_horiz = (b2_grp[0], b2_grp[1], b2_pre[2])

        # Stage 1b-ii target: grasp XYZ (pure Z descent from pre-grasp Z to grasp Z)
        b1_zdrop = b1_grp
        b2_zdrop = b2_grp

        # --- Stage 1a: Pre-grasp ---
        if not auto_mode:
            if not self._prompt_step("1a", f"Individual Pre-Grasp Pose (+{outward_offset:.0f}mm Standoff, +{z_clearance:.0f}mm Z Clearance)"):
                return

        self.current_stage_text = "EXECUTING STAGE 1a: PRE-GRASP"
        print(f"\n[STAGE 1a] Moving Bot1 -> {np.round(b1_pre, 1)} mm | Bot2 -> {np.round(b2_pre, 1)} mm")

        def stage1a(abort_flag):
            res = [False, False]
            def m(i, bot_id, pre_xyz):
                res[i] = self._move_bot_individual(bot_id, pre_xyz, abort_flag)
            ts = [threading.Thread(target=m, args=(0, 1, b1_pre)),
                  threading.Thread(target=m, args=(1, 2, b2_pre))]
            for t in ts: t.start()
            for t in ts: t.join()
            return all(res)

        ok, aborted = self._run_watched(stage1a)
        if aborted or not ok:
            print("[MOTION ERROR] Stage 1a (Pre-grasp) failed or was aborted.")
            return

        # --- Stage 1b-i: Coordinate-Lock Horizontal Insertion (XY slide at pre-grasp Z) ---
        if not auto_mode:
            if not self._prompt_step("1b-i", f"Horizontal Insertion at PreGrasp Z height (XY slide to grasp position, Z locked at {b1_pre[2]:.0f}mm)"):
                return

        self.current_stage_text = "EXECUTING STAGE 1b-i: HORIZONTAL INSERTION (Z LOCKED)"
        print(f"\n[STAGE 1b-i] COORD-LOCK Horizontal slide: Bot1 -> {np.round(b1_horiz, 1)} mm | Bot2 -> {np.round(b2_horiz, 1)} mm")
        print(f"  (Z stays locked at pre-grasp height: Bot1 Z={b1_pre[2]:.1f}mm, Bot2 Z={b2_pre[2]:.1f}mm)")

        def stage1b_horiz(abort_flag):
            res = [False, False]
            def m(i, bot_id, horiz_xyz):
                res[i] = self._move_bot_individual(bot_id, horiz_xyz, abort_flag)
            ts = [threading.Thread(target=m, args=(0, 1, b1_horiz)),
                  threading.Thread(target=m, args=(1, 2, b2_horiz))]
            for t in ts: t.start()
            for t in ts: t.join()
            return all(res)

        ok, aborted = self._run_watched(stage1b_horiz)
        if aborted or not ok:
            print("[MOTION ERROR] Stage 1b-i (Horizontal Insertion) failed or was aborted.")
            return

        # --- Stage 1b-ii: Coordinate-Lock Pure Z Descent (XY locked, Z drops to grasp level) ---
        if not auto_mode:
            if not self._prompt_step("1b-ii", f"Pure Z Descent to grasp level (XY locked, Z drops {z_clearance:.0f}mm)"):
                return

        self.current_stage_text = "EXECUTING STAGE 1b-ii: Z DESCENT (XY LOCKED)"
        print(f"\n[STAGE 1b-ii] COORD-LOCK Z descent: Bot1 -> {np.round(b1_zdrop, 1)} mm | Bot2 -> {np.round(b2_zdrop, 1)} mm")
        print(f"  (XY locked at grasp position; Z drops: Bot1 {b1_pre[2]:.1f} -> {b1_grp[2]:.1f}mm, Bot2 {b2_pre[2]:.1f} -> {b2_grp[2]:.1f}mm)")

        def stage1b_zdrop(abort_flag):
            res = [False, False]
            def m(i, bot_id, zdrop_xyz):
                res[i] = self._move_bot_individual(bot_id, zdrop_xyz, abort_flag)
            ts = [threading.Thread(target=m, args=(0, 1, b1_zdrop)),
                  threading.Thread(target=m, args=(1, 2, b2_zdrop))]
            for t in ts: t.start()
            for t in ts: t.join()
            return all(res)

        ok, aborted = self._run_watched(stage1b_zdrop)
        if aborted or not ok:
            print("[MOTION ERROR] Stage 1b-ii (Z Descent) failed or was aborted.")
            return

        # ── POST-GRASP POSE & COLLISION DIAGNOSTIC LOGGING ────────────────
        print("\n" + "=" * 75)
        print("  [POST-GRASP DIAGNOSTIC VERIFICATION]")
        print("=" * 75)
        for bot_id, grp_target in [(1, b1_grp), (2, b2_grp)]:
            bot = self.bots[bot_id]
            m_after = bot.mode()
            actual_tcp = bot.read_tcp()
            print(f"  Bot {bot_id} Robot Mode after Grasp: {m_after}")
            if m_after is not None and m_after not in SAFE_MODES:
                print(f"  *** [COLLISION SUSPECTED] Bot {bot_id} mode dropped to unsafe mode {m_after}! ***")

            if actual_tcp is not None:
                dx = actual_tcp[0] - grp_target[0]
                dy = actual_tcp[1] - grp_target[1]
                dz = actual_tcp[2] - grp_target[2]
                error_dist_mm = math.sqrt(dx*dx + dy*dy + dz*dz)
                print(f"  Bot {bot_id} Target Grasp TCP : {[round(v, 1) for v in grp_target[:3]]} mm")
                print(f"  Bot {bot_id} Actual Final TCP  : {[round(v, 1) for v in actual_tcp[:3]]} mm")
                print(f"  Bot {bot_id} Discrepancy Error: {error_dist_mm:.1f} mm (delta XYZ: [{dx:+.1f}, {dy:+.1f}, {dz:+.1f}] mm)")
                if error_dist_mm > 5.0:
                    print(f"  *** [COLLISION / RECOIL DETECTED] Bot {bot_id} TCP error ({error_dist_mm:.1f}mm > 5.0mm) — arm was physically pushed back / recoiled by contact force! ***")
            else:
                print(f"  Bot {bot_id} Actual Final TCP: Unable to read pose")
        print("=" * 75 + "\n")

        self.current_stage_text = "LIVE VISION - READY"
        print("✔ Pre-grasp -> Coordinate-locked Grasp motion sequence completed successfully.")

    def cmd_calibrate(self):
        """Interactive calibration loop with adaptive binary-search step halving on direction reversals."""
        print("\n" + "=" * 70)
        print("  INTERACTIVE VISION OFFSET CALIBRATION MODE (cal)")
        print("=" * 70)
        print("Executes detect -> lock-in -> pre-grasp -> grasp, then prompts for visual")
        print("feedback to empirically tune standoff distance, Z clearance, and insertion depth.\n")

        # Step size and direction history for adaptive binary search
        step_z = 5.0
        step_xy = 10.0
        step_g = 10.0

        last_dir_z = None
        last_dir_xy = None
        last_dir_g = None

        iteration = 1
        while True:
            print(f"\n" + "=" * 60)
            print(f" [CALIBRATION ITERATION #{iteration}]")
            print(f" Current Active Settings:")
            print(f"   - Fixed Vision Anchor Inset   : {ANCHOR_INSET_DEPTH_MM:.1f} mm (reduced from 30.0mm)")
            print(f"   - PreGrasp Standoff Distance  : {self.tunables['pre_grasp_outward_offset_mm']:.1f} mm")
            print(f"   - PreGrasp Z Height Clearance : {self.tunables['pregrasp_z_clearance_mm']:.1f} mm")
            print(f"   - Grasp Slot Insertion Depth  : {self.tunables['grasp_insert_depth_mm']:.1f} mm (range: [{BOUNDS['grasp_insert_depth_mm'][0]:.1f}, {BOUNDS['grasp_insert_depth_mm'][1]:.1f}] mm)")
            print("=" * 60)

            self.is_locked = False
            self.locked_overlay_data = None
            pts = self.cmd_lock_in()
            if pts is None:
                print("[CALIBRATION ERROR] Vision lock-in failed — aborting calibration run.")
                break

            print("\n[CALIBRATION] Executing Pre-grasp -> Grasp sequence...")
            self.execute_pick_sequence(pts, auto_mode=True)

            print("\n" + "-" * 60)
            print(" [INTERACTIVE FEEDBACK QUESTIONS]")
            print("-" * 60)

            # Question 1: PreGrasp Height Z
            print("Q1: Did Pre-Grasp Z height look correct (hover clearance above slot opening)?")
            print("    [y] Correct height")
            print("    [l] Too low (dipped past / touched slot opening)")
            print("    [h] Too high (excessive clearance)")
            resp_z = input("Select [y/l/h] (default=y): ").strip().lower()

            # Question 2: PreGrasp Standoff XY
            print("\nQ2: Did Pre-Grasp horizontal standoff look correct (outward distance)?")
            print("    [y] Correct standoff distance")
            print("    [f] Too far out (excessive standoff)")
            print("    [c] Too close (too near the bin edge)")
            resp_xy = input("Select [y/f/c] (default=y): ").strip().lower()

            # Question 3: Grasp Insertion Depth
            print("\nQ3: Did Grasp seat fully inside the clamp handle slot?")
            print("    [y] Seated fully in slot cut-out")
            print("    [s] Short / touched outer bin wall (needs deeper insertion)")
            print("    [o] Overshot / collided / recoiled against inner bin wall (needs smaller/negative depth)")
            resp_g = input("Select [y/s/o] (default=y): ").strip().lower()

            adjusted = False

            # Adjust Z clearance
            old_z = self.tunables['pregrasp_z_clearance_mm']
            if resp_z in ('l', 'h'):
                if last_dir_z is not None and resp_z != last_dir_z:
                    step_z = max(1.0, step_z / 2.0)
                    print(f"  [BINARY SEARCH] Direction reversed for Z clearance! Halving step size to {step_z:.1f}mm.")
                last_dir_z = resp_z

                delta_z = step_z if resp_z == 'l' else -step_z
                new_z = min(max(BOUNDS['pregrasp_z_clearance_mm'][0], old_z + delta_z), BOUNDS['pregrasp_z_clearance_mm'][1])
                self.tunables['pregrasp_z_clearance_mm'] = new_z
                print(f"\n  ✔ Adjusting PREGRASP_Z_CLEARANCE_MM: {old_z:.1f}mm -> {new_z:.1f}mm ({delta_z:+.1f}mm step)")
                if new_z in BOUNDS['pregrasp_z_clearance_mm']:
                    print(f"     [BOUND WARNING] Reached bound limit ({new_z:.1f}mm).")
                adjusted = True

            # Adjust Standoff distance
            old_xy = self.tunables['pre_grasp_outward_offset_mm']
            if resp_xy in ('f', 'c'):
                if last_dir_xy is not None and resp_xy != last_dir_xy:
                    step_xy = max(1.0, step_xy / 2.0)
                    print(f"  [BINARY SEARCH] Direction reversed for Standoff! Halving step size to {step_xy:.1f}mm.")
                last_dir_xy = resp_xy

                delta_xy = -step_xy if resp_xy == 'f' else step_xy
                new_xy = min(max(BOUNDS['pre_grasp_outward_offset_mm'][0], old_xy + delta_xy), BOUNDS['pre_grasp_outward_offset_mm'][1])
                self.tunables['pre_grasp_outward_offset_mm'] = new_xy
                print(f"\n  ✔ Adjusting PRE_GRASP_OUTWARD_OFFSET_MM: {old_xy:.1f}mm -> {new_xy:.1f}mm ({delta_xy:+.1f}mm step)")
                if new_xy in BOUNDS['pre_grasp_outward_offset_mm']:
                    print(f"     [BOUND WARNING] Reached bound limit ({new_xy:.1f}mm).")
                adjusted = True

            # Adjust Grasp Insertion Depth
            old_g = self.tunables['grasp_insert_depth_mm']
            if resp_g in ('s', 'o'):
                if last_dir_g is not None and resp_g != last_dir_g:
                    step_g = max(1.0, step_g / 2.0)
                    print(f"  [BINARY SEARCH] Direction reversed for Grasp Insertion! Halving step size to {step_g:.1f}mm.")
                last_dir_g = resp_g

                delta_g = step_g if resp_g == 's' else -step_g
                new_g = min(max(BOUNDS['grasp_insert_depth_mm'][0], old_g + delta_g), BOUNDS['grasp_insert_depth_mm'][1])
                self.tunables['grasp_insert_depth_mm'] = new_g
                print(f"\n  ✔ Adjusting GRASP_INSERT_DEPTH_MM: {old_g:.1f}mm -> {new_g:.1f}mm ({delta_g:+.1f}mm step)")
                if new_g in BOUNDS['grasp_insert_depth_mm']:
                    print(f"     [BOUND WARNING] Reached bound limit ({new_g:.1f}mm).")
                adjusted = True

            if adjusted:
                save_calibration_tunables(self.tunables)
            else:
                print("\n  ✔ No offset adjustments requested — settings unchanged.")

            print("-" * 60)
            cont = input("\nRun another calibration test with the new offsets? (y/n): ").strip().lower()
            if cont != 'y':
                print("\n[CALIBRATION] Calibration complete. Tuned settings persisted to vision_calibration.json.")
                break
            iteration += 1

    def cmd_run(self):
        """Fully automated vision pick & place autodrive sequence."""
        print("\n[STAGE 0] Enabling both bots and setting speed...")
        if not all(self.parallel(lambda b: b.enable())):
            print("Enable failed on one or both bots — aborting.")
            return
        self.parallel(lambda b: b.set_speed(MOVE_SPEED))

        self.current_stage_text = "RUNNING AUTODRIVE - STAGE 0: VISION LOCATING TRAY"
        print("\n[STAGE 0] Vision: locating tray & extracting 3D anchor points...")
        pts = self.capture_tray_points()
        if pts is None:
            print("Vision tray detection failed — aborting.")
            return

        b1_pre, b1_grp = pts["bot1"]["pregrasp"], pts["bot1"]["grasp"]
        b2_pre, b2_grp = pts["bot2"]["pregrasp"], pts["bot2"]["grasp"]
        u1_axis, u2_axis = pts["bot1"]["u_axis"], pts["bot2"]["u_axis"]

        self.current_stage_text = "RUNNING AUTODRIVE - STAGE 1a: PRE-GRASP"
        print("\n[STAGE 1a] Individual pre-grasp (standoff offset)...")

        def stage1a(abort_flag):
            res = [False, False]
            def m(i, bot_id, pre_xyz):
                res[i] = self._move_bot_individual(bot_id, pre_xyz, abort_flag)
            ts = [threading.Thread(target=m, args=(0, 1, b1_pre)),
                  threading.Thread(target=m, args=(1, 2, b2_pre))]
            for t in ts: t.start()
            for t in ts: t.join()
            return all(res)

        ok, aborted = self._run_watched(stage1a)
        if aborted or not ok:
            print("Individual pre-grasp failed or was aborted.")
            return

        # Compute coordinate-lock intermediate waypoints for autodrive
        b1_horiz_auto = (b1_grp[0], b1_grp[1], b1_pre[2])
        b2_horiz_auto = (b2_grp[0], b2_grp[1], b2_pre[2])

        self.current_stage_text = "RUNNING AUTODRIVE - STAGE 1b-i: HORIZONTAL INSERTION"
        print("\n[STAGE 1b-i] Coordinate-lock horizontal insertion at pre-grasp Z height...")

        def stage1b_horiz(abort_flag):
            res = [False, False]
            def m(i, bot_id, horiz_xyz):
                res[i] = self._move_bot_individual(bot_id, horiz_xyz, abort_flag)
            ts = [threading.Thread(target=m, args=(0, 1, b1_horiz_auto)),
                  threading.Thread(target=m, args=(1, 2, b2_horiz_auto))]
            for t in ts: t.start()
            for t in ts: t.join()
            return all(res)

        ok, aborted = self._run_watched(stage1b_horiz)
        if aborted or not ok:
            print("Horizontal insertion (Stage 1b-i) failed or was aborted.")
            return

        self.current_stage_text = "RUNNING AUTODRIVE - STAGE 1b-ii: Z DESCENT"
        print("\n[STAGE 1b-ii] Coordinate-lock pure Z descent to grasp level...")

        def stage1b_zdrop(abort_flag):
            res = [False, False]
            def m(i, bot_id, grp_xyz):
                res[i] = self._move_bot_individual(bot_id, grp_xyz, abort_flag)
            ts = [threading.Thread(target=m, args=(0, 1, b1_grp)),
                  threading.Thread(target=m, args=(1, 2, b2_grp))]
            for t in ts: t.start()
            for t in ts: t.join()
            return all(res)

        ok, aborted = self._run_watched(stage1b_zdrop)
        if aborted or not ok:
            print("Z descent (Stage 1b-ii) failed or was aborted.")
            return

        self.current_stage_text = "RUNNING AUTODRIVE - STAGE 2: LIFT"
        print("\n[STAGE 2] SYNCHRONIZED lift...")
        ok, aborted = self._run_watched(lambda af: self.lockstep_relative((0.0, 0.0, LIFT_MM), af))
        if aborted or not ok:
            print("Lift failed or was aborted.")
            return

        self.current_stage_text = "RUNNING AUTODRIVE - STAGE 3: HOLD"
        print(f"\n[STAGE 3] SYNCHRONIZED hold ({HOLD_SEC:.1f}s)...")
        time.sleep(HOLD_SEC)

        self.current_stage_text = "RUNNING AUTODRIVE - STAGE 4: PLACE"
        print("\n[STAGE 4] SYNCHRONIZED place...")
        ok, aborted = self._run_watched(lambda af: self.lockstep_absolute(PLACE_POSE[1], PLACE_POSE[2], af))
        if aborted or not ok:
            print("Place failed or was aborted.")
            return

        self.current_stage_text = "RUNNING AUTODRIVE - STAGE 5: RETRACT"
        print("\n[STAGE 5] Retracting clamp...")
        p1 = self.bot1.read_tcp()
        p2 = self.bot2.read_tcp()
        if p1 is not None and p2 is not None:
            retract1 = (p1[0] + u1_axis[0] * 150.0, p1[1] + u1_axis[1] * 150.0, p1[2])
            retract2 = (p2[0] + u2_axis[0] * 150.0, p2[1] + u2_axis[1] * 150.0, p2[2])
            ok, aborted = self._run_watched(lambda af: self.lockstep_absolute(retract1, retract2, af))

        self.current_stage_text = "LIVE VISION - READY"
        print("\n✔ Fully automated vision pick & place cycle complete.")


# ══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════

def print_menu():
    print("+" + "-" * 64 + "+")
    print("| " + "Vision_Control.py — Fully Autonomous Dual Dobot Nova 5".ljust(63) + "|")
    print("+" + "-" * 64 + "+")
    print("|  [Enter] Detect & lock in (with retake option)                   |")
    print("|  r       Run pre-grasp -> coord-lock grasp (after lock-in)      |")
    print("|  n       Step-by-step pre-grasp -> grasp with confirmations      |")
    print("|  cal     Interactive step-by-step offset calibration loop      |")
    print("|  run     Execute full automated vision pick & place (autodrive)|")
    print("|  exit    Quit                                                    |")
    print("+" + "-" * 64 + "+")


def main():
    print("\n" + "=" * 75)
    print("  VISION_CONTROL — FULLY AUTONOMOUS VISION-BASED DUAL DOBOT NOVA 5")
    print("=" * 75 + "\n")

    print("[STARTUP] Validating configuration bounds...")
    try:
        validate_config()
    except Exception as e:
        print(f"\n[CRITICAL CONFIG ERROR] Startup validation failed!\n{e}")
        sys.exit(1)

    print("[STARTUP] Initializing RealSense Camera Pipeline...")
    try:
        pipeline, align, intrinsics, depth_scale = start_realsense_pipeline()
    except Exception as e:
        print(f"\n[CRITICAL HARDWARE ERROR] Camera initialization failed!\n{e}")
        print("[ABORT] Vision_Control.py requires a live RealSense camera stream. Exiting.")
        sys.exit(1)

    rclpy.init()
    ctrl = VisionPickPlaceController(pipeline, align, intrinsics, depth_scale)
    ex = MultiThreadedExecutor()
    ex.add_node(ctrl)
    threading.Thread(target=ex.spin, daemon=True).start()

    print("[STARTUP] Launching Live Camera Stream & Debug Overlay...")
    viewer_thread = CameraViewerThread(pipeline, align, ctrl)
    viewer_thread.start()
    time.sleep(0.5)

    print_menu()

    try:
        while True:
            try:
                cmd = input("\n> ").strip().lower()
            except EOFError:
                break

            if cmd == "":
                pts = ctrl.cmd_lock_in()
                if pts is not None:
                    mode_cmd = input("\nChoose execution mode: 'r' = auto (pre-grasp -> grasp), 'n' = step-by-step confirmation, 'cal' = calibration loop: ").strip().lower()
                    if mode_cmd == 'r':
                        ctrl.execute_pick_sequence(pts, auto_mode=True)
                    elif mode_cmd == 'n':
                        ctrl.execute_pick_sequence(pts, auto_mode=False)
                    elif mode_cmd == 'cal':
                        ctrl.cmd_calibrate()
                    else:
                        print("Invalid selection. Points remain locked in. Type 'r', 'n', or 'cal' at the main prompt.")
            elif cmd == "r":
                pts = ctrl.locked_points if ctrl.locked_points is not None else ctrl.cmd_lock_in()
                if pts is not None:
                    ctrl.execute_pick_sequence(pts, auto_mode=True)
            elif cmd == "n":
                pts = ctrl.locked_points if ctrl.locked_points is not None else ctrl.cmd_lock_in()
                if pts is not None:
                    ctrl.execute_pick_sequence(pts, auto_mode=False)
            elif cmd == "cal":
                ctrl.cmd_calibrate()
            elif cmd == "run":
                ctrl.cmd_run()
            elif cmd in ("exit", "quit"):
                break
            else:
                print(f"Unknown command: '{cmd}'")
                print_menu()
    finally:
        viewer_thread.stop()
        viewer_thread.join(timeout=1.0)
        cv2.destroyAllWindows()
        ex.shutdown()
        ctrl.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        pipeline.stop()
        print("\n[INFO] Cleanup completed. Terminated.")


if __name__ == "__main__":
    main()