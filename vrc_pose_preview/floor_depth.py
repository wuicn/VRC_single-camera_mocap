"""用一次已知长度的地面迈步，校准单摄像头在站位附近的前后距离。"""

import math
from statistics import median
from typing import NamedTuple


REFERENCE_STEP_M = 0.30


def motion_weight(change, quiet, moving):
    fraction = max(0.0, min(1.0, (change - quiet) / (moving - quiet)))
    return fraction * fraction * (3 - 2 * fraction)


class FootMotion(NamedTuple):
    left: float
    right: float
    contact: float

    @property
    def gap(self):
        return self.left - self.right


class FloorDepth:
    def __init__(self):
        self.reference = None
        self.step_gap = None
        self.deadline = None
        self.samples = []
        self.message = ""
        self.last_offsets = None

    def set_stance(self, views, image_height):
        """每帧依次含左、右脚的踝、跟、尖。用并排站姿估计地面的左右方向。"""
        self.message = "For floor depth: C with both shoes fully in view"
        if not views or image_height <= 0.05:
            return
        reference = []
        for joint in zip(*views):
            visible = [p for p in joint if p is not None]
            reference.append(tuple(map(median, zip(*visible))) if visible else None)
        slopes = [(ly - ry) / (lx - rx) for (lx, ly), (rx, ry) in zip(reference[:2], reference[3:5])
                  if lx - rx > 0.025]
        if not slopes or abs(median(slopes)) > 0.5:
            return
        self.slope = median(slopes)
        self.reference = reference
        self.height = image_height
        gaps = []
        for view in views:
            left, right, _ = self.image_motion(view)
            gaps.append(abs(left - right))
        self.noise = max(0.010 * image_height, 3 * median(gaps))
        self.message = "D: calibrate a 30cm forward step"

    def image_motion(self, view):
        shifts = [None if p is None or ref is None else (p[1] - ref[1]) - self.slope * (p[0] - ref[0])
                  for p, ref in zip(view, self.reference)]
        # 始终以踝和脚跟为尺。鞋尖可见时用来核对脚的形状，靠近画面下缘时仍可迈步。
        left, right = (shifts[0] + shifts[1]) / 2, (shifts[3] + shifts[4]) / 2
        shape_error = max(abs(s - m) - 0.20 * abs(m)
                          for s, m in zip(shifts, (left,) * 3 + (right,) * 3) if s is not None)
        return left, right, shape_error

    def observe(self, view, height_gap_change):
        if self.reference is None or view is None:
            return None
        left, right, shape_error = self.image_motion(view)
        # 抬脚也会改变画面高度。足部明显离地或只翘脚尖时，退回人体模型的 Z。
        contact = (1 - motion_weight(abs(height_gap_change), 0.025, 0.065)) * (
            1 - motion_weight(shape_error / self.height, 0.014, 0.045)
        )
        return FootMotion(left, right, contact)

    def start(self, stamp, delay_ms):
        self.samples.clear()
        if self.reference is None:
            self.message = "Press C with both shoes fully visible first"
            return
        self.deadline = stamp + delay_ms

    def sample_step(self, stamp, motion, sample_ms):
        if self.deadline is None:
            return
        remaining = self.deadline - stamp
        if remaining <= sample_ms and motion is not None and motion.contact >= 0.6:
            self.samples.append((stamp, motion))
        if remaining > 0:
            self.message = f"Left foot 30cm forward, right on mark: {math.ceil(remaining / 1000)}s"
            return
        self.deadline = None
        recent = [(t, m) for t, m in self.samples if stamp - t <= sample_ms]
        self.samples.clear()
        self.message = "D: retry with both feet flat and still"
        if len(recent) < 3 or stamp - recent[-1][0] > 150 or recent[-1][0] - recent[0][0] < 350:
            return
        gaps = [m.gap for _, m in recent]
        gap = median(gaps)
        third = max(1, len(gaps) // 3)
        if (gap < max(2.5 * self.noise, 0.025 * self.height)
                or abs(median(m.right for _, m in recent)) > 0.5 * gap
                or median(abs(g - gap) for g in gaps) > 0.10 * gap
                or abs(median(gaps[:third]) - median(gaps[-third:])) > 0.25 * gap):
            self.message = "D: retry, left forward 30cm, right on its C mark"
            return
        self.step_gap = gap
        self.last_offsets = None
        self.message = "Floor depth ready"

    def offsets(self, motion, model_gap_m, stamp, hold_ms):
        """返回两脚各自补到 OSC 目标上的 Z（米），静止的支撑脚优先保留原位置。"""
        if self.step_gap is None:
            return 0.0, 0.0
        if motion is None:
            if self.last_offsets is None:
                return 0.0, 0.0
            seen, left, right = self.last_offsets
            fade = max(0.0, 1 - (stamp - seen) / hold_ms)
            return left * fade, right * fade

        left_move = max(0.0, abs(motion.left) - self.noise)
        right_move = max(0.0, abs(motion.right) - self.noise)
        total = left_move + right_move
        left = right = 0.0
        if total > 0:
            # 用校准步长在原站位附近做线性换算。过大的外推逐渐交回原模型。
            steps = motion.gap / self.step_gap
            trust = motion.contact * motion_weight(abs(motion.gap), self.noise, 2 * self.noise)
            trust *= 1 - motion_weight(abs(steps), 1.8, 2.5)
            error = trust * (REFERENCE_STEP_M * steps - model_gap_m)
            left, right = error * left_move / total, -error * right_move / total
        self.last_offsets = stamp, left, right
        return left, right
