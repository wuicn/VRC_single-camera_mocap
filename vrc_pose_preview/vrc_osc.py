"""将摄像头估计的三维姿态发送到本机 VRChat。"""

import math
from statistics import median
import struct
from typing import NamedTuple


DESTINATION = ("127.0.0.1", 9000)
ZERO_ROTATION = (0.0, 0.0, 0.0)
ALIGN_DELAY_MS = 5000
STANCE_SAMPLE_MS = 1000
DEPTH_STEP_CM = 2
HEAD_FRAME_MARGIN = 0.03
TRACKER_HOLD_MS = 250
REACQUIRE_MS = 800
SMOOTHING_MS = 85
TRACKER_IDS = (1, 2, 3)  # 腰、左踝、右踝。
FOOT_LANDMARKS = {2: (29, 31), 3: (30, 32)}
TURN_DEGREES_PER_SECOND = 180
FOOT_NEUTRAL_DEGREES = 4
HIP_NEUTRAL_DEGREES = 1


def osc_string(value):
    """将 OSC 字符串补齐到 4 字节的倍数。"""
    value = value.encode("ascii") + b"\0"
    return value + b"\0" * (-len(value) % 4)


def tracker_packet(tracker, field, xyz):
    address = osc_string(f"/tracking/trackers/{tracker}/{field}")
    return address + osc_string(",fff") + struct.pack(">fff", *xyz)


def vr_position(landmark):
    # 正对镜头时，画面右方是身体左方。统一到玩家的右、上、前方向。
    return -landmark.x, -landmark.y, -landmark.z


def midpoint(first, second):
    return tuple((a + b) / 2 for a, b in zip(first, second))


def landmark_visible(mark, minimum_visibility, margin=0.0):
    return (
        mark.visibility is not None and mark.visibility >= minimum_visibility
        and margin <= mark.x < 1 - margin and margin <= mark.y < 1 - margin
    )


def tracker_positions(result, visible_points, aligning):
    if not result.pose_world_landmarks or not result.pose_landmarks:
        return {}

    image = result.pose_landmarks[0]
    world = result.pose_world_landmarks[0]
    positions = {}
    # 贴着画面边缘的耳点容易在头显出画时跳变。校准允许一只耳朵可见，运动时可用肩部估计。
    ears_visible = sum(landmark_visible(image[index], 0.35, HEAD_FRAME_MARGIN) for index in (7, 8))
    if ears_visible >= (1 if aligning else 2):
        positions["head"] = midpoint(vr_position(world[7]), vr_position(world[8]))
    if all(landmark_visible(image[index], 0.45) for index in (11, 12)):
        positions["shoulders"] = midpoint(vr_position(world[11]), vr_position(world[12]))
    if visible_points["Hips"] is not None:
        positions[1] = midpoint(vr_position(world[23]), vr_position(world[24]))
    if visible_points["Left ankle"] is not None:
        positions[2] = vr_position(world[27])
    if visible_points["Right ankle"] is not None:
        positions[3] = vr_position(world[28])
    return {key: xyz for key, xyz in positions.items() if all(map(math.isfinite, xyz))}


class FootObservation(NamedTuple):
    pitch: float
    yaw: float | None
    image_drop: float
    length: float


def foot_angles(result):
    """由脚跟到前脚掌估计俯仰和水平转向。脚尖接近竖直时水平转向不可辨。"""
    if not result.pose_landmarks or not result.pose_world_landmarks:
        return {}
    image = result.pose_landmarks[0]
    world = result.pose_world_landmarks[0]
    angles = {}
    for tracker, (heel, forefoot) in FOOT_LANDMARKS.items():
        if not all(landmark_visible(image[index], 0.55) for index in (heel, forefoot)):
            continue
        toe, back = vr_position(world[forefoot]), vr_position(world[heel])
        dx, dy, dz = (a - b for a, b in zip(toe, back))
        horizontal = math.hypot(dx, dz)
        length = math.hypot(horizontal, dy)
        if 0.04 <= length <= 0.35:
            pitch = math.degrees(math.atan2(-dy, horizontal))
            yaw = math.degrees(math.atan2(dx, dz)) if horizontal >= 0.60 * length else None
            angles[tracker] = FootObservation(pitch, yaw, image[forefoot].y - image[heel].y, length)
    return angles


def neutral_foot_angles(frames):
    neutral = {}
    for tracker in FOOT_LANDMARKS:
        samples = [frame[tracker] for frame in frames if tracker in frame and frame[tracker].yaw is not None]
        if samples:
            # 先展开角度，避免把 179° 和 -179° 的中点算成 0°。
            first = samples[0].yaw
            yaw = first + median(math.remainder(sample.yaw - first, 360) for sample in samples)
            neutral[tracker] = FootObservation(
                median(s.pitch for s in samples), math.remainder(yaw, 360),
                median(s.image_drop for s in samples), median(s.length for s in samples),
            )
    return neutral


def follow_angle(previous, angle, neutral, alpha, max_turn, deadband):
    if angle is None:
        return previous
    delta = math.remainder(angle - neutral, 360)
    target = math.copysign(max(0.0, abs(delta) - deadband), delta)
    turn = alpha * math.remainder(target - previous, 360)
    return math.remainder(previous + max(-max_turn, min(max_turn, turn)), 360)


def projected_ankle_span(result, positions):
    """用当前两髋的投影换算画面里的左右踝间距，单位与模型坐标一致。"""
    if not {1, 2, 3}.issubset(positions):
        return None
    image, world = result.pose_landmarks[0], result.pose_world_landmarks[0]
    image_hip_span = image[23].x - image[24].x  # 正对镜头时，左髋在画面右侧。
    model_hip_span = world[23].x - world[24].x
    if image_hip_span < 0.025 or model_hip_span < 0.10:
        return None
    return (image[27].x - image[28].x) * model_hip_span / image_hip_span


def observed_median(values, default=None):
    valid = [value for value in values if value is not None]
    return median(valid) if valid else default


def component_medians(samples):
    return tuple(median(column) for column in zip(*samples))


class StandingFeet(NamedTuple):
    height_gap: float
    image_gap: float
    height: float
    image_height: float
    ankle_span: float

    @classmethod
    def measure(cls, head, left, right, image):
        center = midpoint(left, right)
        visible_ears = [ear.y for ear in (image[7], image[8]) if landmark_visible(ear, 0.35, HEAD_FRAME_MARGIN)]
        ears_y = sum(visible_ears) / len(visible_ears)
        ankles_y = (image[27].y + image[28].y) / 2
        return cls(
            height_gap=left[1] - right[1],
            image_gap=image[27].y - image[28].y,
            height=head[1] - center[1],
            image_height=ankles_y - ears_y,
            ankle_span=right[0] - left[0],
        )

    def movement_weight(self, left, right, image):
        # 脚从地面抬起，或一脚向镜头迈步时，两踝在画面或三维里的高差会改变。
        if self.image_height <= 0.05:
            return 1.0
        image_change = abs(image[27].y - image[28].y - self.image_gap) / self.image_height
        height_change = abs(left[1] - right[1] - self.height_gap) / self.height
        # 以站姿头踝距离为尺度，约 2% 内视为站姿波动，8% 时使用完整观测。
        weight = max(0.0, min(1.0, (max(image_change, height_change) - 0.02) / 0.06))
        return weight * weight * (3 - 2 * weight)

    def lateral_adjustment(self, span, projected, neutral_projected, movement):
        if projected is None or neutral_projected is None or movement >= 1:
            return 0.0
        change = projected - neutral_projected
        fraction = abs(change) / self.height
        # 用站立时头到脚踝的高度作尺度。画面脚距变化很小时减弱抖动，跨步时退出修正。
        visible_change = change * min(1.0, fraction / 0.02)
        near_stance = max(0.0, 1.0 - fraction / 0.09)
        target = self.ankle_span + visible_change
        return (span - target) * (1 - movement) * near_stance / 2

    def supported_pitch(self, foot, neutral):
        """用鞋尖相对脚跟的画面高度变化交叉核对俯仰，减轻支撑脚翘起。"""
        if self.image_height <= 0.05:
            return foot.pitch
        drop_change = (foot.image_drop - neutral.image_drop) * self.height / self.image_height
        sine = math.sin(math.radians(neutral.pitch)) + drop_change / neutral.length
        image_delta = math.degrees(math.asin(max(-1, min(1, sine)))) - neutral.pitch
        delta = foot.pitch - neutral.pitch
        # 摄像头有透视误差，为三维估计保留 8° 余量。
        limit = 8.0 + max(0.0, math.copysign(1.0, delta) * image_delta)
        return neutral.pitch + math.copysign(min(abs(delta), limit), delta)


def pelvis_roll(world):
    """由左右髋的连线估计骨盆绕玩家前方轴的倾角，单位为度。"""
    left, right = vr_position(world[23]), vr_position(world[24])
    dx, dy, dz = (r - l for l, r in zip(left, right))
    horizontal = math.hypot(dx, dz)
    if horizontal < 0.08:
        return None
    # 侧身时，两髋的高度差主要反映前后倾，只取朝玩家左右方向的分量。
    return math.degrees(math.atan2(dy * (dx / horizontal), horizontal))


def torso_angles(positions):
    hips = positions.get(1)
    shoulders = positions.get("shoulders")
    if hips is None or shoulders is None:
        return None, None
    upward, forward = shoulders[1] - hips[1], shoulders[2] - hips[2]
    sagittal_length = math.hypot(upward, forward)
    if sagittal_length < 0.12:
        return None, None
    pitch = math.atan2(forward, upward)
    lean = math.atan2(hips[0] - shoulders[0], sagittal_length)
    return pitch, lean


def rotate_neck_offset(vector, pitch, lean):
    x, y, z = vector
    cos_pitch, sin_pitch = math.cos(pitch), math.sin(pitch)
    cos_lean, sin_lean = math.cos(lean), math.sin(lean)
    pitched_y = y * cos_pitch - z * sin_pitch
    return (
        x * cos_lean - pitched_y * sin_lean,
        x * sin_lean + pitched_y * cos_lean,
        y * sin_pitch + z * cos_pitch,
    )


class StanceSample(NamedTuple):
    timestamp_ms: int
    feet: StandingFeet
    angles: dict[int, FootObservation]
    hip_roll: float | None
    projected_span: float | None
    depths: tuple[float, float, float]  # 腰、左踝、右踝分别相对头部的前后距离。
    neck_offset: tuple[float, float, float]
    pitch: float
    lean: float


class LiveTrackers:
    def __init__(self, sender, destination=DESTINATION, height_cm=None):
        self.sender = sender
        self.destination = destination
        self.height_m = height_cm / 100 if height_cm is not None else None
        self.align_at = None
        self.anchor = None
        self.neck_offset = None
        self.neutral_pitch = None
        self.neutral_torso_lean = None
        self.neutral_hip_roll = 0.0
        self.neutral_projected_span = None
        self.neutral_feet = {}
        self.neutral_depths = {}
        self.depth_trim_cm = 0
        self.stance_samples = []
        self.standing_feet = None
        self.last_foot_adjustments = None
        self.scale = 1.0
        self.smoothed = {}
        self.last_frame_ms = None

    def align(self, timestamp_ms):
        self.align_at = timestamp_ms + ALIGN_DELAY_MS
        self.anchor = None
        self.neutral_feet.clear()
        self.neutral_depths.clear()
        self.depth_trim_cm = 0
        self.stance_samples.clear()
        self.standing_feet = None
        self.last_foot_adjustments = None
        self.smoothed.clear()
        self.last_frame_ms = None

    def handle_key(self, key, timestamp_ms):
        if key in (ord("c"), ord("C")):
            self.align(timestamp_ms)
        elif key in (ord("f"), ord("F")):
            self.depth_trim_cm += DEPTH_STEP_CM
        elif key in (ord("b"), ord("B")):
            self.depth_trim_cm -= DEPTH_STEP_CM
        elif key == ord("0"):
            self.depth_trim_cm = 0

    def send(self, tracker, field, xyz):
        self.sender.sendto(tracker_packet(tracker, field, xyz), self.destination)

    def foot_adjustments(self, positions, image, projected_span, timestamp_ms):
        """左右脚各分担一半间距修正，保留双脚中点。"""
        left, right = positions.get(2), positions.get(3)
        stance = self.standing_feet
        if left is not None and right is not None:
            weight = stance.movement_weight(left, right, image)
            lateral = stance.lateral_adjustment(
                right[0] - left[0], projected_span, self.neutral_projected_span, weight
            )
            neutral_gap = self.neutral_depths[2] - self.neutral_depths[3]
            depth_change = left[2] - right[2] - neutral_gap
            # 并排着地时减弱 80% 的深度差变化，修正量由左右脚各分一半。
            adjustment = 0.8 * (1 - weight) * depth_change / 2
            self.last_foot_adjustments = timestamp_ms, lateral, adjustment
            return lateral, adjustment, weight < 0.5
        lateral = adjustment = 0.0
        if self.last_foot_adjustments is not None:
            stamp, last_lateral, last_depth = self.last_foot_adjustments
            fade = max(0.0, 1 - (timestamp_ms - stamp) / TRACKER_HOLD_MS)
            lateral, adjustment = last_lateral * fade, last_depth * fade
        return lateral, adjustment, False

    def update(self, result, visible_points, timestamp_ms):
        if self.align_at is None and self.anchor is None:
            return "OSC: Press C to align"
        countdown = None
        if self.align_at is not None and timestamp_ms < self.align_at:
            remaining_ms = self.align_at - timestamp_ms
            countdown = f"OSC: Face camera in {math.ceil(remaining_ms / 1000)}s"
            if remaining_ms > STANCE_SAMPLE_MS:
                return countdown

        aligning = self.align_at is not None
        positions = tracker_positions(result, visible_points, aligning=aligning)
        image = result.pose_landmarks[0] if result.pose_landmarks else []
        angles = foot_angles(result)
        pitch, torso_lean = torso_angles(positions)
        hip_roll = pelvis_roll(result.pose_world_landmarks[0]) if 1 in positions else None
        projected_span = projected_ankle_span(result, positions)
        head = positions.get("head")
        if aligning:
            if head is None:
                return countdown or "OSC: Step back until the headset and both feet are in view"
            if pitch is None or not {2, 3}.issubset(positions):
                return countdown or "OSC: Keep head, shoulders and feet in view"
            left, right = positions[2], positions[3]
            stance = StandingFeet.measure(head, left, right, image)
            if stance.height <= 0.35:
                return countdown or "OSC: Stand upright with both feet on the floor"
            self.stance_samples.append(StanceSample(
                timestamp_ms=timestamp_ms, feet=stance, angles=angles,
                hip_roll=hip_roll, projected_span=projected_span,
                depths=tuple(positions[tracker][2] - head[2] for tracker in TRACKER_IDS),
                neck_offset=tuple(a - b for a, b in zip(head, positions["shoulders"])),
                pitch=pitch, lean=torso_lean,
            ))
            if countdown is not None:
                return countdown
            recent = [s for s in self.stance_samples if timestamp_ms - s.timestamp_ms <= STANCE_SAMPLE_MS]
            self.standing_feet = StandingFeet(*component_medians(s.feet for s in recent))
            self.neutral_feet = neutral_foot_angles([s.angles for s in recent])
            self.neutral_hip_roll = observed_median((s.hip_roll for s in recent), 0.0)
            self.neutral_projected_span = observed_median(s.projected_span for s in recent)
            self.neutral_depths = dict(zip(TRACKER_IDS, component_medians(s.depths for s in recent)))
            self.neck_offset = component_medians(s.neck_offset for s in recent)
            self.neutral_pitch = median(s.pitch for s in recent)
            self.neutral_torso_lean = median(s.lean for s in recent)
            self.stance_samples.clear()
            if self.height_m is not None:
                # 双耳中点到脚踝的站立距离估为全身高度的 90%。
                self.scale = self.height_m * 0.9 / self.standing_feet.height
            floor_y = min(left[1], right[1]) - 0.05 / self.scale
            self.anchor = (self.scale * head[0], self.scale * (head[1] - floor_y), self.scale * head[2])
            self.align_at = None
            self.send("head", "rotation", ZERO_ROTATION)

        pitch_delta = None if pitch is None else math.remainder(pitch - self.neutral_pitch, math.tau)
        estimated_head = head is None and pitch_delta is not None
        if estimated_head:
            # 头显挡住耳部时，以双肩和站姿校准得到的颈部偏移补出头部参考。
            offset = rotate_neck_offset(self.neck_offset, pitch_delta, torso_lean - self.neutral_torso_lean)
            head = tuple(a + b for a, b in zip(positions["shoulders"], offset))

        previous_frame_ms = self.last_frame_ms
        elapsed_ms = 0 if previous_frame_ms is None else timestamp_ms - previous_frame_ms
        alpha = 1.0 if previous_frame_ms is None else 1 - math.exp(-elapsed_ms / SMOOTHING_MS)
        max_turn = elapsed_ms * TURN_DEGREES_PER_SECOND / 1000
        self.last_frame_ms = timestamp_ms
        lateral_adjustment, depth_adjustment, feet_level = self.foot_adjustments(
            positions, image, projected_span, timestamp_ms
        )
        current = {}
        live_count = 0
        for tracker in TRACKER_IDS:
            previous = self.smoothed.get(tracker)
            if previous is not None and timestamp_ms - previous[2] >= REACQUIRE_MS:
                del self.smoothed[tracker]
                previous = None
            position = positions.get(tracker)
            if head is None or position is None:
                if previous is not None and timestamp_ms - previous[2] < TRACKER_HOLD_MS:
                    current[tracker] = previous
                continue

            x, y, z = position
            if tracker in FOOT_LANDMARKS:
                side = 1 if tracker == 2 else -1
                x += side * lateral_adjustment
                z -= side * depth_adjustment
            # VRChat 会把锚点放在头骨位置。发送前先对相对头部的偏移做平滑。
            depth = 0.0 if aligning else z - head[2] - self.neutral_depths[tracker]
            target = (
                self.anchor[0] + self.scale * (x - head[0]),
                self.anchor[1] + self.scale * (y - head[1]),
                self.anchor[2] + self.scale * depth,
            )
            old_position, old_rotation, _ = previous or (target, ZERO_ROTATION, timestamp_ms)
            blend = alpha
            if previous is not None and timestamp_ms - previous[2] >= TRACKER_HOLD_MS:
                # 低帧率但连续可见时直接采用新坐标，只在确实漏过观测时减缓首帧位移。
                blend = 1.0 if previous[2] == previous_frame_ms else min(alpha, 0.45)
            xyz = tuple(a + blend * (b - a) for a, b in zip(old_position, target))
            rotation = old_rotation
            if tracker == 1:
                waist_pitch = old_rotation[0]
                if pitch_delta is not None:
                    target_pitch = max(-55.0, min(85.0, math.degrees(pitch_delta)))
                    waist_pitch += blend * (target_pitch - waist_pitch)
                roll = follow_angle(
                    old_rotation[2], hip_roll, self.neutral_hip_roll, blend, max_turn, HIP_NEUTRAL_DEGREES
                )
                rotation = (waist_pitch, 0.0, roll)
            elif tracker in angles:
                foot = angles[tracker]
                if feet_level and foot.yaw is not None and tracker not in self.neutral_feet:
                    self.neutral_feet[tracker] = foot
                if tracker in self.neutral_feet:
                    neutral = self.neutral_feet[tracker]
                    foot_pitch = self.standing_feet.supported_pitch(foot, neutral)
                    rotation = (
                        follow_angle(old_rotation[0], foot_pitch, neutral.pitch, blend, max_turn, FOOT_NEUTRAL_DEGREES),
                        follow_angle(old_rotation[1], foot.yaw, neutral.yaw, blend, max_turn, FOOT_NEUTRAL_DEGREES),
                        0.0,
                    )
            sample = (xyz, rotation, timestamp_ms)
            self.smoothed[tracker] = sample
            current[tracker] = sample
            live_count += 1
        if not current:
            return "OSC: Waiting for visible head and trackers"

        self.send("head", "position", self.anchor)
        for tracker, (xyz, rotation, _) in current.items():
            # 微调量使用真实厘米。移动头部锚点会被游戏的逐帧对齐抵消。
            self.send(tracker, "position", (xyz[0], xyz[1], xyz[2] + self.depth_trim_cm / 100))
            self.send(tracker, "rotation", rotation)
        status = f"OSC: Sending {len(current)}/3"
        if live_count < len(current):
            status += f" | Held {len(current) - live_count}"
        if estimated_head:
            status += " | Head est."
        return status
