"""将摄像头估计的三维姿态发送到本机 VRChat。"""

import math
from statistics import median
import struct
from typing import NamedTuple

from floor_depth import FloorDepth, motion_weight


DESTINATION = ("127.0.0.1", 9000)
ZERO_VECTOR = (0.0, 0.0, 0.0)
ZERO_ROTATION = ZERO_VECTOR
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
STANDING_DAMPING = 0.92  # 站姿仍保留少量三维变化，尤其是正对镜头的小幅前后动作。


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
    sole_vector: tuple[float, float] | None = None  # 以画面肩踝距离为单位的鞋跟到鞋尖向量。


def foot_angles(result, projection=None):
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
            drop = image[forefoot].y - image[heel].y
            sole_vector = None
            if projection is not None:
                run = image[forefoot].x - image[heel].x
                sole_vector = (run / projection.height, drop / projection.height)
            angles[tracker] = FootObservation(pitch, yaw, drop, length, sole_vector)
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
                component_medians(s.sole_vector for s in samples if s.sole_vector is not None) or None,
            )
    return neutral


def follow_angle(previous, angle, neutral, alpha, max_turn, deadband, gain=1.0):
    if angle is None:
        return previous
    delta = math.remainder(angle - neutral, 360)
    target = gain * math.copysign(max(0.0, abs(delta) - deadband), delta)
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


def floor_view(image):
    indices = (27, 29, 31, 28, 30, 32)  # 左、右脚的踝、跟、尖。
    if not image or not all(landmark_visible(image[i], 0.55) for i in (27, 29, 28, 30)):
        return None
    return tuple((image[i].x, image[i].y) if landmark_visible(image[i], 0.55) else None for i in indices)


class StandingProjection(NamedTuple):
    height: float
    hip_angle: float
    upper_x: float
    lower_x: float
    torso_fraction: float
    neck_x: float | None
    neck_y: float | None
    shoulder_ratio: float

    @classmethod
    def measure(cls, image, positions, projected_span, world):
        if projected_span is None or "shoulders" not in positions:
            return None
        # 侧身时正面投影不再能用来确认站直。允许双耳出画，肩、髋和两踝仍须可见。
        across = world[23].x - world[24].x
        if abs(world[23].z - world[24].z) > 0.75 * across:
            return None

        def center(left, right):
            return (image[left].x + image[right].x) / 2, (image[left].y + image[right].y) / 2

        sx, sy = center(11, 12)
        hx, hy = center(23, 24)
        fx, fy = center(27, 28)
        height = fy - sy
        if height <= 0.10:
            return None
        neck_x = neck_y = None
        if all(landmark_visible(image[i], 0.35, HEAD_FRAME_MARGIN) for i in (7, 8)):
            ex, ey = center(7, 8)
            neck_x, neck_y = (ex - sx) / height, (ey - sy) / height
        hip_angle = math.degrees(math.atan2(image[23].y - image[24].y, image[23].x - image[24].x))
        shoulder_ratio = (image[11].x - image[12].x) / (image[23].x - image[24].x)
        return cls(height, hip_angle, (sx - hx) / height, (hx - fx) / height, (hy - sy) / height,
                   neck_x, neck_y, shoulder_ratio)

    def bow_evidence(self, neutral, pitch_delta):
        # 躯干投影缩短，且肩宽相对髋宽按估计的前倾/后仰方向变化时，恢复前后位移。
        if neutral.shoulder_ratio <= 0 or self.shoulder_ratio <= 0:
            return 0.0
        widening = (self.shoulder_ratio / neutral.shoulder_ratio - 1) * math.copysign(1.0, pitch_delta)
        return (motion_weight(abs(math.degrees(pitch_delta)), 7, 18)
                * motion_weight(neutral.torso_fraction - self.torso_fraction, 0.006, 0.025)
                * motion_weight(widening, 0.02, 0.08))

    def movement(self, neutral):
        # 相对位置除以当帧肩踝高度，同一站姿站近一点或移到画面一侧也能比较。
        # 抬高一侧胯骨可单独改变腰的旋转，站姿判断使用肩、腰、双踝中点和可见的头。
        changes = [abs(self.upper_x - neutral.upper_x), abs(self.lower_x - neutral.lower_x),
                   abs(self.torso_fraction - neutral.torso_fraction)]
        if self.neck_x is not None and neutral.neck_x is not None:
            changes.extend((abs(self.neck_x - neutral.neck_x), abs(self.neck_y - neutral.neck_y)))
        return motion_weight(max(changes), 0.018, 0.060)

    def supported_roll(self, neutral, delta, damping):
        # 画面里髋线几乎水平时，限制三维模型单独估出来的骨盆倾斜。
        visible = math.copysign(1.0, delta) * (self.hip_angle - neutral.hip_angle)
        excess = max(0.0, abs(delta) - (1.5 + max(0.0, visible)))
        return delta - damping * math.copysign(excess, delta)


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
        return motion_weight(max(image_change, height_change), 0.02, 0.08)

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
    offsets: dict[int, tuple[float, float, float]]  # 三个点分别相对头部的站姿位置。
    projection: StandingProjection | None
    neck_offset: tuple[float, float, float]
    pitch: float
    lean: float
    floor_view: tuple | None


class StanceCorrection(NamedTuple):
    foot_adjustment: tuple[float, float, float] = ZERO_VECTOR  # 加到左脚、从右脚减去的间距修正。
    waist_bias: tuple[float, float, float] = ZERO_VECTOR
    foot_bias: tuple[float, float, float] = ZERO_VECTOR  # 两脚共有的偏移，不改变脚距。
    damping: float = 0.0

    def faded(self, fraction):
        def scaled(vector):
            return tuple(v * fraction for v in vector)

        return StanceCorrection(scaled(self.foot_adjustment), scaled(self.waist_bias),
                                scaled(self.foot_bias), self.damping * fraction)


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
        self.neutral_offsets = {}
        self.neutral_projection = None
        self.depth_trim_cm = 0
        self.stance_samples = []
        self.standing_feet = None
        self.last_stance_correction = None
        self.last_standing_bias = None
        self.scale = 1.0
        self.smoothed = {}
        self.last_frame_ms = None
        self.floor_depth = FloorDepth()

    def align(self, timestamp_ms):
        self.align_at = timestamp_ms + ALIGN_DELAY_MS
        self.anchor = None
        self.neutral_feet.clear()
        self.neutral_offsets.clear()
        self.neutral_projection = None
        self.depth_trim_cm = 0
        self.stance_samples.clear()
        self.standing_feet = None
        self.last_stance_correction = None
        self.last_standing_bias = None
        self.smoothed.clear()
        self.last_frame_ms = None
        self.floor_depth = FloorDepth()

    def handle_key(self, key, timestamp_ms):
        if key in (ord("c"), ord("C")):
            self.align(timestamp_ms)
        elif key in (ord("d"), ord("D")):
            self.floor_depth.start(timestamp_ms, ALIGN_DELAY_MS)
        elif key in (ord("f"), ord("F")):
            self.depth_trim_cm += DEPTH_STEP_CM
        elif key in (ord("b"), ord("B")):
            self.depth_trim_cm -= DEPTH_STEP_CM
        elif key == ord("0"):
            self.depth_trim_cm = 0

    def send(self, tracker, field, xyz):
        self.sender.sendto(tracker_packet(tracker, field, xyz), self.destination)

    def standing_bias(self, hips, feet, head, observed_head, damping, timestamp_ms):
        neutral_feet = midpoint(self.neutral_offsets[2], self.neutral_offsets[3])
        measured = (
            tuple(a - b - c for a, b, c in zip(hips, head, self.neutral_offsets[1])),
            tuple(a - b - c for a, b, c in zip(feet, head, neutral_feet)),
        )
        # 一只脚刚离地时，刚才测到的共同偏差仍然存在。逐渐放开，避免起步时腰和支撑脚一起跳。
        previous = (ZERO_VECTOR, ZERO_VECTOR)
        carry = 0.0
        if self.last_standing_bias is not None:
            stamp, source, last = self.last_standing_bias
            if source == observed_head:
                previous = last
                carry = (STANDING_DAMPING - damping) * (1 - motion_weight(timestamp_ms - stamp, 600, 1800))
        if damping >= 0.90 * STANDING_DAMPING:
            self.last_standing_bias = timestamp_ms, observed_head, measured
        return tuple(tuple(damping * v + carry * p for v, p in zip(now, old))
                     for now, old in zip(measured, previous))

    def stance_correction(self, positions, image, projected_span, projection, head, pitch_delta, timestamp_ms):
        """计算两脚间距的误差，以及站直时三个点相对头部的共同漂移。"""
        left, right = positions.get(2), positions.get(3)
        stance = self.standing_feet
        if left is not None and right is not None and head is not None:
            weight = stance.movement_weight(left, right, image)
            lateral = stance.lateral_adjustment(
                right[0] - left[0], projected_span, self.neutral_projected_span, weight
            )
            left_z, right_z = self.neutral_offsets[2][2], self.neutral_offsets[3][2]
            neutral_gap = left_z - right_z
            depth_change = left[2] - right[2] - neutral_gap
            # 并排着地时减弱 80% 的深度差变化，修正量由左右脚各分一半。
            adjustment = 0.8 * (1 - weight) * depth_change / 2
            damping = 0.0
            waist_bias = foot_bias = ZERO_VECTOR
            if projection is not None and self.neutral_projection is not None and pitch_delta is not None:
                # 明显前倾时也放行，防止正面镜头下沿深度方向的弯腰被误判为站直。
                bow = motion_weight(abs(math.degrees(pitch_delta)), 14.0, 30.0)
                motion = max(weight, projection.movement(self.neutral_projection), bow)
                damping = STANDING_DAMPING * (1 - motion)
                waist_bias, foot_bias = self.standing_bias(
                    positions[1], midpoint(left, right), head, "head" in positions, damping, timestamp_ms
                )
                waist_z = positions[1][2] - head[2] - self.neutral_offsets[1][2]
                if waist_z * pitch_delta < 0:
                    restore_z = waist_z * damping * projection.bow_evidence(self.neutral_projection, pitch_delta)
                    waist_bias = (*waist_bias[:2], waist_bias[2] - restore_z)
                    foot_bias = (*foot_bias[:2], foot_bias[2] - restore_z)
            else:
                self.last_standing_bias = None
            height_error = (left[1] - right[1]) - (self.neutral_offsets[2][1] - self.neutral_offsets[3][1])
            correction = StanceCorrection((lateral, -damping * height_error / 2, -adjustment),
                                          waist_bias, foot_bias, damping)
            self.last_stance_correction = timestamp_ms, correction
            return correction, weight < 0.5
        if self.last_stance_correction is not None:
            stamp, last = self.last_stance_correction
            fade = max(0.0, 1 - (timestamp_ms - stamp) / TRACKER_HOLD_MS)
            if fade == 0.0:
                self.last_standing_bias = None
            return last.faded(fade), False
        return StanceCorrection(), False

    def tracker_target(self, tracker, position, head, correction, aligning):
        neutral = self.neutral_offsets[tracker]
        deviation = tuple(a - b - c for a, b, c in zip(position, head, neutral))
        rest_x = 0.0
        bias = correction.waist_bias
        if tracker in FOOT_LANDMARKS:
            side = 1 if tracker == 2 else -1
            rest_x = -side * self.standing_feet.ankle_span / 2
            bias = correction.foot_bias
            deviation = tuple(d + side * a for d, a in zip(deviation, correction.foot_adjustment))
        if self.neutral_projection is None:
            rest_x = neutral[0]
        # C 对准这一帧使用最后一秒的站姿中位数；三点的初始深度都在头部平面上。
        offset = (rest_x, neutral[1], 0.0)
        if not aligning:
            offset = tuple(r + d - b for r, d, b in zip(offset, deviation, bias))
        return tuple(a + self.scale * b for a, b in zip(self.anchor, offset))

    def floor_offsets(self, image, positions, projection, correction, timestamp_ms):
        floor = self.floor_depth
        if floor.deadline is None and floor.step_gap is None:
            return 0.0, 0.0
        motion = None
        gap_m = 0.0
        if projection is not None:
            left, right = positions[2], positions[3]
            height_change = (left[1] - right[1] - self.standing_feet.height_gap) / self.standing_feet.height
            motion = floor.observe(floor_view(image), height_change)
            # 两脚的头部参考、共同偏差和手动微调相消。这里比较的是最终发送的米数。
            neutral_gap = self.neutral_offsets[2][2] - self.neutral_offsets[3][2]
            gap_m = self.scale * (left[2] - right[2] - neutral_gap + 2 * correction.foot_adjustment[2])
        floor.sample_step(timestamp_ms, motion, STANCE_SAMPLE_MS)
        return floor.offsets(motion, gap_m, timestamp_ms, TRACKER_HOLD_MS)

    def depth_status(self, timestamp_ms):
        text = self.floor_depth.message
        if self.floor_depth.step_gap is not None and self.floor_depth.deadline is None:
            left, right = self.smoothed.get(2), self.smoothed.get(3)
            if left and right and left[2] == right[2] == timestamp_ms:
                gap_cm = round(100 * (left[0][2] - right[0][2]))
                return f"{text} | L-R {gap_cm:+d}cm"
        return text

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
        pitch, torso_lean = torso_angles(positions)
        world = result.pose_world_landmarks[0] if positions else []
        hip_roll = pelvis_roll(world) if 1 in positions else None
        projected_span = projected_ankle_span(result, positions)
        projection = StandingProjection.measure(image, positions, projected_span, world)
        angles = foot_angles(result, projection)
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
                offsets={k: tuple(a - b for a, b in zip(positions[k], head)) for k in TRACKER_IDS},
                projection=projection,
                neck_offset=tuple(a - b for a, b in zip(head, positions["shoulders"])),
                pitch=pitch, lean=torso_lean, floor_view=floor_view(image) if projection is not None else None,
            ))
            if countdown is not None:
                return countdown
            recent = [s for s in self.stance_samples if timestamp_ms - s.timestamp_ms <= STANCE_SAMPLE_MS]
            self.standing_feet = StandingFeet(*component_medians(s.feet for s in recent))
            self.floor_depth.set_stance([s.floor_view for s in recent if s.floor_view is not None],
                                        self.standing_feet.image_height)
            self.neutral_feet = neutral_foot_angles([s.angles for s in recent])
            self.neutral_hip_roll = observed_median((s.hip_roll for s in recent), 0.0)
            self.neutral_projected_span = observed_median(s.projected_span for s in recent)
            self.neutral_offsets = {k: component_medians(s.offsets[k] for s in recent) for k in TRACKER_IDS}
            projections = [s.projection for s in recent if s.projection is not None]
            if projections:
                self.neutral_projection = StandingProjection(*(observed_median(col) for col in zip(*projections)))
            self.neck_offset = component_medians(s.neck_offset for s in recent)
            self.neutral_pitch = median(s.pitch for s in recent)
            self.neutral_torso_lean = median(s.lean for s in recent)
            self.stance_samples.clear()
            if self.height_m is not None:
                # 双耳中点到脚踝的站立距离估为全身高度的 90%。
                self.scale = self.height_m * 0.9 / self.standing_feet.height
            ankle_y = min(self.neutral_offsets[k][1] for k in FOOT_LANDMARKS)
            self.anchor = (self.scale * head[0], 0.05 - self.scale * ankle_y, self.scale * head[2])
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
        if elapsed_ms >= REACQUIRE_MS:
            self.last_standing_bias = None
        alpha = 1.0 if previous_frame_ms is None else 1 - math.exp(-elapsed_ms / SMOOTHING_MS)
        max_turn = elapsed_ms * TURN_DEGREES_PER_SECOND / 1000
        self.last_frame_ms = timestamp_ms
        if aligning:
            correction, feet_level = StanceCorrection(), True
            floor_z = (0.0, 0.0)
        else:
            correction, feet_level = self.stance_correction(
                positions, image, projected_span, projection, head, pitch_delta, timestamp_ms
            )
            floor_z = self.floor_offsets(image, positions, projection, correction, timestamp_ms)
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

            target = self.tracker_target(tracker, position, head, correction, aligning)
            if tracker in FOOT_LANDMARKS:
                target = (*target[:2], target[2] + floor_z[tracker - 2])
            old_position, old_rotation, _ = previous or (target, ZERO_ROTATION, timestamp_ms)
            blend = alpha
            if previous is not None and timestamp_ms - previous[2] >= TRACKER_HOLD_MS:
                # 低帧率但连续可见时直接采用新坐标，只在确实漏过观测时减缓首帧位移。
                blend = 1.0 if previous[2] == previous_frame_ms else min(alpha, 0.45)
            xyz = tuple(a + blend * (b - a) for a, b in zip(old_position, target))
            rotation = old_rotation
            if aligning:
                rotation = ZERO_ROTATION
            elif tracker == 1:
                waist_pitch = old_rotation[0]
                if pitch_delta is not None:
                    target_pitch = max(-55.0, min(85.0, math.degrees(pitch_delta))) * (1 - correction.damping)
                    waist_pitch += blend * (target_pitch - waist_pitch)
                if hip_roll is not None and projection is not None and self.neutral_projection is not None:
                    roll_delta = projection.supported_roll(
                        self.neutral_projection, hip_roll - self.neutral_hip_roll, correction.damping
                    )
                    hip_roll = self.neutral_hip_roll + roll_delta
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
                    gain = 1.0
                    if foot.sole_vector is not None and neutral.sole_vector is not None:
                        change = math.dist(foot.sole_vector, neutral.sole_vector)
                        gain -= correction.damping * (1 - motion_weight(change, 0.012, 0.035))
                    rotation = (
                        follow_angle(old_rotation[0], foot_pitch, neutral.pitch, blend, max_turn, FOOT_NEUTRAL_DEGREES, gain),
                        follow_angle(old_rotation[1], foot.yaw, neutral.yaw, blend, max_turn, FOOT_NEUTRAL_DEGREES, gain),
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
