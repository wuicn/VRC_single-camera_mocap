import math
import struct
import unittest
from types import SimpleNamespace

from vrc_osc import ALIGN_DELAY_MS, LiveTrackers


def pose(left_z=0.0, right_z=0.0, left_image_y=0.90, pitch=0.0, yaw=0.0, hip_roll=0.0, torso_lean=0.0):
    image = [SimpleNamespace(x=0.5, y=0.5, visibility=1.0) for _ in range(33)]
    world = [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(33)]

    def place(index, x, y, z):
        world[index] = SimpleNamespace(x=-x, y=-y, z=-z)
        image[index].x = 0.5 - x * 0.4
        image[index].y = 0.90 - (y - 0.08) * 0.75 / 1.53

    for left, right, height, half_width, angle in (
        (23, 24, 0.0, 0.14, hip_roll),
        (11, 12, 0.47, 0.20, torso_lean),
        (7, 8, 0.73, 0.08, torso_lean),
    ):
        radians = math.radians(angle)
        for index, x in ((left, -half_width), (right, half_width)):
            place(index, x * math.cos(radians) - height * math.sin(radians),
                  0.88 + x * math.sin(radians) + height * math.cos(radians), 0)
    for ankle, heel, toe, x, z, ankle_y in (
        (27, 29, 31, -0.12, left_z, left_image_y),
        (28, 30, 32, 0.12, right_z, 0.90),
    ):
        tilt = math.radians(pitch if ankle == 27 else 0.0)
        turn = math.radians(yaw if ankle == 27 else 0.0)
        drop = 0.2 * math.sin(tilt)
        horizontal = 0.2 * math.cos(tilt)
        place(ankle, x, 0.08, z)
        place(heel, x, 0.08, z - 0.05)
        place(toe, x + horizontal * math.sin(turn), 0.08 - drop, z - 0.05 + horizontal * math.cos(turn))
        image[ankle].y = image[heel].y = ankle_y
        image[toe].y = ankle_y + drop * 0.75 / 1.53
    return SimpleNamespace(pose_landmarks=[image], pose_world_landmarks=[world])


class FootTrackingTests(unittest.TestCase):
    def setUp(self):
        self.packets = {}
        self.sender = LiveTrackers(self, height_cm=170)
        # 这些动作的时间戳以站姿校准完成那一帧为起点。
        self.sender.align(-ALIGN_DELAY_MS)
        self.send_pose(-1000, pose())
        self.assertFalse(self.packets)
        self.send_pose(0, pose())

    def sendto(self, packet, destination):
        address = packet.split(b"\0", 1)[0].decode()
        self.packets[address] = struct.unpack(">fff", packet[-12:])

    def send_pose(self, timestamp, result, left_visible=True):
        self.packets.clear()
        points = {"Hips": (1, 1), "Left ankle": (1, 1) if left_visible else None, "Right ankle": (1, 1)}
        return self.sender.update(result, points, timestamp)

    def assert_depth_offsets(self, expected):
        head_z = self.packets["/tracking/trackers/head/position"][2]
        for tracker, offset in enumerate(expected, start=1):
            depth = self.packets[f"/tracking/trackers/{tracker}/position"][2]
            self.assertAlmostEqual(depth - head_z, offset)

    def test_c_waits_five_seconds_before_sending_and_resumes_when_framed(self):
        self.sender.handle_key(ord("C"), 1000)
        for stamp, remaining in ((1000, 5), (2000, 4), (3000, 3), (4000, 2), (5000, 1), (5999, 1)):
            self.assertEqual(self.send_pose(stamp, pose()), f"OSC: Face camera in {remaining}s")
            self.assertFalse(self.packets)
        self.assertEqual(self.send_pose(6000, pose()), "OSC: Sending 3/3")

        self.sender.handle_key(ord("c"), 7000)
        cropped = pose()
        for index in (7, 8):
            cropped.pose_landmarks[0][index].y = 0.004
        self.assertIn("Step back", self.send_pose(12000, cropped))
        self.assertFalse(self.packets)
        cropped.pose_landmarks[0][7].y = 0.15
        self.assertEqual(self.send_pose(12100, cropped), "OSC: Sending 3/3")

    def test_three_depths_share_the_standing_plane_and_still_allow_forward_motion(self):
        self.sender.handle_key(ord("c"), 1000)
        standing = pose(left_z=-0.32, right_z=-0.12)
        world = standing.pose_world_landmarks[0]
        world[23].z = world[24].z = -0.08
        world[7].z = world[8].z = -0.20
        for stamp in (5000, 5300, 5700):
            self.send_pose(stamp, standing)
        world[7].z = world[8].z = -0.46  # 最后一帧的头部深度有一次跳变。
        self.send_pose(6000, standing)
        self.assert_depth_offsets((0, 0, 0))

        world[7].z = world[8].z = -0.20
        self.send_pose(6300, standing)
        self.assert_depth_offsets((0, 0, 0))
        for ear in (7, 8):
            standing.pose_landmarks[0][ear].visibility = 0
        self.assertIn("Head est.", self.send_pose(6600, standing))
        self.assert_depth_offsets((0, 0, 0))

        for ear in (7, 8):
            standing.pose_landmarks[0][ear].visibility = 1
        world[23].z = world[24].z = -0.18
        world[27].z -= 0.30
        standing.pose_landmarks[0][27].y = 0.65
        self.send_pose(6900, standing)
        self.assert_depth_offsets((0.10, 0.30, 0.0))

    def test_preview_keys_shift_all_trackers_in_real_centimeters_including_held_foot(self):
        self.sender = LiveTrackers(self, height_cm=195)
        self.sender.handle_key(ord("C"), 0)
        self.send_pose(4000, pose())
        self.send_pose(5000, pose())
        neutral = self.packets.copy()
        stamp = 5000
        for key, depth in (("F", 0.02), ("b", 0.0), ("B", -0.02), ("0", 0.0)):
            stamp += 40
            self.sender.handle_key(ord(key), stamp)
            self.assertIn("Held 1", self.send_pose(stamp, pose(), left_visible=False))
            head = "/tracking/trackers/head/position"
            self.assertEqual(self.packets[head], neutral[head])
            for tracker in (1, 2, 3):
                address = f"/tracking/trackers/{tracker}/position"
                self.assertEqual(self.packets[address][:2], neutral[address][:2])
                self.assertAlmostEqual(self.packets[address][2] - neutral[address][2], depth)
                rotation = f"/tracking/trackers/{tracker}/rotation"
                self.assertEqual(self.packets[rotation], neutral[rotation])
        self.sender.handle_key(ord("f"), stamp)
        self.sender.handle_key(ord("C"), stamp + 1)
        self.send_pose(stamp + 5001, pose())
        for tracker in (1, 2, 3):
            address = f"/tracking/trackers/{tracker}/position"
            self.assertEqual(self.packets[address], neutral[address])

    def test_hips_can_tilt_in_either_direction_with_both_feet_planted(self):
        neutral = self.packets.copy()
        for stamp, angle in ((300, 10), (600, -10)):
            status = self.send_pose(stamp, pose(hip_roll=angle))
            self.assertEqual(status, "OSC: Sending 3/3")
            roll = self.packets["/tracking/trackers/1/rotation"][2]
            self.assertAlmostEqual(roll, angle, delta=1.1)
            for tracker in (2, 3):
                for field in ("position", "rotation"):
                    address = f"/tracking/trackers/{tracker}/{field}"
                    self.assertEqual(self.packets[address], neutral[address])

    def test_planted_ankle_span_stays_steady_during_model_drift_and_zoom(self):
        for stamp, zoom in ((300, 1.0), (600, 1.35)):
            result = pose()
            for mark in result.pose_landmarks[0]:
                mark.x = 0.5 + zoom * (mark.x - 0.5)
            world = result.pose_world_landmarks[0]
            # 模型把双踝距离估成 36 厘米，同时两脚中心整体右移了 4 厘米。
            world[27].x, world[28].x = 0.14, -0.22
            self.assertEqual(self.send_pose(stamp, result), "OSC: Sending 3/3")
            left = self.packets["/tracking/trackers/2/position"][0]
            right = self.packets["/tracking/trackers/3/position"][0]
            self.assertAlmostEqual(right - left, 0.24, places=5)
            self.assertLess(abs((right + left) / 2), 0.005)

    def test_standing_with_hidden_head_rejects_shared_drift_and_shoe_jitter(self):
        neutral = self.packets.copy()
        for stamp in range(50, 2451, 50):
            sign = 1 if stamp // 400 % 2 else -1
            result = pose()
            image, world = result.pose_landmarks[0], result.pose_world_landmarks[0]
            for ear in (7, 8):
                image[ear].y = -0.04
            # 鞋、髋、肩的画面观测不动。三维估计却让上身和双脚往相反方向漂。
            for shoulder in (11, 12):
                world[shoulder].x += sign * 0.07
                world[shoulder].z += sign * 0.08
            world[23].y += sign * 0.023
            world[24].y -= sign * 0.023
            for ankle, heel, toe in ((27, 29, 31), (28, 30, 32)):
                for index in (ankle, heel, toe):
                    world[index].x -= sign * 0.06
                    world[index].y += sign * 0.012
                    world[index].z -= sign * 0.09
                world[toe].x += sign * 0.09
            self.assertIn("Head est.", self.send_pose(stamp, result))
            for tracker in (1, 2, 3):
                pos = f"/tracking/trackers/{tracker}/position"
                rot = f"/tracking/trackers/{tracker}/rotation"
                for actual, initial in zip(self.packets[pos], neutral[pos]):
                    self.assertLess(abs(actual - initial), 0.025)
                self.assertLess(max(map(abs, self.packets[rot])), 2.0)

    def test_standing_center_is_under_head_after_recalibrating_with_lateral_bias(self):
        self.sender.align(1000)
        standing = pose()
        world = standing.pose_world_landmarks[0]
        for ear in (7, 8):
            world[ear].x += 0.08
        for ankle in (27, 28):
            world[ankle].x += 0.045
        for stamp in (5000, 5400, 5700):
            self.send_pose(stamp, standing)
        for stamp, extra in ((6000, 0.15), (6300, 0.0)):
            # 不让倒计时最后一帧的额外偏差盖过站姿中位数。
            for ear in (7, 8):
                world[ear].x += extra
            self.send_pose(stamp, standing)
            for ear in (7, 8):
                world[ear].x -= extra
            head = self.packets["/tracking/trackers/head/position"][0]
            self.assertAlmostEqual(self.packets["/tracking/trackers/1/position"][0], head)
            left = self.packets["/tracking/trackers/2/position"][0]
            right = self.packets["/tracking/trackers/3/position"][0]
            self.assertAlmostEqual((right + left) / 2, head)
            self.assertAlmostEqual(right - left, 0.24)

    def test_visible_weight_shift_and_wider_stance_keep_their_reach(self):
        for stamp, shifts in ((300, (0.14, 0.14)), (600, (-0.10, 0.10))):
            result = pose()
            for foot, shift in zip(((27, 29, 31), (28, 30, 32)), shifts):
                for index in foot:
                    result.pose_world_landmarks[0][index].x -= shift
                    result.pose_landmarks[0][index].x -= shift * 0.4
            self.send_pose(stamp, result)
            for tracker, expected in ((2, -0.12 + shifts[0]), (3, 0.12 + shifts[1])):
                self.assertAlmostEqual(self.packets[f"/tracking/trackers/{tracker}/position"][0], expected)

    def test_starting_a_step_keeps_the_recent_bias_of_waist_and_supporting_foot(self):
        standing = pose()
        for ear in (7, 8):
            standing.pose_world_landmarks[0][ear].z -= 0.12
        self.send_pose(300, standing)
        before = self.packets.copy()
        # 同一个头部深度误差仍在，只把左脚抬高。腰和右脚不应随起步向后跳。
        standing.pose_world_landmarks[0][27].y -= 0.25
        standing.pose_landmarks[0][27].y -= 0.15
        for stamp in (350, 450, 600):
            self.send_pose(stamp, standing)
            for tracker in (1, 3):
                address = f"/tracking/trackers/{tracker}/position"
                self.assertAlmostEqual(self.packets[address][2], before[address][2])
        left = "/tracking/trackers/2/position"
        self.assertGreater(self.packets[left][1] - before[left][1], 0.23)
        self.sender.align(1000)
        self.send_pose(6000, pose())
        self.assert_depth_offsets((0, 0, 0))

    def test_crouch_bow_and_visible_head_motion_with_planted_feet(self):
        left = "/tracking/trackers/2/position"
        neutral = self.packets[left]
        crouched = pose()
        for index in (7, 8, 11, 12, 23, 24):
            crouched.pose_world_landmarks[0][index].y += 0.30
            crouched.pose_landmarks[0][index].y += 0.30 * 0.75 / 1.53
        self.send_pose(300, crouched)
        self.assertAlmostEqual(self.packets[left][1] - neutral[1], 0.30)

        bent = pose()
        for index in (7, 8, 11, 12):
            bent.pose_world_landmarks[0][index].z -= 0.35
        self.send_pose(600, bent)
        self.assertGreater(self.packets["/tracking/trackers/1/rotation"][0], 35.0)
        self.assertAlmostEqual(self.packets[left][2] - neutral[2], -0.35)

        lean = pose()
        for index in (7, 8):
            lean.pose_world_landmarks[0][index].x -= 0.16
            lean.pose_landmarks[0][index].x -= 0.16 * 0.4
        self.send_pose(900, lean)
        self.assertAlmostEqual(self.packets[left][0] - neutral[0], -0.16)

    def test_visible_side_step_and_foot_lift_keep_their_lateral_reach(self):
        step = pose()
        step.pose_landmarks[0][27].x += 0.14  # 脚保持原高度，画面可见向外横移。
        lift = pose(left_image_y=0.65)
        for stamp, result in ((300, step), (600, lift)):
            result.pose_world_landmarks[0][27].x = 0.36
            self.send_pose(stamp, result)
            self.assertAlmostEqual(self.packets["/tracking/trackers/2/position"][0], -0.36, places=5)
            self.assertAlmostEqual(self.packets["/tracking/trackers/3/position"][0], 0.12, places=5)

    def test_missing_foot_or_unusable_hip_projection_releases_width_correction(self):
        result = pose()
        world = result.pose_world_landmarks[0]
        world[27].x, world[28].x = 0.18, -0.18
        self.send_pose(300, result)
        right = "/tracking/trackers/3/position"
        self.assertAlmostEqual(self.packets[right][0], 0.12, places=5)
        self.send_pose(600, result, left_visible=False)
        self.assertNotIn("/tracking/trackers/2/position", self.packets)
        self.assertAlmostEqual(self.packets[right][0], 0.18, places=5)
        result.pose_landmarks[0][23].x = result.pose_landmarks[0][24].x
        self.assertEqual(self.send_pose(900, result), "OSC: Sending 3/3")
        self.assertAlmostEqual(self.packets[right][0], 0.18, places=5)

    def test_upper_body_lean_with_level_hips_and_hidden_ears(self):
        for stamp, angle in ((300, 22), (900, -22)):
            bent = pose(torso_lean=angle)
            self.send_pose(stamp, bent)
            self.assertEqual(self.packets["/tracking/trackers/1/rotation"], (0, 0, 0))
            visible = self.packets.copy()
            for ear in (7, 8):
                bent.pose_landmarks[0][ear].visibility = 0
            status = self.send_pose(stamp + 300, bent)
            self.assertEqual(status, "OSC: Sending 3/3 | Head est.")
            for tracker in (1, 2, 3):
                address = f"/tracking/trackers/{tracker}/position"
                for actual, expected in zip(self.packets[address], visible[address]):
                    self.assertAlmostEqual(actual, expected, places=5)

    def test_waist_roll_uses_the_new_standing_median_after_realignment(self):
        address = "/tracking/trackers/1/rotation"
        self.sender.align(1000)
        ready = 1000 + ALIGN_DELAY_MS
        for offset, angle in ((-1000, 6), (-500, 6), (0, 18), (300, 6.5)):
            self.send_pose(ready + offset, pose(hip_roll=angle))
        self.assertAlmostEqual(self.packets[address][2], 0)
        self.send_pose(ready + 600, pose(hip_roll=-4))
        self.assertAlmostEqual(self.packets[address][2], -9, places=5)

    def test_unreliable_hip_span_preserves_roll_but_still_allows_bowing(self):
        self.send_pose(300, pose(hip_roll=8))
        address = "/tracking/trackers/1/rotation"
        previous_roll = self.packets[address][2]
        bent = pose()
        world = bent.pose_world_landmarks[0]
        world[23].x = world[24].x = 0
        world[11].z = world[12].z = -0.15
        self.assertEqual(self.send_pose(600, bent), "OSC: Sending 3/3")
        self.assertGreater(self.packets[address][0], 15)
        self.assertEqual(self.packets[address][2], previous_roll)
        self.send_pose(900, pose())
        self.assertEqual(self.packets[address][2], 0)

    def test_stance_depth_noise_and_deliberate_forward_step(self):
        self.send_pose(1000, pose(left_z=0.1, right_z=-0.1))
        left = self.packets["/tracking/trackers/2/position"]
        right = self.packets["/tracking/trackers/3/position"]
        self.assertAlmostEqual(left[2] - right[2], 0.04, places=5)
        self.assertAlmostEqual(left[2] + right[2], 0.0, places=5)
        self.send_pose(2000, pose(left_z=0.3, left_image_y=0.97))
        self.assertAlmostEqual(self.packets["/tracking/trackers/2/position"][2], 0.3, places=5)
        self.assertAlmostEqual(self.packets["/tracking/trackers/3/position"][2], 0.0, places=5)

    def test_steep_toe_pitch_preserves_last_observable_yaw(self):
        address = "/tracking/trackers/2/rotation"
        self.send_pose(1000, pose(yaw=40))
        previous_yaw = self.packets[address][1]
        for timestamp in range(1050, 1751, 50):
            self.send_pose(timestamp, pose(left_image_y=0.65, pitch=70, yaw=-85))
        self.assertGreater(previous_yaw, 30)
        self.assertGreater(self.packets[address][0], 60)
        self.assertAlmostEqual(self.packets[address][1], previous_yaw)
        self.assertEqual(self.packets["/tracking/trackers/3/rotation"], (0, 0, 0))

    def test_short_occlusion_stops_sending_then_blends_back(self):
        address = "/tracking/trackers/2/position"
        self.send_pose(200, pose(), left_visible=False)
        self.assertIn(address, self.packets)
        self.send_pose(300, pose(), left_visible=False)
        self.assertNotIn(address, self.packets)
        self.send_pose(500, pose(left_z=0.3, left_image_y=0.97))
        self.assertGreater(self.packets[address][2], 0.0)
        self.assertLess(self.packets[address][2], 0.2)
        self.send_pose(1500, pose(left_z=0.3, left_image_y=0.97))
        self.assertAlmostEqual(self.packets[address][2], 0.3, places=5)

    def test_slow_but_uninterrupted_frames_follow_the_foot(self):
        self.send_pose(250, pose(left_z=0.3, left_image_y=0.97))
        self.assertAlmostEqual(self.packets["/tracking/trackers/2/position"][2], 0.3, places=5)


if __name__ == "__main__":
    unittest.main()
