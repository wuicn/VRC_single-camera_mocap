import math
import struct
import unittest

from test_foot_tracking import pose
from vrc_osc import ALIGN_DELAY_MS, LiveTrackers


class DepthTrackingTests(unittest.TestCase):
    def setUp(self):
        self.packets = {}
        self.live = LiveTrackers(self, height_cm=170)
        self.live.align(-ALIGN_DELAY_MS)
        for stamp in (-1000, -500, 0):
            self.frame(stamp, self.ground_pose())

    def sendto(self, packet, destination):
        address = packet.split(b"\0", 1)[0].decode()
        self.packets[address] = struct.unpack(">fff", packet[-12:])

    def frame(self, stamp, result, left_visible=True):
        self.packets.clear()
        points = {"Hips": (1, 1), "Left ankle": (1, 1) if left_visible else None, "Right ankle": (1, 1)}
        return self.live.update(result, points, stamp)

    def positions(self):
        return [self.packets[f"/tracking/trackers/{i}/position"] for i in (1, 2, 3)]

    @staticmethod
    def ground_pose(left=0.0, right=0.0, lift=0.0, model_left=0.0, model_right=0.0):
        # 独立的针孔投影。相机高 1 米，与站位相距 2.5 米；模拟有偏甚至反号的模型 Z。
        result = pose(left_z=model_left, right_z=model_right)
        image, world = result.pose_landmarks[0], result.pose_world_landmarks[0]
        for side, step, rise, indices in ((-1, left, lift, (27, 29, 31)), (1, right, 0, (28, 30, 32))):
            for index, z, y in zip(indices, (0, -0.05, 0.15), (0.08, 0.045, 0.025)):
                distance = 2.5 - step - z
                image[index].x = 0.5 - side * 0.12 / distance
                image[index].y = 0.43 + (1 - y - rise) / distance
                world[index].y -= rise
        return result

    def calibrate(self, sample=None, start=100):
        self.live.handle_key(ord("D"), start)
        for offset in (0, 4000, 4300, 4600, 4900, 5000):
            self.frame(start + offset, self.ground_pose(left=0.30) if sample is None else sample)

    def test_calibrated_floor_recovers_front_and_back_and_keeps_support_foot(self):
        self.calibrate()
        self.assertIn("Floor depth ready", self.live.depth_status(5100))
        for stamp, foot, forward in ((5400, 2, 0.30), (5700, 3, 0.30), (6000, 2, -0.20), (6300, 3, -0.20)):
            step = (forward, 0) if foot == 2 else (0, forward)
            self.frame(stamp, self.ground_pose(*step))
            waist, left, right = self.positions()
            moving, planted = (left, right) if foot == 2 else (right, left)
            self.assertAlmostEqual(moving[2], forward, delta=0.045)
            self.assertAlmostEqual(planted[2], 0.0, places=5)
            self.assertAlmostEqual(waist[2], 0.0, places=5)
        self.frame(6600, self.ground_pose())
        self.assertTrue(all(abs(p[2]) < 1e-6 for p in self.positions()))

    def test_floor_step_overrides_reversed_model_z_and_keeps_other_axes(self):
        self.calibrate()
        result = self.ground_pose(left=0.30, model_left=-0.08)
        self.frame(5400, result)
        corrected = self.packets.copy()
        self.assertAlmostEqual(self.positions()[1][2] - self.positions()[2][2], 0.30, places=5)
        self.live.align(5500)
        self.frame(10500, self.ground_pose())
        self.frame(10800, result)
        self.assertLess(self.positions()[1][2] - self.positions()[2][2], 0)
        for address, packet in self.packets.items():
            if address.endswith("rotation") or address.endswith("head/position"):
                self.assertEqual(packet, corrected[address])
            else:
                self.assertEqual(packet[:2], corrected[address][:2])

    def test_lift_and_occlusion_fall_back_and_return_smoothly(self):
        self.calibrate()
        self.frame(5400, self.ground_pose(lift=0.22))
        self.assertAlmostEqual(self.positions()[1][2], 0.0)
        self.frame(5700, self.ground_pose(left=0.30))
        self.assertIn("Held 1", self.frame(5750, self.ground_pose(), left_visible=False))
        self.assertAlmostEqual(self.positions()[1][2], 0.30, places=5)
        self.frame(6000, self.ground_pose(), left_visible=False)
        self.assertNotIn("/tracking/trackers/2/position", self.packets)
        self.assertNotIn("L-R", self.live.depth_status(6000))
        self.frame(6050, self.ground_pose())
        self.assertGreater(self.positions()[1][2], 0.10)
        self.frame(7000, self.ground_pose())
        self.assertAlmostEqual(self.positions()[1][2], 0.0)

    def test_heel_and_ankle_still_work_when_toe_reaches_frame_edge(self):
        forward = self.ground_pose(left=0.30)
        forward.pose_landmarks[0][31].y = 1.02
        self.calibrate(forward)
        self.frame(5400, forward)
        self.assertAlmostEqual(self.positions()[1][2], 0.30, places=5)

    def test_camera_roll_does_not_turn_a_side_step_into_depth(self):
        def tilted(result):
            for mark in result.pose_landmarks[0]:
                mark.y += 0.12 * (mark.x - 0.5)
            return result

        self.live.align(100)
        for stamp in (4100, 4600, 5100):
            self.frame(stamp, tilted(self.ground_pose()))
        self.calibrate(tilted(self.ground_pose(left=0.30)), start=5300)
        self.assertIsNotNone(self.live.floor_depth.step_gap)
        sideways = self.ground_pose()
        for index in (27, 29, 31):
            sideways.pose_landmarks[0][index].x += 0.14
            sideways.pose_world_landmarks[0][index].x += 0.24
        self.frame(10600, tilted(sideways))
        self.assertTrue(all(abs(p[2]) < 1e-5 for p in self.positions()))

    def test_wrong_foot_hidden_shoe_or_stale_samples_do_not_calibrate(self):
        self.calibrate(self.ground_pose(right=0.30))
        self.assertIsNone(self.live.floor_depth.step_gap)
        hidden = self.ground_pose(left=0.30)
        hidden.pose_landmarks[0][29].visibility = 0.1
        self.calibrate(hidden, start=5500)
        self.assertIsNone(self.live.floor_depth.step_gap)
        self.live.handle_key(ord("d"), 11000)
        self.frame(15000, self.ground_pose(left=0.30))
        self.frame(15100, self.ground_pose(left=0.30))
        self.frame(16100, self.ground_pose(left=0.30))
        self.assertIsNone(self.live.floor_depth.step_gap)
        self.calibrate(start=17000)
        scale = self.live.floor_depth.step_gap
        self.assertIsNotNone(scale)
        self.calibrate(self.ground_pose(), start=22500)
        self.assertEqual(self.live.floor_depth.step_gap, scale)
        self.live.handle_key(ord("C"), 28000)
        self.assertIsNone(self.live.floor_depth.step_gap)

    def test_step_calibration_tolerates_one_outlier_and_a_brief_final_occlusion(self):
        self.live.handle_key(ord("D"), 100)
        for stamp in range(4100, 5100, 100):
            self.frame(stamp, self.ground_pose(left=0.12 if stamp == 4600 else 0.30))
        self.frame(5100, self.ground_pose(), left_visible=False)
        self.assertIsNotNone(self.live.floor_depth.step_gap)
        self.frame(6000, self.ground_pose(left=0.30))
        self.assertAlmostEqual(self.positions()[1][2], 0.30, places=5)

    def test_depth_trim_both_feet_walking_together_and_stationary_noise(self):
        self.calibrate()
        self.live.handle_key(ord("F"), 5100)
        self.frame(5400, self.ground_pose(left=0.20, right=0.20))
        self.assertTrue(all(abs(p[2] - 0.02) < 1e-5 for p in self.positions()))
        noise = self.ground_pose()
        for index in (27, 29, 31):
            noise.pose_landmarks[0][index].y += 0.002
        self.frame(5700, noise)
        self.assertTrue(all(abs(p[2] - 0.02) < 1e-5 for p in self.positions()))
        self.frame(6000, self.ground_pose(left=0.30))
        self.assertAlmostEqual(self.positions()[1][2], 0.32, places=5)
        self.assertAlmostEqual(self.positions()[2][2], 0.02, places=5)

    def test_moderate_bow_uses_depth_only_when_the_image_agrees(self):
        neutral = self.positions()
        bent = self.ground_pose()
        image, world = bent.pose_landmarks[0], bent.pose_world_landmarks[0]
        angle = math.radians(16)
        for index, length in ((7, 0.73), (8, 0.73), (11, 0.47), (12, 0.47)):
            world[index].z -= length * math.sin(angle)
            world[index].y += length * (1 - math.cos(angle))
        self.frame(300, bent)
        model_only_z = self.positions()[0][2]
        for index in (7, 8, 11, 12):
            image[index].y += 0.023
            image[index].x = 0.5 + (image[index].x - 0.5) * 1.09
        self.frame(600, bent)
        self.assertLess(self.positions()[0][2], model_only_z - 0.04)
        self.assertLess(self.positions()[1][2], -0.07)
        self.assertEqual(self.positions()[0][0], neutral[0][0])
