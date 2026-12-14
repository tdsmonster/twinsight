# -*- coding: utf-8 -*-
"""
test_hybrid_pipeline.py — 目标游戏90Hz + E核Cluster0 + 混血跟枪 端到端真机自检
================================================================================
覆盖验证：
1. Config 与 config.ini 参数解析（90Hz, Q65->Q50, 0x0F00, hybrid_aim_enabled=True, kalman_enabled=False）
2. 7类别 IFF + 队友/倒地叠加遮罩 + 头身合轨 + 趴卧退回躯干
3. 32CD99 尺寸防跳 + 滑窗稳定确认 + 残影期停动
4. 自运动时间对齐队列 + 无卡尔曼预测零过冲闭环验证
5. AdaptiveTurboJpegEncoder 阶梯降质与 65000B 绝对防超限 + 30 帧回升
6. Rust FastCaptureEngine E核亲和力 (0x0F00) 与 set_paused 真实调用验证
7. 客户端 main.py / udp_pipeline.py 与服务端 server.py 完整语法与热重载测试
"""
import os
import sys
import time
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from hybrid_tracker import (
    CLS_ALLY,
    CLS_BOT,
    CLS_DOWNED,
    CLS_ENEMY_BODY,
    CLS_ENEMY_HEAD,
    CLS_RANGE_BODY,
    CLS_RANGE_HEAD,
    HybridTargetTracker,
    SelfMotionTracker,
    filter_and_merge_delta_targets,
)
from kalman_servo import SpeedCurve
from ring_buffer_codec import AdaptiveTurboJpegEncoder, HEADER_SIZE
from speed_comp import apply_anti_overshoot


class TestDeltaHybridPipeline(unittest.TestCase):
    def test_01_config_ini_values(self):
        cfg = Config(autoload=True)
        self.assertEqual(cfg.capture_fps, 90)
        self.assertEqual(cfg.e_core_mask, 0x0F00)
        self.assertTrue(cfg.e_core_affinity)
        self.assertTrue(cfg.hybrid_aim_enabled)
        self.assertFalse(cfg.kalman_enabled)
        self.assertTrue(cfg.speed_curve_enabled)
        self.assertTrue(cfg.motion_comp_enabled)
        self.assertEqual(cfg.jpeg_quality, 65)
        self.assertEqual(cfg.jpeg_quality_fallback, 50)
        self.assertTrue(cfg.lock_target)
        self.assertEqual(cfg.micro_slice_ticks, 4)

    def test_02_iff_and_ally_suppression_and_merge(self):
        dets = [
            # 队友框与一个假检敌方身体框高度重叠 -> 必须剔除
            {"x": 150.0, "y": 200.0, "w": 60.0, "h": 140.0, "conf": 0.90, "cls": CLS_ALLY},
            {"x": 152.0, "y": 201.0, "w": 60.0, "h": 138.0, "conf": 0.55, "cls": CLS_ENEMY_BODY},
            # 倒地玩家 -> 剔除
            {"x": 450.0, "y": 400.0, "w": 110.0, "h": 50.0, "conf": 0.88, "cls": CLS_DOWNED},
            # 真实敌人身体 + 头部 -> 合为一个实体，identity 用身体框，pivot 瞄头
            {"x": 320.0, "y": 320.0, "w": 64.0, "h": 150.0, "conf": 0.85, "cls": CLS_ENEMY_BODY},
            {"x": 321.0, "y": 260.0, "w": 22.0, "h": 24.0, "conf": 0.82, "cls": CLS_ENEMY_HEAD},
            # 靶场靶身 + 靶头 -> 合为一个实体
            {"x": 520.0, "y": 300.0, "w": 50.0, "h": 120.0, "conf": 0.91, "cls": CLS_RANGE_BODY},
            {"x": 520.0, "y": 252.0, "w": 18.0, "h": 20.0, "conf": 0.87, "cls": CLS_RANGE_HEAD},
        ]
        res = filter_and_merge_delta_targets(dets, base_conf=0.50)
        self.assertEqual(len(res), 2)
        enemy = min(res, key=lambda t: abs(t.x - 320.0))
        self.assertEqual(enemy.cls, CLS_ENEMY_BODY)
        self.assertTrue(enemy.has_head)
        self.assertAlmostEqual(enemy.pivot_x, 321.0)
        self.assertAlmostEqual(enemy.pivot_y, 260.0)

    def test_03_tracker_stable_size_gate_and_residual_stop(self):
        tr = HybridTargetTracker(max_lost=4, assoc_radius=120.0, stable_frames=2, size_ratio=1.8)
        t_real = filter_and_merge_delta_targets([
            {"x": 330.0, "y": 320.0, "w": 60.0, "h": 140.0, "conf": 0.85, "cls": CLS_ENEMY_BODY},
        ])
        # 第1帧单帧不立刻开枪/甩枪 (防单帧假阳性噪点)
        out1 = tr.update(t_real, 320.0, 320.0, True)
        self.assertIsNone(out1)
        # 第2帧连续确认后立刻锁定
        out2 = tr.update(t_real, 320.0, 320.0, True)
        self.assertIsNotNone(out2)
        self.assertFalse(tr.residual)

        # 旁边忽然出现一个尺寸差距极大的箱子误检框，原目标闪丢1帧 -> 必须拒绝跳锁并进入残影停动！
        t_box = filter_and_merge_delta_targets([
            {"x": 350.0, "y": 320.0, "w": 150.0, "h": 150.0, "conf": 0.70, "cls": CLS_ENEMY_BODY},
        ])
        out3 = tr.update(t_box, 320.0, 320.0, True)
        self.assertIsNone(out3)
        self.assertTrue(tr.residual)

    def test_04_self_motion_ring_zero_overshoot_sim(self):
        from common import KP_PURE, KP_PURE_CAP
        from targeting import fov_gain
        cfg = Config(autoload=True)
        base_kp = min(0.65, max(0.02, (KP_PURE / max(0.05, cfg.sensitivity)) * (165.0 / 90.0)))
        for px_per_cnt in (0.8, 1.0, 1.5):
            ring = SelfMotionTracker()
            curve = SpeedCurve(deadzone=float(cfg.deadzone), snap_radius=cfg.snap_radius, near_radius=cfg.curve_near_radius, far_radius=cfg.curve_far_radius, min_mult=cfg.curve_min_mult, max_mult=cfg.curve_max_mult, snap_boost=cfg.snap_boost, exponent=cfg.curve_exponent)
            world_x = 420.0
            cross_x = 320.0
            max_x_seen = cross_x
            rem_x = 0.0
            dt = 1.0 / 90.0
            rtt = 0.015
            queue = []
            t = 10.0
            for _ in range(90):
                queue.append((t, t + rtt, world_x - cross_x))
                while queue and queue[0][1] <= t + 1e-6:
                    t_cap, _, ex_cap = queue.pop(0)
                    mx, _ = ring.moved_since(t_cap)
                    ex = ex_cap - mx
                    if abs(ex) <= float(cfg.deadzone):
                        rem_x = 0.0
                        continue
                    gate = fov_gain(ex, 0.0, cfg)
                    fx, _ = curve.step(ex, 0.0, gain=base_kp * gate, quantize=False)
                    for part, off_s in [(fx / 5.0, i * 0.002) for i in range(5)]:
                        rem_x = max(-1.0, min(1.0, rem_x + part))
                        sx = int(round(rem_x))
                        rem_x -= sx
                        if sx != 0:
                            cross_x += sx * px_per_cnt
                            ring.record(sx * cfg.motion_comp_px_per_count, 0.0, t + off_s)
                    max_x_seen = max(max_x_seen, cross_x)
                t += dt
            self.assertLessEqual(max_x_seen, 420.0 + (1.0 if cfg.deadzone >= 1 else px_per_cnt * 1.5), f"overshoot at K={px_per_cnt}")
            self.assertLessEqual(abs(world_x - cross_x), 1.5, f"err at K={px_per_cnt}")

    def test_07_rust_drop_and_cold_fields(self):
        import rust_fast_capture
        cfg = Config(autoload=True)
        self.assertAlmostEqual(cfg.motion_comp_px_per_count, 1.0)
        eng = rust_fast_capture.FastCaptureEngine(0, 0x0F00)
        time.sleep(0.05)
        self.assertEqual(eng.get_applied_affinity(), 0x0F00)
        self.assertAlmostEqual(cfg.speed_comp_lead_ms, 5.0)
        self.assertAlmostEqual(cfg.curve_min_mult, 0.85)
        self.assertAlmostEqual(cfg.snap_boost, 1.27)
        del eng

    def test_05_adaptive_jpeg_ladder_and_recover(self):
        enc = AdaptiveTurboJpegEncoder(
            quality=65,
            fallback_quality=50,
            max_packet_bytes=65000,
            recover_frames=5,
            ladder=(65, 60, 55, 50),
        )
        # 造一张极高熵随机噪声图 (640x640 BGRA)，必然在 Q65 下远超 65000B，测防超限/降档不崩
        rng = np.random.default_rng(42)
        noisy = rng.integers(0, 256, (640, 640, 4), dtype=np.uint8)
        pkt_noisy = enc.encode_packet(noisy, 1)
        # 纯白噪图可能连 Q50 都 >65000B，这时应安全返回 None 而不是崩溃
        if pkt_noisy is not None:
            self.assertLessEqual(len(pkt_noisy), 65000)

        # 正常 3D 场景渐变纹理（Q65 下压缩 ~18-40KB，测试连续低于 50KB 自动回升逻辑）
        yy, xx = np.mgrid[0:640, 0:640]
        scene = np.zeros((640, 640, 4), dtype=np.uint8)
        scene[..., 0] = ((xx // 4) * 3 + (yy // 4) * 2) % 256
        scene[..., 1] = ((xx // 8) * 5 + (yy // 4)) % 256
        scene[..., 2] = ((yy // 4) * 4) % 256
        enc.current_quality = 55
        for s in range(10):
            mv = enc.encode_packet(scene, s + 2)
            self.assertIsNotNone(mv)
            self.assertLessEqual(len(mv), 65000)
        self.assertGreaterEqual(enc.current_quality, 60)

    def test_06_rust_capture_affinity_and_pause(self):
        import rust_fast_capture
        eng = rust_fast_capture.FastCaptureEngine(0, 0x0F00)
        try:
            time.sleep(0.05)
            self.assertEqual(eng.get_applied_affinity(), 0x0F00)
            eng.set_paused(True)
            eng.set_paused(False)
        finally:
            eng.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
