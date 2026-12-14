# -*- coding: utf-8 -*-
"""test_algo_replicas.py — 验证 algo_32cd99.py 与 algo_sunone2.py 在本机的数值行为与稳定性。"""
from __future__ import annotations
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from algo_32cd99 import Pipeline32CD99, size_similar, MouseController32CD99
from algo_sunone2 import (
    PipelineSunone2,
    TargetSelectionSettings,
    AimKalmanSettings,
    hungarian_minimize,
)


def test_32cd99_features():
    # 1. size_similar 尺寸门控
    assert size_similar(40, 80, 40, 80, 1.6) is True
    assert size_similar(100, 100, 40, 80, 1.6) is False  # 面积比 3.125 > 1.6

    # 2. stable_ratio 确认 + 残影期停动 + 丢锁清空轨迹池
    p = Pipeline32CD99(
        screen_w=640, screen_h=640,
        tracker_kwargs={"max_miss": 4, "stable_ratio": 3, "aim_up_ratio": 0.15},
        mouse_kwargs={"attach_deadzone_px": 1, "attach_max_step_px": 30, "alpha": 0.7},
    )
    det_a = [{"x": 360.0, "y": 320.0, "w": 40.0, "h": 80.0, "cls": 0}]
    lk1 = p.on_detections(det_a, aiming=True)
    lk2 = p.on_detections(det_a, aiming=True)
    assert lk1.has is False and lk2.has is False
    lk3 = p.on_detections(det_a, aiming=True)
    assert lk3.has is True and lk3.residual is False
    ix, _ = p.on_control_tick(0.010, aiming=True)
    assert ix > 0

    # 残影期停发鼠标
    lk4 = p.on_detections([], aiming=True)
    assert lk4.has is True and lk4.residual is True
    assert p.on_control_tick(0.020, aiming=True) == (0, 0)

    # 连续 miss 到达 max_miss -> 轨迹池全清，不允许 det_b 接盘
    det_b = [{"x": 100.0, "y": 100.0, "w": 40.0, "h": 80.0, "cls": 0}]
    for _ in range(3):
        lk = p.on_detections(det_b, aiming=True)
    assert lk.has is False and p.tracker.locked_uid == 0 and len(p.tracker.tracks) == 0

    # 3. 32CD99 收敛边界：alpha=0.7 时 rem = 0.3*ex，当 ex<=3.33px 时 rem<=1.0(arrive) 会停在 ~3px；
    #    alpha=0.0 时则收敛到 <=1px。两者实测均无过冲振荡。
    for alpha, max_bound in [(0.7, 3.5), (0.0, 1.5)]:
        mc = MouseController32CD99(attach_deadzone_px=1, attach_max_step_px=30, alpha=alpha)
        cursor_x, target_x = 320.0, 360.0
        for _ in range(30):
            mc.plan_new_target(target_x, 320.0, cursor_x, 320.0)
            for _ in range(2):
                sx, _ = mc.plan_tick()
                assert abs(sx) <= 127
                cursor_x += sx
        err = abs(target_x - cursor_x)
        assert err <= max_bound, f"32CD99 alpha={alpha} err={err}"
        print(f"  [sim 32CD99 static alpha={alpha}] final_err={err:.2f}px")


def test_sunone2_features():
    assert hungarian_minimize([[1.0, 9.0], [8.0, 2.0]]) == [0, 1]

    # mergeHeadBody：身框保身份，pivot 切头框；头框闪烁时退回 body_offset 且 ID 不变
    s2 = PipelineSunone2(
        screen_w=640, screen_h=640,
        tracker_settings=TargetSelectionSettings(merge_head_body=True, body_offset=0.2, head_offset=0.5),
        kalman_settings=AimKalmanSettings(enabled=False),
        direct_pixels_per_count=1.0,
    )
    dets_hb = [
        {"x": 360.0, "y": 320.0, "w": 40.0, "h": 80.0, "conf": 0.9, "cls": 0},
        {"x": 360.0, "y": 288.0, "w": 16.0, "h": 16.0, "conf": 0.85, "cls": 1},
    ]
    lk = s2.tracker.update(dets_hb, 640, 640, observation_time=0.010)
    assert lk is not None and lk.class_id == 0 and abs(lk.pivot_y - 288.0) < 1e-6
    tid = lk.track_id

    dets_b = [{"x": 360.0, "y": 320.0, "w": 40.0, "h": 80.0, "conf": 0.9, "cls": 0}]
    lk2 = s2.tracker.update(dets_b, 640, 640, observation_time=0.021)
    assert lk2 is not None and lk2.track_id == tid
    assert abs(lk2.pivot_y - (280.0 + 80.0 * 0.2)) < 1e-6

    # 90Hz + 15ms RTT 闭环测试：对比 sunone2 原生(关卡尔曼+三段曲线+自运动补偿) vs 开原版屏幕坐标系卡尔曼
    for kf_on, max_allow in [(False, 2.0), (True, 10.0)]:
        pipe = PipelineSunone2(
            screen_w=640, screen_h=640,
            tracker_settings=TargetSelectionSettings(merge_head_body=True, body_offset=0.50, head_offset=0.50),
            kalman_settings=AimKalmanSettings(enabled=kf_on, measurement_noise=35.0, warmup_frames=2, velocity_damping=0.5),
            direct_pixels_per_count=1.0,
            min_speed=0.30, max_speed=0.70, snap_radius=4.0, near_radius=40.0, snap_boost=1.35,
            camera_compensation=True, compensate_detection_delay=kf_on, wind_mouse_enabled=False,
        )
        tx, ty = 370.0, 320.0
        cross_x, cross_y = 320.0, 320.0
        pending = []
        for step in range(450):
            t = step * 0.002
            if step % 5 == 0:
                pending.append((
                    t, t + 0.015,
                    [{"x": 320.0 + (tx - cross_x), "y": 320.0 + (ty - cross_y), "w": 40.0, "h": 80.0, "conf": 0.9, "cls": 0}],
                ))
            while pending and pending[0][1] <= t:
                cap_t, _, dets = pending.pop(0)
                for mx, my in pipe.process_frame(dets, observation_time=cap_t, now=t, aiming=True):
                    cross_x += mx
                    cross_y += my
        err = math.hypot(tx - cross_x, ty - cross_y)
        assert err <= max_allow, f"sunone2 kf={kf_on} err={err:.2f}"
        print(f"  [sim sunone2 static kalman={kf_on}] final_err={err:.2f}px")


if __name__ == "__main__":
    test_32cd99_features()
    test_sunone2_features()
    print("ALL_ALGO_REPLICA_TESTS_PASSED")
