import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import Config, COLD_FIELDS
from targeting import AimState
from speed_comp import SpeedCompensation, effective_y_offset, apply_anti_overshoot

# 1. Verify hot-reload capability using an isolated temporary ini file (no dependency on the live config.ini)
for k in ("soft_ramp_px", "posture_aware_enabled", "speed_comp_enabled", "speed_comp_strength", "zero_cross_damp"):
    assert k not in COLD_FIELDS, f"{k} must support hot-reload"

tmp = tempfile.NamedTemporaryFile("w", suffix=".ini", delete=False, encoding="utf-8")
try:
    tmp.write("""[Server]
server_ip = 127.0.0.1
[Aim]
soft_ramp_px = 2.0
posture_aware_enabled = True
[Pipeline]
speed_comp_enabled = True
speed_comp_strength = 0.72
zero_cross_damp = True
""")
    tmp.close()
    cfg = Config(tmp.name)
    cfg.mark_startup()
    res = cfg.load(hot_only=True)
    assert res["deferred"] == [], f"Unexpected deferred cold fields: {res['deferred']}"
    assert abs(cfg.soft_ramp_px - 2.0) < 1e-6
    assert cfg.speed_comp_enabled is True
    assert abs(cfg.speed_comp_strength - 0.72) < 1e-6
    assert cfg.posture_aware_enabled is True
    assert cfg.zero_cross_damp is True
finally:
    if os.path.exists(tmp.name):
        os.remove(tmp.name)

# 2. Verify soft_ramp_px gradient (ramp=2.0 vs ramp=4.0)
aim = AimState()
cfg.deadzone = 1.0
cfg.sensitivity = 0.72
cfg.soft_ramp_px = 2.0
fx2, _ = aim.compute_float(322.0, 320.0, 0.0, 320.0, 320.0, cfg, True, False, None, 1.0)
cfg.soft_ramp_px = 4.0
aim.reset()
fx4, _ = aim.compute_float(322.0, 320.0, 0.0, 320.0, 320.0, cfg, True, False, None, 1.05)
assert fx2 > fx4 > 0.0, f"Expected fx2({fx2}) > fx4({fx4}) > 0"

# 3. Verify posture_aware_enabled
assert abs(effective_y_offset(30.0, 80.0, 0.15, True) - 0.15) < 1e-6
assert abs(effective_y_offset(60.0, 40.0, 0.15, True) - 0.0) < 1e-6
assert abs(effective_y_offset(45.0, 40.0, 0.15, True) - 0.075) < 1e-6

# 4. Verify SpeedCompensation
sc = SpeedCompensation(strength=0.72)
t = 10.0
for i in range(4):
    ffx, _ = sc.step(80.0 - i * 18.0, 0.0, 20.0, 0.0, t + i * 0.006, same_target=True)
    assert ffx == 0.0
sc.reset()
t = 20.0
last_ff = 0.0
for i in range(12):
    last_ff, _ = sc.step(10.0, 0.0, 4.0, 0.0, t + i * 0.006, same_target=True)
assert last_ff > 0.3 and sc.active == (True, False), f"Expected steady feedforward > 0.3, got {last_ff}, active={sc.active}"
ff_rev, _ = sc.step(-2.0, 0.0, 4.0, 0.0, t + 12 * 0.006, same_target=True)
assert ff_rev == 0.0 and sc.active == (False, False), f"Expected disarm, got {ff_rev}, active={sc.active}"

# 5. Verify anti-overshoot zero-crossing & mover remainder clear
class _DummyMover:
    def __init__(self):
        self._rem_x = 0.42
        self._rem_y = 0.11
m = _DummyMover()
afx, _ = apply_anti_overshoot(-1.0, 0.0, -1.0, 0.0, 2.0, 0.0, 0.0, 0.0, m)
assert abs(afx - (-0.45)) < 1e-6 and m._rem_x == 0.0

print(f"ALL_TESTS_PASSED (fx2={fx2:.3f} > fx4={fx4:.3f}, steady_ff={last_ff:.3f})")
