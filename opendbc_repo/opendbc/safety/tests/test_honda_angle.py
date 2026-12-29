#!/usr/bin/env python3
"""Honda modified-EPS angle mode (safety param HONDA_PARAM_ANGLE with an angle profile row, honda.h): the standard angle
harness and every angle car's own frames, on top of the Honda bases in test_honda.py (imported as a module so pytest does
not collect the bases twice)."""
import unittest
import numpy as np

from opendbc.car.honda.values import HondaSafetyFlags, CAR as HONDA_CAR
from opendbc.car.honda.meps import tva_angle
from opendbc.car.honda.meps.angle_profiles import ANGLE_PROFILES, ANGLE_PROFILE_SHIFT, safety_param_bits, vm_angle_limit
from opendbc.safety.tests.libsafety import libsafety_py
import opendbc.safety.tests.common as common
from opendbc.safety.tests import test_honda as th
from opendbc.safety.tests.test_honda import Btn
from opendbc.car.structs import CarParams
from opendbc.safety.tests.common import MAX_WRONG_COUNTERS


class _HondaAngleStandardTests:
  """
    The standard angle harness (common.AngleSteeringSafetyTest: test_rt_limits, test_angle_cmd_when_enabled's boundary
    sweep, test_angle_violation) for the Honda rule's own frame format: steering = v3 DRIVE 0x4C (build 0x15 never yields; YIELD 0x0C and 0x4D are blocked) with byte 3 = 0,
    STANDBY = 0x0D with target 0. Mixed into every Honda angle class; needs _start, _lim, _step, _v3_msg, _meas_msg.
  """

  def _reach(self, raw):
    """the measured angle panda can actually hold nearest raw (identity; the Accord's profile overrides it: one 0x14A count
    spans two linear counts away from centre)"""
    return raw

  def _wheel_within(self, target, step, toward):
    """a reachable wheel angle within step of target, as close to target - (step toward)"""
    for k in range(step + 1):
      w = self._reach(target - toward * (step - k))
      if abs(target - w) <= step:
        return w
    return self._reach(target)
  SWEEP_SPEEDS = (1.5, 3., 5., 8., 10., 12., 15., 20., 25., 30., 40.)   # the EPS jump table knots and the limit table's ends
  RT_MAX_MSGS = int(100 * common.RT_INTERVAL / 1e6 * 1.2 + 1)           # the standard's 1.2x buffer at 100 Hz: 31

  def _refresh(self, meas):
    self._rx(self._meas_msg(meas))

  def test_rt_limits(self):
    # the standard test_rt_limits at 100 Hz: steering frames per 250 ms window, all else valid (target = the wheel)
    for b2 in (0x4C,):
      self._start(0, 10.)
      for i in range(self.RT_MAX_MSGS * 2):
        self.assertEqual(i <= self.RT_MAX_MSGS, self._tx(self._v3_msg(0, b2)), (b2, i))
      # one under the interval does nothing (the wheel stays fresh: only the real-time window can block)
      self.safety.set_timer(1_000_000 + common.RT_INTERVAL - 1)
      self._refresh(0)
      for _ in range(5):
        self.assertFalse(self._tx(self._v3_msg(0, b2)))
      # at the interval one frame is still over the count, then the window starts over
      self.safety.set_timer(1_000_000 + common.RT_INTERVAL)
      self._refresh(0)
      self.assertFalse(self._tx(self._v3_msg(0, b2)))
      for _ in range(5):
        self.assertTrue(self._tx(self._v3_msg(0, b2)))

  def test_rt_sustained_stream_faster_than_100hz_blocked(self):
    # a 200 Hz stream moving by one step per frame (every frame inside the per-frame limits) is blocked in its window,
    # a 100 Hz stream of the same frames is never blocked
    for v in (3., 10., 20.):
      step = self._step(v) - 1
      for period_us, blocked in ((10_000, False), (5_000, True)):
        self._start(0, v)
        now, passed = 1_000_000, []
        for i in range(120):
          now += period_us
          self.safety.set_timer(now)
          self._refresh(0)
          passed.append(self._tx(self._v3_msg(step * (i % 2), 0x4C)))
        self.assertEqual(not all(passed), blocked, (v, period_us))
        if blocked:
          self.assertTrue(all(passed[:self.RT_MAX_MSGS]), v)         # up to the count it is a legal stream
          self.assertFalse(passed[self.RT_MAX_MSGS + 1], v)          # then the window blocks it

  def test_rt_window_counts_steering_across_standby(self):
    self._start(0, 10.)
    for _ in range(100):                                              # STANDBY frames are not counted
      self.assertTrue(self._tx(self._v3_msg(0, 0x0D)))
    for i in range(self.RT_MAX_MSGS + 1):                             # and never restart the count
      self.assertTrue(self._tx(self._v3_msg(0, 0x4C)), i)
      self.assertTrue(self._tx(self._v3_msg(0, 0x0D)), i)
    self.assertFalse(self._tx(self._v3_msg(0, 0x4C)))
    self.safety.set_controls_allowed(False)                           # neither does losing lateral
    self.assertFalse(self._tx(self._v3_msg(0, 0x4C)))
    self.safety.set_controls_allowed(True)
    self.assertFalse(self._tx(self._v3_msg(0, 0x4C)))

  def test_angle_cmd_boundary_sweep(self):
    # test_angle_cmd_when_enabled: at each speed, both signs: the step from the wheel and the 3.6 m/s^2 limit pass exactly
    # at their value and fail one count over (the limit's frame measured one step inside it)
    for v in self.SWEEP_SPEEDS:
      lim, step = self._lim(v), self._step(v)
      for sign in (1, -1):
        for meas in (0, sign * (lim // 3), sign * (lim - step)):
          meas = self._reach(meas)
          # the step boundary (inside the limit)
          for delta, ok in ((step, True), (step + 1, False), (-step, True), (-step - 1, False)):
            target = meas + delta
            if abs(target) > lim:
              continue
            self._start(meas, v)
            self.assertEqual(ok, self._tx(self._v3_msg(target, 0x4C)), (v, meas, target))
        # the limit boundary: the wheel one step inside it
        wheel = self._wheel_within(sign * lim, step, sign)
        if abs(sign * lim - wheel) > step:
          continue   # past what the EPS can report
        self._start(wheel, v)
        self.assertTrue(self._tx(self._v3_msg(sign * lim, 0x4C)), (v, sign))
        self._start(wheel, v)
        self.assertFalse(self._tx(self._v3_msg(sign * (lim + 1), 0x4C)), (v, sign))

  def test_angle_cmd_boundary_from_last_target(self):
    # the same step boundary from the last target (a second DRIVE frame), both frame types
    for v in self.SWEEP_SPEEDS:
      step = self._step(v)
      for b2 in (0x4C,):
        for last in (0, step, -step):
          self._start(0, v)
          self.assertTrue(self._tx(self._v3_msg(last, b2)), (v, last))
          self.assertTrue(self._tx(self._v3_msg(last + step, b2)), (v, last))
          self._start(0, v)
          self.assertTrue(self._tx(self._v3_msg(last, b2)), (v, last))
          self.assertFalse(self._tx(self._v3_msg(last + step + 1, b2)), (v, last))

  def test_angle_violation_blocked_until_reset(self):
    # test_angle_violation: after a violation the target is measured from the wheel again; the same target stays blocked
    # (it would have passed from the last target) until a non-steering frame resets, then it passes only near the wheel
    for v in (3., 10., 20.):
      step = self._step(v)
      for b2 in (0x4C,):
        self._start(0, v)
        self.assertTrue(self._tx(self._v3_msg(step, b2)))
        bad = 3 * step
        self.assertFalse(self._tx(self._v3_msg(bad, b2)), v)
        for _ in range(3):
          self.assertFalse(self._tx(self._v3_msg(bad, b2)), v)       # repeated: still blocked
        self.assertFalse(self._tx(self._v3_msg(2 * step + 1, b2)), v)
        self.assertTrue(self._tx(self._v3_msg(0x00, 0x0D)))           # reset
        self.assertFalse(self._tx(self._v3_msg(bad, b2)), v)
        self.assertTrue(self._tx(self._v3_msg(0, 0x0D)))
        self.assertTrue(self._tx(self._v3_msg(step, b2)), v)          # back within a step of the wheel
        self.assertTrue(self._tx(self._v3_msg(2 * step, b2)), v)


def _advance(test, dt_us=10_000):
  # one 100 Hz control frame later (the angle rule's real-time window counts steering frames per 250 ms); _start resets
  # the clock to 1 s
  test._now = getattr(test, "_now", 1_000_000) + dt_us
  test.safety.set_timer(test._now)


class TestHondaNidecClarityAngleSafety(_HondaAngleStandardTests, th.TestHondaNidecPcmSafety):
  """
    Clarity on the angle-mode EPS build (safety bit ANGLE, its row 11), protocol v3: 0xE4 bytes 0-1 are an angle target
    (the rack-linear 0x6A2 raw, 0.1 deg) in an angle frame (byte 2 bits 3:2 = 3 with the request bit 0; 0x4C DRIVE, YIELD
    0x0C is blocked); STANDBY (0x0D, target 0) while not steering; byte 3 always 0. 0x6A2 EPS_LINEAR_ANGLE is the RX check
    and the only measured angle. Every Nidec test still runs; the angle rule only tightens 0xE4.
  """
  DBC = "honda_clarity_hybrid_2018_can_generated"
  PROFILE = ANGLE_PROFILES[HONDA_CAR.HONDA_CLARITY]
  SAFETY_PARAM = HondaSafetyFlags.ANGLE | safety_param_bits(PROFILE)
  ANGLE_MAX_CAN = 5785    # panda's cap + 1 (0.1 deg)

  # EPS jump threshold (honda.h), speed m/s -> 0.1 deg per frame
  JUMP = ([0., 5., 8., 10., 12., 15., 20., 25., 30.], [40, 40, 31, 25, 19, 10, 10, 10, 10])

  @staticmethod
  def _b2(request, payload):
    # request and payload: a v3 DRIVE frame; neither: STANDBY; one alone: the retired v2 bits (bit 7 / bit 5), no marker
    if request and payload:
      return 0x4C
    if not request and not payload:
      return 0x0D
    return (0x80 if request else 0) | (0x20 if payload else 0)

  def _angle_msg(self, target, request=True, payload=True, byte3=0):
    b2 = self._b2(request, payload)
    values = {"STEER_TORQUE": target, "STEER_TORQUE_REQUEST": (b2 >> 7) & 1, "SET_ME_X00": b2 & 0x7F, "SET_ME_X00_2": byte3}
    return self.packer.make_can_msg_safety("STEERING_CONTROL", self.STEER_BUS, values)

  def _sender_msg(self, raw, sent):
    # what CarController sends from the sender's output (meps/protocol.py): DRIVE while steering, else STANDBY (never YIELD)
    return self._v3_msg(raw if sent else 0, 0x4C if sent else 0x0D)

  def _lin_msg(self, raw, counter=None, corrupt=False):
    values = {"LINEAR_ANGLE": -raw / 10., "PUBLISHED_ANGLE": -raw / 10.}
    if counter is not None:
      values["COUNTER"] = counter
    fix = (lambda m: (m[0], m[1][:7] + bytes([m[1][7] ^ 0x01]), m[2])) if corrupt else None
    return self.packer.make_can_msg_safety("EPS_LINEAR_ANGLE", self.PT_BUS, values, fix_checksum=fix)

  def _set_meas(self, raw, checksum_ok=True):
    for _ in range(6):
      self._rx(self._lin_msg(raw, corrupt=not checksum_ok))

  def _set_published(self, raw):
    for _ in range(6):
      self._rx(self.packer.make_can_msg_safety("STEERING_SENSORS", self.PT_BUS, {"STEER_ANGLE": -raw / 10.}))

  def _set_speed(self, v_ms):
    for _ in range(6):
      self._rx(self._speed_msg(v_ms * 3.6))

  def _meas_msg(self, raw):
    return self._lin_msg(raw)

  def _std(self, v_ms):
    # the vehicle-model 3.6 m/s^2 angle, deg (lateral.h get_angle_from_curvature), capped at 578.4
    return vm_angle_limit(v_ms, self.PROFILE)

  def _v3_msg(self, target, b2):
    # protocol v3: byte 2 = DRIVE 0x4C or STANDBY 0x0D (any other value is for the blocked cases), request 0, byte 3 0
    values = {"STEER_TORQUE": target, "STEER_TORQUE_REQUEST": (b2 >> 7) & 1, "SET_ME_X00": b2 & 0x7F, "SET_ME_X00_2": 0}
    return self.packer.make_can_msg_safety("STEERING_CONTROL", self.STEER_BUS, values)

  def test_v3_standby_always_allowed_and_angle_frames_need_lateral(self):
    for allowed in (False, True):
      self.safety.set_controls_allowed(allowed)
      self.assertTrue(self._tx(self._v3_msg(0, 0x0D)))
      self.assertFalse(self._tx(self._v3_msg(0, 0x4D)))          # only 0x0D is STANDBY
      self.assertFalse(self._tx(self._v3_msg(10, 0x0D)))         # STANDBY carries no target
    self.safety.set_controls_allowed(False)
    for b2 in (0x4C,):
      self.assertFalse(self._tx(self._v3_msg(0, b2)), b2)          # no angle frame without lateral, even target 0

  def test_v3_malformed_marker_blocked(self):
    self._start(0, 20.)
    for b2 in (0x0E, 0x0F, 0x1C, 0x2C, 0x3C, 0x5C, 0x8C, 0xCC, 0x8D):
      self.assertFalse(self._tx(self._v3_msg(0, b2)), hex(b2))

  def test_v3_byte3_must_be_zero(self):
    self._start(0, 20.)
    values = {"STEER_TORQUE": 0, "STEER_TORQUE_REQUEST": 0, "SET_ME_X00": 0x4C, "SET_ME_X00_2": 0xF1}
    self.assertFalse(self._tx(self.packer.make_can_msg_safety("STEERING_CONTROL", self.STEER_BUS, values)))

  def test_v3_angle_frames_get_the_angle_rule(self):
    for b2 in (0x4C,):
      self._start(0, 20.)
      step = self._step(20.)
      self.assertTrue(self._tx(self._v3_msg(0, 0x0D)))             # not steering: the next target starts from the wheel
      self.assertTrue(self._tx(self._v3_msg(0, b2)))
      self.assertTrue(self._tx(self._v3_msg(step, b2)))
      self.assertFalse(self._tx(self._v3_msg(step + 2 * step + 1, b2)), b2)   # over one jerk step
      self.assertFalse(self._tx(self._v3_msg(self._lim(20.) + 10, b2)))       # over the 3.6 m/s^2 angle

  def _alim(self, v_ms):
    from opendbc.car.honda.meps import angle_mode as cam
    return cam.angle_limit(v_ms, self.PROFILE)

  def _sender(self):
    from opendbc.car.honda.meps import angle_mode as cam
    return cam.AngleModeSender(self.PROFILE)

  def _lim(self, v_ms):
    # panda's 3.6 m/s^2 angle at speed - 1 m/s (0.1 deg), the same function the sender uses at its own speed
    return int(self._std(max(v_ms - 1., 1.)) * 10 + 1)

  def _step(self, v_ms):
    s = max(v_ms - 1., 1.)
    return int(min(self._std(s) * 10 / 100., float(np.interp(s, *self.JUMP))) + 1)

  def _start(self, meas=0, v_ms=10., allowed=True):
    self._now = 1_000_000
    self.safety.set_controls_allowed(True)
    for t in (0, 1_000_000):                                         # a steering frame past the interval opens a new real-time window
      self.safety.set_timer(t)
      self._tx(self._v3_msg(0, 0x4C))
    self.safety.set_controls_allowed(allowed)
    self._set_speed(v_ms)
    self._set_meas(meas)
    self.assertTrue(self._tx(self._angle_msg(0, False, False)))   # not steering: the next target starts from the wheel
    self.safety.set_controls_allowed(allowed)

  def test_angle_frames_need_lateral(self):
    # the audit's case: a target of 0 with request + payload is "steer to centre", not "no torque"
    self._start(allowed=False)
    for target, request, payload in ((0, True, True), (0, True, False), (0, False, True), (100, False, False), (100, True, True)):
      self.assertFalse(self._tx(self._angle_msg(target, request, payload)), (target, request, payload))
    self.assertTrue(self._tx(self._angle_msg(0, False, False)))      # STANDBY
    self.assertFalse(self._tx(self._angle_msg(0, False, False, byte3=0xF1)))   # byte 3 is always 0

  def test_inactive_frame_is_standby_or_zero(self):
    self._start()
    self.assertFalse(self._tx(self._angle_msg(0, True, False)))      # the request bit
    self.assertFalse(self._tx(self._angle_msg(0, False, True)))      # the retired payload bit
    self.assertFalse(self._tx(self._angle_msg(100, False, False)))   # STANDBY carries no target
    self.assertTrue(self._tx(self._angle_msg(0, False, False)))
    self.assertTrue(self._tx(self._v3_msg(0, 0x00)))                 # an all-zero frame (no marker) passes too
    self.assertFalse(self._tx(self._v3_msg(100, 0x00)))              # a torque word on an angle car

  def test_first_target_within_one_step_of_the_wheel(self):
    for v in (3., 10., 21.):
      step = self._step(v)
      for meas in (-100, 0, 150):
        meas = self._reach(meas)
        for offset, ok in ((0, True), (step, True), (-step, True), (step + 1, False), (-step - 1, False), (900, False)):
          self._start(meas, v)
          self.assertEqual(ok, self._tx(self._angle_msg(meas + offset)), (v, meas, offset))

  def test_step_limit_by_speed(self):
    for v in (0., 3., 6., 9., 11., 13., 16., 21., 31., 40.):
      step = self._step(v)
      for sign in (1, -1):
        self._start(0, v)
        self.assertTrue(self._tx(self._angle_msg(0)))
        self.assertTrue(self._tx(self._angle_msg(sign * step)), (v, step))
        self.assertFalse(self._tx(self._angle_msg(sign * (2 * step + 1))), (v, step))
        # after a violation the last target is the measured angle: the next one starts from the wheel
        self.assertFalse(self._tx(self._angle_msg(sign * (step + 1))))
        self.assertTrue(self._tx(self._angle_msg(sign * step)))

  def test_jerk_step_is_the_standard_rate(self):
    # 3.6 m/s^3 = the 3.6 m/s^2 angle per second; at 21 m/s (panda speed 20) that is 28.7 deg/s, 0.287 deg per frame
    self.assertEqual(self._step(21.), 3)
    self.assertEqual(self._step(3.), 41)    # low speed: the EPS jump threshold (4 deg/frame) is tighter

  def test_lateral_accel_limit(self):
    # absolute: no exemption for moving back in or for an engage at the wheel
    for v in (1., 2., 6., 11., 17., 21., 31., 40.):
      lim = self._lim(v)
      self.assertLessEqual(lim, self.ANGLE_MAX_CAN)
      for b2 in (0x4C,):
        wheel = self._wheel_within(lim, self._step(v), 1)
        if abs(lim - wheel) > self._step(v):
          continue   # past what the EPS can report
        self._start(wheel, v)
        self.assertTrue(self._tx(self._v3_msg(lim, b2)), (v, lim))
        self.assertFalse(self._tx(self._v3_msg(lim + 1, b2)), (v, lim))
        self._start(-lim - 5, v)
        self.assertFalse(self._tx(self._v3_msg(-lim - 5, b2)), (v, lim))   # engage beyond the limit
        self.assertFalse(self._tx(self._v3_msg(-lim - 2, b2)), (v, lim))   # moving back in, still beyond

  def test_limit_numbers(self):
    # row 11 (the Clarity's measured SR 17.38, wheelbase 2.75, slip -0.00049; near its old table rule 5-30 m/s, see
    # test_angle_profiles.py): 29.4 deg at 20 m/s, 15.7 at 30, 103.1 at 10, 397.9 at 5; capped at 578.4 deg
    self.assertEqual(self.PROFILE.index, 11)
    self.assertEqual(self._lim(21.), 294)
    self.assertEqual(self._lim(31.), 158)
    self.assertEqual(self._lim(11.), 1031)
    self.assertEqual(self._lim(6.), 3980)
    self.assertEqual(self._lim(2.), 5785)

  def test_held_target_as_the_limit_shrinks(self):
    lim10 = self._lim(10.)
    self._start(lim10 - 5, 10.)
    for _ in range(200):
      _advance(self)
      self._rx(self._meas_msg(lim10 - 5))
      self.assertTrue(self._tx(self._angle_msg(lim10 - 5)))
    self._set_speed(30.)
    self._set_meas(lim10 - 5)
    self.assertFalse(self._tx(self._angle_msg(lim10 - 5)))

  def test_drift_never_passes_the_limit(self):
    # closed loop: the wheel follows every target that passes; a target drifting at the jerk step goes no further
    # than the limit, and blocked frames never let it restart beyond it (review R-1)
    v = 21.
    lim, step = self._lim(v), self._step(v)
    self._start(0, v)
    target = wheel = 0
    for _ in range(300):
      target += step - 1
      _advance(self)
      if self._tx(self._angle_msg(target)):
        wheel = target
      else:
        target = wheel
      self._set_meas(wheel)
    self.assertLessEqual(wheel, lim)
    self.assertGreater(wheel, lim - step)

  def test_stale_or_invalid_measured_angle(self):
    self._start(100)
    self.safety.set_timer(1_000_000 + 50_000)
    self.assertTrue(self._tx(self._angle_msg(100)))
    self.safety.set_timer(1_000_000 + 50_001)
    self.assertFalse(self._tx(self._angle_msg(100)))
    self.assertTrue(self._tx(self._angle_msg(0, False, False)))
    # a 0x6A2 with a bad checksum fails its RX check: it neither refreshes nor moves the measured angle
    self._set_meas(500, checksum_ok=False)
    self.safety.set_controls_allowed(True)
    self.assertFalse(self._tx(self._angle_msg(500)))
    self._set_meas(500)
    self.safety.set_controls_allowed(True)
    self.assertTrue(self._tx(self._angle_msg(0, False, False)))
    self.assertTrue(self._tx(self._angle_msg(500)))

  def test_sender_at_its_clamp_passes(self):
    # openpilot's own sender asked for more than its clamp, with the wheel at the last target: panda must pass every frame
    from opendbc.car.honda.meps import angle_mode as cam
    for v in (3., 10., 15., 20., 30., 40.):
      for sign in (1., -1.):
        self._start(0, v)
        sender, meas = self._sender(), 0
        desired = sign * 1.2 * self._std(v)   # op degrees; raw = -10 x deg
        for i in range(600):
          raw, req = sender.update(True, desired, -meas / 10., v, True, 0.0, cam.ENGAGE_S)
          _advance(self)
          self.assertTrue(self._tx(self._sender_msg(raw, req)), (v, i, raw))
          meas = raw
          self._set_meas(meas)
        self.assertGreater(abs(raw), 0.98 * self._alim(v) * 10, v)   # it reached the clamp

  def test_sender_through_an_override_passes(self):
    # build 0x15 never yields: the sender keeps sending DRIVE with the plan as the target while the driver turns the wheel away
    # at 350 deg/s, holds it there (past panda's 3.6 m/s^2 angle too) and unwinds after the release; panda passes every frame
    from opendbc.car.honda.meps import angle_mode as cam
    for v in (2.2, 10., 20.):
      self._start(0, v)
      sender, wheel, plan = self._sender(), 0., 0.5 * self._alim(v)
      for i in range(1000):
        pressed = 100 <= i < 400
        if pressed:
          wheel = min(wheel + 3.5, 450.)                  # the driver turns away
        elif i < 600:
          wheel *= 0.98                                   # released: the driver unwinds
        else:
          wheel += 0.2 * (sender.out_angle - wheel)       # the wheel follows the target
        self._set_meas(int(-10 * wheel))
        raw, req = sender.update(True, plan, wheel, v, True, 0., cam.ENGAGE_FADE_S)
        _advance(self)
        self.assertTrue(req)
        self.assertTrue(self._tx(self._sender_msg(raw, req)), (v, i, raw, wheel))
      self.assertAlmostEqual(raw / -10., plan, delta=0.06)   # still the plan after the release

  def test_yield_frames_are_blocked(self):
    # build 0x15 never sends YIELD (byte 2 = 0x0C): panda blocks it, with or without lateral, any target, in the middle of a
    # DRIVE stream too; the next DRIVE frame then has to start from the wheel again
    v = 10.
    step = self._step(v)
    self.safety.set_controls_allowed(False)
    for target in (0, step, -step, 123):
      self.assertFalse(self._tx(self._v3_msg(target, 0x0C)), target)
    self._start(0, v)
    for target in (0, step, -step, 2 * step, self._lim(v)):
      self.assertFalse(self._tx(self._v3_msg(target, 0x0C)), target)
    self._start(0, v)
    self.assertTrue(self._tx(self._v3_msg(0, 0x4C)))
    self.assertTrue(self._tx(self._v3_msg(step, 0x4C)))
    self.assertFalse(self._tx(self._v3_msg(step, 0x0C)))         # YIELD in the stream: even at the last target
    self.assertFalse(self._tx(self._v3_msg(0, 0x0C)))            # even at the wheel
    self.assertTrue(self._tx(self._v3_msg(0, 0x0D)))             # STANDBY resets, then DRIVE from the wheel passes
    self.assertTrue(self._tx(self._v3_msg(0, 0x4C)))

  def test_first_target_window_is_the_recent_wheel_samples(self):
    # from the wheel = within one step of any of the last 6 0x6A2 samples (the standard's inactive check window)
    v = 21.
    step = self._step(v)
    self._start(0, v)
    for meas in (0, 30, 60, 90, 120, 150):      # wheel moving 3 deg per sample
      self._rx(self._meas_msg(meas))
    for target, ok in ((-step, True), (150 + step, True), (75, True), (-step - 1, False), (150 + step + 1, False)):
      self.assertTrue(self._tx(self._angle_msg(0, False, False)))
      self.assertEqual(self._tx(self._angle_msg(target)), ok, target)

  def test_sender_engage_with_the_wheel_moving(self):
    # review Q-1: the request rises while the wheel is turning; openpilot sees the angle 1-2 frames late (carState is
    # 10-20 ms older than the newest 0x6A2). After 0.3 s the wheel follows what passes. Every frame must pass.
    for v in (10., 20., 30.):
      for rate in (20., 60.):
        for lag in (1, 2):
          self._start(0, v)
          sender, hist, wheel = self._sender(), [0.] * 3, 0.
          for i in range(130):
            if i < 30:
              wheel += rate * 0.01
            hist = [wheel] + hist[:2]
            # one 0x6A2 per 10 ms frame, as on the car
            self._rx(self._meas_msg(round(10 * wheel)))
            raw, req = sender.update(True, 0., hist[lag], v, True, rate if i < 30 else 0., 0.)
            _advance(self)
            self.assertTrue(self._tx(self._sender_msg(raw, req)), (v, rate, lag, i))
            if i >= 30:
              wheel = raw / -10.

  def test_sender_waits_for_the_wheel_inside_the_limit(self):
    # review Q-2: engaging in a tight turn with the wheel beyond the 3.6 m/s^2 angle: openpilot holds the request
    # down (STANDBY frames, which pass) until the wheel comes inside, then engages at the wheel
    for v, start in ((8., 180.), (7., 230.), (12., 80.)):
      lim = self._std(v)
      start = max(start, 1.05 * lim)          # beyond the limit in this class's units
      self.assertGreater(start, lim)
      self._start(0, v)
      sender, wheel, engaged = self._sender(), start, False
      for i in range(400):
        wheel = max(wheel - 0.5, 0.5 * lim)     # the driver unwinds at 50 deg/s
        self._set_meas(int(-10 * wheel))
        raw, req = sender.update(True, 0.5 * lim, wheel, v, True, -50., 0.)
        _advance(self)
        self.assertTrue(self._tx(self._sender_msg(raw, req)), (v, i, wheel, raw))
        if req:
          self.assertLessEqual(abs(raw) / 10., lim + 0.06)
        else:
          self.assertGreater(wheel, lim)
        engaged = engaged or req
      self.assertTrue(engaged)

  def test_protocol_v2_frames_are_blocked(self):
    # protocol v2 (request + payload bit, byte 3 MODE / AUTH) is retired: never allowed, even at the wheel with lateral on
    def frame(target, request, payload, byte3):
      values = {"STEER_TORQUE": target, "STEER_TORQUE_REQUEST": request, "SET_ME_X00": 0x20 if payload else 0, "SET_ME_X00_2": byte3}
      return self.packer.make_can_msg_safety("STEERING_CONTROL", self.STEER_BUS, values)
    for b3 in (0x01, 0x71, 0xF1, 0x00):
      self._start(0, 21.)
      self.assertFalse(self._tx(frame(0, True, True, b3)), hex(b3))            # v2 angle frame at the wheel
      self.assertFalse(self._tx(frame(0, True, False, b3)), hex(b3))           # request alone
      self.assertEqual(self._tx(frame(0, False, False, b3)), b3 == 0, hex(b3))   # v2 idle: only with byte 3 zero

  def test_no_measured_angle_after_init(self):
    self.safety.set_timer(1_000_000)
    self.safety.set_controls_allowed(True)
    self._set_speed(10.)
    self.assertFalse(self._tx(self._angle_msg(0)))

  def test_published_angle_does_not_feed(self):
    # 0x14A (the published, VGR angle) never stands in for 0x6A2: it neither moves nor refreshes the measured window
    self._start(0, 10.)
    self._set_published(900)
    self.assertFalse(self._tx(self._angle_msg(900)))
    self.assertTrue(self._tx(self._angle_msg(0, False, False)))
    self.assertTrue(self._tx(self._angle_msg(0)))
    self._start(100, 10.)
    self.safety.set_timer(1_000_000 + 50_000)
    self.assertTrue(self._tx(self._angle_msg(100)))
    self.safety.set_timer(1_000_000 + 50_001)
    self._set_published(100)
    self.assertFalse(self._tx(self._angle_msg(100)))

  def test_angle_bit_needs_the_linear_angle(self):
    # with the angle bit, 0x6A2 is an RX check: a bad checksum fails it, and an EPS that never sends it never steers
    self.assertTrue(self._rx(self._lin_msg(0)))
    self.assertFalse(self._rx(self._lin_msg(0, corrupt=True)))

  def test_profile_zero_never_steers(self):
    # the angle bit with profile 0 on Nidec has no row (profile 0 is the Accord angle-loop rule, Bosch only): no DRIVE frame
    self.safety.set_safety_hooks(self.SAFETY_MODEL, HondaSafetyFlags.ANGLE)
    self._start(0, 10.)
    self.assertFalse(self._tx(self._angle_msg(0)))
    self.assertTrue(self._tx(self._angle_msg(0, False, False)))


class TestHondaBoschAltBrakeLinearAngleSafety(_HondaAngleStandardTests, th.HondaPcmEnableBase, th.TestHondaBoschAltBrakeSafetyBase):
  """
    A linear-angle profile (row 1) on the Bosch alt-brake hooks: the Clarity 0xE4 angle frame and rules on Bosch.
    0x6A2 EPS_LINEAR_ANGLE on the powertrain bus is an RX check and the only measured angle, linear from the start; the
    3.6 m/s^2 angle is the standard vehicle model at the on-center ratio. Every Bosch alt-brake test still runs. (The RDX
    itself is on its carry row 10: TestHondaBoschRdxCarryAngleSafety.)
  """
  DBC = "acura_rdx_2020_can_generated"
  PROFILE = ANGLE_PROFILES[HONDA_CAR.HONDA_CRV_5G]
  SAFETY_PARAM = HondaSafetyFlags.ALT_BRAKE | HondaSafetyFlags.ANGLE | safety_param_bits(PROFILE)
  ANGLE_MAX_CAN = 5785
  JUMP = TestHondaNidecClarityAngleSafety.JUMP

  def _raw_e4(self, target, b2, byte3=0):
    # built raw: Bosch's STEERING_CONTROL has no signal for the retired payload bit (byte 2 bit 5)
    from opendbc.car.honda.hondacan import honda_checksum
    t = target & 0xFFFF
    dat = bytearray([t >> 8, t & 0xFF, b2, byte3, 0])
    dat[4] = honda_checksum(0xE4, None, dat)
    return libsafety_py.make_CANPacket(0xE4, self.STEER_BUS, bytes(dat))

  def _angle_msg(self, target, request=True, payload=True, byte3=0):
    return self._raw_e4(target, TestHondaNidecClarityAngleSafety._b2(request, payload), byte3)

  def _v3_msg(self, target, b2):
    return self._raw_e4(target, b2)

  def _lin_msg(self, raw, corrupt=False):
    # EPS_LINEAR_ANGLE, built raw (not every platform DBC has it): bytes 0-1 linear, 2-3 published, counter in byte 7
    from opendbc.car.honda.hondacan import honda_checksum
    self._lin_counter = (getattr(self, "_lin_counter", -1) + 1) & 3
    w = raw & 0xFFFF
    dat = bytearray([w >> 8, w & 0xFF, w >> 8, w & 0xFF, 0, 0, 1, self._lin_counter << 4])
    dat[7] |= honda_checksum(0x6A2, None, dat) ^ (0x01 if corrupt else 0)
    return libsafety_py.make_CANPacket(0x6A2, self.PT_BUS, bytes(dat))

  def _set_meas(self, raw, checksum_ok=True):
    for _ in range(6):
      self._rx(self._lin_msg(raw, corrupt=not checksum_ok))

  def _meas_msg(self, raw):
    return self._lin_msg(raw)

  _set_speed = TestHondaNidecClarityAngleSafety._set_speed
  _start = TestHondaNidecClarityAngleSafety._start
  _lim = TestHondaNidecClarityAngleSafety._lim

  def _std(self, v_ms):
    # the vehicle-model 3.6 m/s^2 angle, deg (lateral.h get_angle_from_curvature), capped at 578.4
    return vm_angle_limit(v_ms, self.PROFILE)

  def _step(self, v_ms):
    s = max(v_ms - 1., 1.)
    return int(min(self._std(s) * 10 / 100., float(np.interp(s, *self.JUMP))) + 1)

  test_angle_frames_need_lateral = TestHondaNidecClarityAngleSafety.test_angle_frames_need_lateral
  test_inactive_frame_is_standby_or_zero = TestHondaNidecClarityAngleSafety.test_inactive_frame_is_standby_or_zero
  test_first_target_within_one_step_of_the_wheel = TestHondaNidecClarityAngleSafety.test_first_target_within_one_step_of_the_wheel
  test_step_limit_by_speed = TestHondaNidecClarityAngleSafety.test_step_limit_by_speed
  test_lateral_accel_limit = TestHondaNidecClarityAngleSafety.test_lateral_accel_limit
  test_held_target_as_the_limit_shrinks = TestHondaNidecClarityAngleSafety.test_held_target_as_the_limit_shrinks
  test_drift_never_passes_the_limit = TestHondaNidecClarityAngleSafety.test_drift_never_passes_the_limit
  test_stale_or_invalid_measured_angle = TestHondaNidecClarityAngleSafety.test_stale_or_invalid_measured_angle
  test_first_target_window_is_the_recent_wheel_samples = TestHondaNidecClarityAngleSafety.test_first_target_window_is_the_recent_wheel_samples
  test_no_measured_angle_after_init = TestHondaNidecClarityAngleSafety.test_no_measured_angle_after_init

  def test_protocol_v2_frames_are_blocked(self):
    # protocol v2 (request + payload bit, byte 3 MODE / AUTH) is retired: never allowed, even at the wheel with lateral on
    for b3 in (0x01, 0x81, 0xF1, 0x00):
      self._start(0, 21.)
      self.assertFalse(self._tx(self._raw_e4(0, 0xA0, b3)), hex(b3))
      self.assertFalse(self._tx(self._raw_e4(0, 0x80, b3)), hex(b3))
      self.assertEqual(self._tx(self._raw_e4(0, 0x00, b3)), b3 == 0, hex(b3))

  def test_limit_numbers(self):
    # row 1 (CR-V 5G measured model, shared with the RDX and Insight): 29.2 deg at 20 m/s, 16.9 at 30, 96.0 at 10; capped at 578.4
    self.assertEqual(self._lim(21.), 293)
    self.assertEqual(self._lim(31.), 169)
    self.assertEqual(self._lim(11.), 961)
    self.assertEqual(self._lim(2.), 5785)

  def test_jerk_step_is_the_standard_rate(self):
    self.assertEqual(self._step(21.), 3)   # row 1: the 29.2 deg 3.6 m/s^2 angle per second at panda speed 20, 0.29 deg/frame
    self.assertEqual(self._step(3.), 41)

  def test_other_angle_messages_do_not_feed(self):
    # neither the column sensor 0x156 nor a 0x14A (which this EPS never sends) stands in for 0x6A2
    from opendbc.car.honda.hondacan import honda_checksum
    dat = bytearray(8)
    dat[7] = honda_checksum(0x14A, None, dat)
    for msg in (self.packer.make_can_msg_safety("STEERING_SENSORS", self.PT_BUS, {"STEER_ANGLE": -10.}),
                libsafety_py.make_CANPacket(0x14A, self.PT_BUS, bytes(dat))):
      self._start(0, 10.)
      self.safety.set_timer(1_000_000 + 50_001)
      for _ in range(6):
        self._rx(msg)
      self.assertFalse(self._tx(self._angle_msg(0)))

  def test_profile_without_a_row_never_steers(self):
    # Bosch angle mode is always a profile: 12..15 have no row and row 9 is reserved
    for profile in (9, 12, 15):
      param = HondaSafetyFlags.ALT_BRAKE | HondaSafetyFlags.ANGLE | ((profile & 7) << ANGLE_PROFILE_SHIFT) | (256 if profile & 8 else 0)
      self.safety.set_safety_hooks(self.SAFETY_MODEL, param)
      self._start(0, 10.)
      self.assertFalse(self._tx(self._angle_msg(0)), profile)
      self.assertTrue(self._tx(self._angle_msg(0, False, False)), profile)
    # the angle bit with no profile on a classic Bosch base config is the Accord angle-loop rule (ACCORD_ANGLE, the same
    # bit): not our angle mode, so no protocol v3 frame at all, not even STANDBY
    self.safety.set_safety_hooks(self.SAFETY_MODEL, HondaSafetyFlags.ALT_BRAKE | HondaSafetyFlags.ANGLE)
    self.safety.set_timer(1_000_000)
    self.safety.set_controls_allowed(True)
    self._set_speed(10.)
    self.assertFalse(self._tx(self._angle_msg(0)))
    self.assertFalse(self._tx(self._angle_msg(0, False, False)))

  def test_angle_bit_needs_the_linear_angle(self):
    # with the angle bit, 0x6A2 is an RX check: a bad checksum fails it
    self.assertTrue(self._rx(self._lin_msg(0)))
    self.assertFalse(self._rx(self._lin_msg(0, corrupt=True)))


class TestHondaBoschRdxCarryAngleSafety(TestHondaBoschAltBrakeLinearAngleSafety):
  """
    RDX 3G (TJB carry build carry2, row 10): the RDX gateway drops 0x6A2, so the EPS carries the low byte of the same
    LINEAR_ANGLE word in 9 bits of every 0x18F STEER_STATUS and the high bits come from 0x156 through the rack's ratio map
    (honda.h HONDA_ANGLE_PROFILE_CARRY, opendbc car/honda/meps/carry_18f.py). 0x18F is the RX check and its resolved samples
    are the only measured angle. Every rule test of the 0x6A2 profile runs again with the measured angle sent as 0x156 +
    0x18F carry frames.
  """
  PROFILE = ANGLE_PROFILES[HONDA_CAR.ACURA_RDX_3G]
  SAFETY_PARAM = HondaSafetyFlags.ALT_BRAKE | HondaSafetyFlags.ANGLE | safety_param_bits(PROFILE)

  def _f18f(self, p, marker=True, corrupt=False):
    # STEER_STATUS, 7 bytes, built raw: P bits 2:0 in byte 4, 6:3 in byte 5 high nibble, 7 in byte 6 bit 6; marker byte 6 bit 7
    from opendbc.car.honda.hondacan import honda_checksum
    self._c18 = (getattr(self, "_c18", -1) + 1) & 3
    dat = bytearray([0, 0, 0, 0, p & 7, ((p >> 3) & 0xF) << 4, (int(marker) << 7) | (((p >> 7) & 1) << 6) | (self._c18 << 4)])
    dat[6] |= honda_checksum(0x18F, None, dat) ^ (0x01 if corrupt else 0)
    return libsafety_py.make_CANPacket(0x18F, self.PT_BUS, bytes(dat))

  def _s156(self, raw156, corrupt=False):
    fix = (lambda m: (m[0], m[1][:5] + bytes([m[1][5] ^ 0x01]), m[2])) if corrupt else None
    return self.packer.make_can_msg_safety("STEERING_SENSORS", self.PT_BUS, {"STEER_ANGLE": raw156 * -0.1}, fix_checksum=fix)

  @staticmethod
  def _inv156(raw):
    # a 0x156 raw whose G resolves to raw (the carry receiver's map, inverted by search)
    from opendbc.car.honda.meps import carry_18f as cy
    a = abs(raw)   # past the last knot the map extends its last segment (the generic tests go past lock, to the 578.4 deg cap)
    k = (cy.G_BP[-1] - cy.G_BP[-2]) / (cy.G_LIN[-1] - cy.G_LIN[-2])
    guess = int(np.sign(raw) * (np.interp(a, cy.G_LIN, cy.G_BP) if a <= cy.G_LIN[-1] else cy.G_BP[-1] + (a - cy.G_LIN[-1]) * k))
    for d in range(0, 40):
      for c in (guess + d, guess - d):
        if cy.resolve(raw & 0xFF, c) == raw:
          return c
    raise AssertionError(raw)

  def _carry(self, raw, marker=True, corrupt=False, raw156=None):
    self._rx(self._s156(self._inv156(raw) if raw156 is None else raw156))
    return self._f18f(raw & 0xFF, marker, corrupt)

  def _walk(self, raw):
    # a real wheel moves <= 12.8 deg per 10 ms frame (the slip filter): walk there in 10 deg steps from the last sample sent
    last = getattr(self, "_last_raw", 0)
    while abs(raw - last) > 100:
      last += 100 if raw > last else -100
      self._rx(self._carry(last))
    self._last_raw = raw

  def _set_meas(self, raw, checksum_ok=True):
    if checksum_ok:
      self._walk(raw)
    for _ in range(6):
      self._rx(self._carry(raw, corrupt=not checksum_ok))

  def _meas_msg(self, raw):
    self._walk(raw)
    return self._carry(raw)

  def setUp(self):
    self._last_raw = 0
    super().setUp()

  def _window(self):
    return self.safety.get_angle_meas_min(), self.safety.get_angle_meas_max()

  def test_limit_numbers(self):
    # row 10 (the RDX's own measured model, 16.79 / 2.75 / -0.00077)
    self.assertEqual(self.PROFILE.index, 10)
    self.assertEqual((self._lim(11.), self._lim(21.), self._lim(31.)), (1023, 311, 179))   # 102.2, 31.0, 17.8 deg
    self.assertEqual(self._lim(2.), 5785)

  def test_jerk_step_is_the_standard_rate(self):
    self.assertEqual(self._step(3.), 41)

  def test_angle_bit_needs_the_linear_angle(self):
    # 0x18F is the RX check: a bad checksum fails it
    self.assertTrue(self._rx(self._f18f(0)))
    self.assertFalse(self._rx(self._f18f(0, corrupt=True)))

  def test_resolution_is_exact(self):
    # low byte from 0x18F, high bits from 0x156 through the map: the exact word, both signs, out to lock
    for raw in (0, 1, -1, 127, 128, 255, 256, -256, 1000, -1000, 2999, 4687, -4687):
      self._start(0, 10.)
      for _ in range(6):
        self._rx(self._carry(raw if abs(raw) < 128 else 0))
      steps = list(range(0, raw, 100 if raw > 0 else -100)) + [raw]   # a wheel moving <= 10 deg per frame
      for r in steps:
        self._rx(self._carry(r))
      for _ in range(6):
        self._rx(self._carry(raw))
      self.assertEqual(self._window(), (raw, raw), raw)

  def test_any_156_within_the_window_resolves_the_same(self):
    # the column angle only has to be within 12.8 deg of the linear angle (the map error is <= 7.5 deg on the car)
    from opendbc.car.honda.meps import carry_18f as cy
    for raw in (0, 500, -2000, 4000):
      base = self._inv156(raw)
      for off in (-60, -30, 30, 60):
        self._start(0, 10.)
        if abs(cy.g_raw(base + off) - raw) >= 128:
          continue
        for _ in range(6):
          self._rx(self._carry(raw, raw156=base + off))
        if abs(raw) < 128:
          self.assertEqual(self._window(), (raw, raw), (raw, off))

  def test_no_carry_is_no_sample(self):
    # marker 0 (stock frame, angle mode not reached, reference not latched): no measured angle, so no steering
    self._start(0, 10.)
    self.safety.set_timer(1_000_000 + 50_001)
    for _ in range(6):
      self._rx(self._carry(0, marker=False))
    self.assertFalse(self._tx(self._angle_msg(0)))

  def test_stale_156_is_no_sample(self):
    # a carry frame needs a 0x156 no older than 20 ms
    self._start(0, 10.)
    t = 1_000_000 + 50_001
    self.safety.set_timer(t)
    self._rx(self._s156(0))
    self.safety.set_timer(t + 20_001)
    self._rx(self._f18f(0))
    self.assertFalse(self._tx(self._angle_msg(0)))
    self._rx(self._s156(0))
    self._rx(self._f18f(0))
    self.assertTrue(self._tx(self._angle_msg(0)))

  def test_angle_bit_needs_the_column_angle(self):
    # 0x156 is an RX check in this profile: a bad checksum fails it
    self.assertTrue(self._rx(self._s156(0)))
    self.assertFalse(self._rx(self._s156(0, corrupt=True)))

  def test_resolution_slip_is_dropped(self):
    # 0x156 far enough off that the nearest value is 25.6 deg away from the last sample: dropped, re-resolved next frame
    self._start(0, 10.)
    self._rx(self._carry(0, raw156=self._inv156(200)))   # resolves to 256: a 25.6 deg jump in 10 ms
    self.assertEqual(self._window(), (0, 0))
    self._rx(self._carry(0))
    self.assertEqual(self._window(), (0, 0))

  def test_carry_with_stock_aol(self):
    # stock AOL (alternative experience 32) installs its own 0x18F EPS check; the carry rides on it (no second 0x18F check)
    self.safety.set_alternative_experience(32)
    self.safety.set_safety_hooks(self.SAFETY_MODEL, self.SAFETY_PARAM)
    self._last_raw = 0
    for raw in (0, 50, -300):
      self._start(0, 10.)
      self._set_meas(raw)
      self.assertEqual(self._window(), (raw, raw), raw)
    self.safety.set_alternative_experience(0)

  def test_other_angle_messages_do_not_feed(self):
    # 0x6A2 (if the gateway ever passed it), 0x156 alone and a stock (unmarked) 0x18F never feed the angle
    from opendbc.car.honda.hondacan import honda_checksum
    lin = bytearray([0, 0, 0, 0, 0, 0, 1, 0])
    lin[7] = honda_checksum(0x6A2, None, lin)
    for msgs in ([libsafety_py.make_CANPacket(0x6A2, self.PT_BUS, bytes(lin))], [self._s156(0)],
                 [self._s156(0), self._f18f(0, marker=False)]):
      self._start(0, 10.)
      self.safety.set_timer(1_000_000 + 50_001)
      for _ in range(6):
        for m in msgs:
          self._rx(m)
      self.assertFalse(self._tx(self._angle_msg(0)))


class TestHondaNidecProfileAngleSafety(_HondaAngleStandardTests, th.TestHondaNidecPcmSafety):
  """
    A Nidec platform on a linear-angle profile: the same rule as the Bosch RDX row (0x6A2 the RX check, the vehicle
    model), on the Nidec hooks. Uses row 1 as the example profile. Every Nidec PCM test still runs.
  """
  PROFILE = ANGLE_PROFILES[HONDA_CAR.HONDA_CRV_5G]
  SAFETY_PARAM = HondaSafetyFlags.ANGLE | safety_param_bits(PROFILE)
  ANGLE_MAX_CAN = 5785
  JUMP = TestHondaNidecClarityAngleSafety.JUMP
  _angle_msg = TestHondaBoschAltBrakeLinearAngleSafety._angle_msg
  _raw_e4 = TestHondaBoschAltBrakeLinearAngleSafety._raw_e4
  _v3_msg = TestHondaBoschAltBrakeLinearAngleSafety._v3_msg
  _lin_msg = TestHondaBoschAltBrakeLinearAngleSafety._lin_msg
  _set_meas = TestHondaBoschAltBrakeLinearAngleSafety._set_meas
  _meas_msg = TestHondaBoschAltBrakeLinearAngleSafety._meas_msg
  _set_speed = TestHondaBoschAltBrakeLinearAngleSafety._set_speed
  _start = TestHondaBoschAltBrakeLinearAngleSafety._start
  _lim = TestHondaBoschAltBrakeLinearAngleSafety._lim
  _std = TestHondaBoschAltBrakeLinearAngleSafety._std
  _step = TestHondaBoschAltBrakeLinearAngleSafety._step
  test_angle_frames_need_lateral = TestHondaBoschAltBrakeLinearAngleSafety.test_angle_frames_need_lateral
  test_inactive_frame_is_standby_or_zero = TestHondaBoschAltBrakeLinearAngleSafety.test_inactive_frame_is_standby_or_zero
  test_first_target_within_one_step_of_the_wheel = TestHondaBoschAltBrakeLinearAngleSafety.test_first_target_within_one_step_of_the_wheel
  test_step_limit_by_speed = TestHondaBoschAltBrakeLinearAngleSafety.test_step_limit_by_speed
  test_lateral_accel_limit = TestHondaBoschAltBrakeLinearAngleSafety.test_lateral_accel_limit
  test_drift_never_passes_the_limit = TestHondaBoschAltBrakeLinearAngleSafety.test_drift_never_passes_the_limit
  test_stale_or_invalid_measured_angle = TestHondaBoschAltBrakeLinearAngleSafety.test_stale_or_invalid_measured_angle
  test_no_measured_angle_after_init = TestHondaBoschAltBrakeLinearAngleSafety.test_no_measured_angle_after_init
  test_limit_numbers = TestHondaBoschAltBrakeLinearAngleSafety.test_limit_numbers
  test_other_angle_messages_do_not_feed = TestHondaBoschAltBrakeLinearAngleSafety.test_other_angle_messages_do_not_feed
  test_angle_bit_needs_the_linear_angle = TestHondaBoschAltBrakeLinearAngleSafety.test_angle_bit_needs_the_linear_angle


class TestHondaNidecCivicLinearAngleSafety(TestHondaNidecProfileAngleSafety):
  """
    Civic (Nidec, 2016-18: TBA-A030, TBG-A030, TEG-A010) on the SH-2A linear-angle EPS build 0x0C, its own row 2 (on-center ratio
    14.99 from paramsd on 16 TEG routes). Every Nidec PCM test still runs.
  """
  DBC = "honda_civic_touring_2016_can_generated"
  PROFILE = ANGLE_PROFILES[HONDA_CAR.HONDA_CIVIC]
  SAFETY_PARAM = HondaSafetyFlags.ANGLE | safety_param_bits(PROFILE)

  def test_limit_numbers(self):
    # row 2 (measured understeer, 11-23): 24.5 deg at 20 m/s, 12.9 at 30, 86.9 at 10; capped at 578.4 deg
    self.assertEqual(self.PROFILE.index, 2)
    self.assertEqual(self._lim(21.), 246)
    self.assertEqual(self._lim(31.), 130)
    self.assertEqual(self._lim(11.), 870)
    self.assertEqual(self._lim(2.), 5785)


class _HondaBoschSh2aLinearAngleBase(_HondaAngleStandardTests, th.HondaPcmEnableBase, th.TestHondaBoschSafetyBase):
  """The RDX row's rules (TestHondaBoschAltBrakeLinearAngleSafety) on the standard Bosch hooks (no alt brake)."""
  ANGLE_MAX_CAN = 5785
  JUMP = TestHondaNidecClarityAngleSafety.JUMP
  LIMITS = ()   # (speed m/s, panda limit 0.1 deg) for the row
  for _n in ("_angle_msg", "_raw_e4", "_v3_msg", "_lin_msg", "_set_meas", "_meas_msg", "_set_speed", "_start", "_lim", "_std", "_step",
             "test_angle_frames_need_lateral", "test_inactive_frame_is_standby_or_zero", "test_first_target_within_one_step_of_the_wheel",
             "test_step_limit_by_speed", "test_lateral_accel_limit", "test_held_target_as_the_limit_shrinks",
             "test_drift_never_passes_the_limit", "test_stale_or_invalid_measured_angle",
             "test_first_target_window_is_the_recent_wheel_samples", "test_no_measured_angle_after_init",
             "test_protocol_v2_frames_are_blocked", "test_other_angle_messages_do_not_feed", "test_angle_bit_needs_the_linear_angle"):
    locals()[_n] = getattr(TestHondaBoschAltBrakeLinearAngleSafety, _n)
  del _n

  def test_limit_numbers(self):
    for v, lim in self.LIMITS:
      self.assertEqual(self._lim(v), lim, v)
    self.assertEqual(self._lim(2.), 5785)

  def test_profile_without_a_row_never_steers(self):
    # Bosch angle mode is always a profile: 12..15 have no row and row 9 is reserved
    for profile in (9, 12, 15):
      self.safety.set_safety_hooks(self.SAFETY_MODEL, HondaSafetyFlags.ANGLE | ((profile & 7) << ANGLE_PROFILE_SHIFT) | (256 if profile & 8 else 0))
      self._start(0, 10.)
      self.assertFalse(self._tx(self._angle_msg(0)), profile)
      self.assertTrue(self._tx(self._angle_msg(0, False, False)), profile)
    # the angle bit with no profile on a classic Bosch base config is the Accord angle-loop rule: no protocol v3 frame at all
    self.safety.set_safety_hooks(self.SAFETY_MODEL, HondaSafetyFlags.ANGLE)
    self.safety.set_timer(1_000_000)
    self.safety.set_controls_allowed(True)
    self._set_speed(10.)
    self.assertFalse(self._tx(self._angle_msg(0)))
    self.assertFalse(self._tx(self._angle_msg(0, False, False)))


class TestHondaBoschCivicLinearAngleSafety(_HondaBoschSh2aLinearAngleBase):
  """Civic Bosch (TGG-A120, TBA-C020, TBA-C120) on build 0x0C/0x0D, row 3 (its own measured model: 16.0 paramsd, K_us 0.00068 - 1 sigma)."""
  PROFILE = ANGLE_PROFILES[HONDA_CAR.HONDA_CIVIC_BOSCH]
  SAFETY_PARAM = HondaSafetyFlags.ANGLE | safety_param_bits(PROFILE)
  LIMITS = ((21., 279), (31., 156), (11., 945))


class TestHondaBoschCrv5gLinearAngleSafety(_HondaBoschSh2aLinearAngleBase):
  """CR-V 5G (TLA-A040, TLA-A220) on build 0x0C/0x0D, row 1 (its own measured model, shared by the RDX and the Insight)."""
  PROFILE = ANGLE_PROFILES[HONDA_CAR.HONDA_CRV_5G]
  SAFETY_PARAM = HondaSafetyFlags.ANGLE | safety_param_bits(PROFILE)
  LIMITS = ((21., 293), (31., 169), (11., 961))


class TestHondaBoschInsightLinearAngleSafety(_HondaBoschSh2aLinearAngleBase):
  """Insight (TXM-A040) on build 0x0C/0x0D, row 1 (the CR-V's measured model; the Insight's own 17.66/-0.00074 is 0.91-1.00 of it)."""
  DBC = "honda_insight_ex_2019_can_generated"
  PROFILE = ANGLE_PROFILES[HONDA_CAR.HONDA_INSIGHT]
  SAFETY_PARAM = HondaSafetyFlags.ANGLE | safety_param_bits(PROFILE)
  LIMITS = ((21., 293), (31., 169), (11., 961))


_TVA_WIRES: dict[int, int] = {}


def tva_wire_for(raw):
  """the TVA 0x14A value whose inverse is linear raw (nearest when one 0x14A count spans two 0x6A2 values: far from centre)"""
  if not _TVA_WIRES:
    for w in range(-5600, 5601):
      lin = tva_angle.linear_raw(w)
      if lin not in _TVA_WIRES or abs(w) < abs(_TVA_WIRES[lin]):
        _TVA_WIRES[lin] = w
  return _TVA_WIRES[min(_TVA_WIRES, key=lambda k: (abs(k - raw), abs(k)))]


class TestHondaBoschAccordLinearAngleSafety(_HondaAngleStandardTests, th.HondaPcmEnableBase, th.TestHondaBoschAltBrakeSafetyBase):
  """
    Accord 10G (TVA-A160) on the TVA angle build 0x15 (39990+TVA+A160), row 8 (its own 16.40 / 2.83 / -0.0008 model, the EPS's
    clamp model; the first row past bits 15:13, profile bit 3 in param bit 8). The real Accord word: ALT_BRAKE (0x1BE on the
    powertrain bus), stock longitudinal, the angle bit and profile 8 = 4353 (test_accord_angle_mode.py builds it from the car's
    fingerprint).
    Every EPS frame is on the Bosch powertrain bus (comma bus 1). The Accord's gateway forwards only the EPS's stock frames, so
    0x14A STEERING_SENSORS is the RX check and the measured angle is the firmware map inverted from it (honda_tva_linear_of
    == opendbc meps/tva_angle.py), only while STEER_SENSOR_STATUS reads 7; 0x6A2 never feeds this profile. The shared
    angle-rule tests run with the measured angle sent as the 0x14A value the firmware publishes at it. Every Bosch alt-brake
    test still runs.
  """
  DBC = "honda_civic_hatchback_ex_2017_can_generated"
  PROFILE = ANGLE_PROFILES[HONDA_CAR.HONDA_ACCORD]
  SAFETY_PARAM = HondaSafetyFlags.ALT_BRAKE | HondaSafetyFlags.ANGLE | safety_param_bits(PROFILE)
  ANGLE_MAX_CAN = 5785
  JUMP = TestHondaNidecClarityAngleSafety.JUMP
  for _n in ("_angle_msg", "_raw_e4", "_v3_msg", "_set_meas", "_meas_msg", "_set_speed", "_start", "_lim", "_std", "_step",
             "test_angle_frames_need_lateral", "test_inactive_frame_is_standby_or_zero", "test_first_target_within_one_step_of_the_wheel",
             "test_step_limit_by_speed", "test_lateral_accel_limit", "test_held_target_as_the_limit_shrinks",
             "test_drift_never_passes_the_limit", "test_stale_or_invalid_measured_angle",
             "test_first_target_window_is_the_recent_wheel_samples", "test_no_measured_angle_after_init",
             "test_protocol_v2_frames_are_blocked", "test_profile_without_a_row_never_steers"):
    locals()[_n] = getattr(TestHondaBoschAltBrakeLinearAngleSafety, _n)
  del _n

  def _sensors(self, wire, status=7, corrupt=False, bus=None):
    self._lin_counter = (getattr(self, "_lin_counter", -1) + 1) & 3
    addr, dat, b = self.packer.make_can_msg("STEERING_SENSORS", self.PT_BUS if bus is None else bus, {
      "STEER_ANGLE": wire / -10., "STEER_SENSOR_STATUS_1": (status >> 2) & 1, "STEER_SENSOR_STATUS_2": (status >> 1) & 1,
      "STEER_SENSOR_STATUS_3": status & 1, "COUNTER": self._lin_counter})
    dat = bytearray(dat)
    if corrupt:
      dat[7] ^= 0x01
    return libsafety_py.make_CANPacket(addr, b, bytes(dat))

  def _lin_msg(self, raw, corrupt=False):
    # the gateway profile's measured-angle frame: the 0x14A value the firmware publishes at linear angle raw
    return self._sensors(tva_wire_for(raw), corrupt=corrupt)

  def _reach(self, raw):
    return tva_angle.linear_raw(tva_wire_for(raw))

  def test_measured_angle_is_the_inverted_0x14a(self):
    for wire in (-4000, -1234, -1, 0, 1, 77, 2500, 4321):
      for _ in range(6):
        self._rx(self._sensors(wire))
      self.assertEqual(self.safety.get_angle_meas_min(), tva_angle.linear_raw(wire), wire)
      self.assertEqual(self.safety.get_angle_meas_max(), tva_angle.linear_raw(wire), wire)

  def test_sensor_status_not_7_does_not_feed(self):
    # status 5: the firmware's false 0 angle before the EEPROM neutral is restored; 0x7FFF: the invalid angle
    for wire, status in ((0, 0), (0, 3), (0, 5), (0, 6), (0x7FFF, 7)):
      self._start(0, 10.)
      self.safety.set_timer(1_000_000 + 50_001)
      for _ in range(6):
        self._rx(self._sensors(wire, status=status))
      self.assertFalse(self._tx(self._angle_msg(0)), (wire, status))
    self._set_meas(0)
    self.assertTrue(self._tx(self._angle_msg(0)))

  def test_other_angle_messages_do_not_feed(self):
    # 0x6A2 (were the gateway to pass one) and the column sensor 0x156 never stand in for 0x14A on this profile
    from opendbc.car.honda.hondacan import honda_checksum
    for i in range(3):
      self._start(0, 10.)
      self.safety.set_timer(1_000_000 + 50_001)
      for k in range(6):
        dat = bytearray([0, 0, 0, 0, 0, 0, 1, ((k + i) & 3) << 4])
        dat[7] |= honda_checksum(0x6A2, None, dat)
        self._rx(libsafety_py.make_CANPacket(0x6A2, self.PT_BUS, bytes(dat)))
        self._rx(libsafety_py.make_CANPacket(0x156, self.PT_BUS, bytes(8)))
      self.assertFalse(self._tx(self._angle_msg(0)))

  def test_angle_bit_needs_the_linear_angle(self):
    # with the angle bit on this profile, 0x14A is an RX check: a bad checksum fails it
    self.assertTrue(self._rx(self._sensors(0)))
    self.assertFalse(self._rx(self._sensors(0, corrupt=True)))

  def test_real_accord_word(self):
    self.assertEqual(self.PROFILE.index, 8)
    self.assertEqual(int(self.SAFETY_PARAM), 4353)
    self.assertEqual(int(self.SAFETY_PARAM) & 0xE000, 0)   # profile bits 2:0 are 0, bit 3 is param bit 8

  def test_limit_numbers(self):
    # row 8 (the Accord's own model): 31.5 deg at 20 m/s, 18.2 at 30, 103.1 at 10; capped at 578.4
    self.assertEqual(self._lim(21.), 315)
    self.assertEqual(self._lim(31.), 183)
    self.assertEqual(self._lim(11.), 1031)
    self.assertEqual(self._lim(2.), 5785)

  def test_jerk_step_is_the_standard_rate(self):
    self.assertEqual(self._step(21.), 4)   # row 8: the 31.5 deg 3.6 m/s^2 angle per second at panda speed 20, 0.31 deg/frame
    self.assertEqual(self._step(3.), 41)

  def test_row_8_needs_param_bit_8(self):
    # without bit 8 the same word is profile 0 on Bosch: on a classic base config that is the Accord angle-loop rule
    # (ACCORD_ANGLE, the same bit), not our angle mode, so no protocol v3 frame passes, not even STANDBY
    self.safety.set_safety_hooks(self.SAFETY_MODEL, int(self.SAFETY_PARAM) & ~256)
    self.safety.set_timer(1_000_000)
    self.safety.set_controls_allowed(True)
    self._set_speed(10.)
    self.assertFalse(self._tx(self._angle_msg(0)))
    self.assertFalse(self._tx(self._angle_msg(0, False, False)))

  def test_linear_angle_on_bus_0_does_not_feed(self):
    # the EPS's bus is the powertrain bus (1): a 0x6A2 on bus 0 is neither the RX check nor a measured angle
    self.assertEqual(self.PT_BUS, 1)
    self._start(0, 10.)
    self.safety.set_timer(1_000_000 + 50_001)
    for _ in range(6):
      msg = self._lin_msg(0)
      msg[0].bus = 0
      self._rx(msg)
    self.assertFalse(self._tx(self._angle_msg(0)))
    self._set_meas(0)
    self.assertTrue(self._tx(self._angle_msg(0)))


class TestHondaBoschAccordLongLinearAngle(unittest.TestCase):
  """
    The same Accord with openpilot longitudinal (alpha): the word gets BOSCH_LONG (4355) and 0xE4 goes to the powertrain bus
    (radar disabled). The angle rule is the same; the Bosch longitudinal tests run in TestHondaBoschLongSafety.
  """
  PROFILE = ANGLE_PROFILES[HONDA_CAR.HONDA_ACCORD]
  SAFETY_PARAM = HondaSafetyFlags.ALT_BRAKE | HondaSafetyFlags.BOSCH_LONG | HondaSafetyFlags.ANGLE | safety_param_bits(PROFILE)
  PT_BUS = 1

  def setUp(self):
    self.safety = libsafety_py.libsafety
    self.safety.set_safety_hooks(CarParams.SafetyModel.hondaBosch, int(self.SAFETY_PARAM))
    self.safety.init_tests()
    self.packer = common.CANPackerSafety("honda_civic_hatchback_ex_2017_can_generated")

  def _e4(self, target, b2, bus):
    from opendbc.car.honda.hondacan import honda_checksum
    t = target & 0xFFFF
    dat = bytearray([t >> 8, t & 0xFF, b2, 0, 0])
    dat[4] = honda_checksum(0xE4, None, dat)
    return libsafety_py.make_CANPacket(0xE4, bus, bytes(dat))

  def _lin(self, raw, counter, bus):
    # 0x14A at linear angle raw (the gateway profile's measured angle, TestHondaBoschAccordLinearAngleSafety)
    return self.packer.make_can_msg_safety("STEERING_SENSORS", bus, {"STEER_ANGLE": tva_wire_for(raw) / -10., "STEER_SENSOR_STATUS_1": 1,
                                                                     "STEER_SENSOR_STATUS_2": 1, "STEER_SENSOR_STATUS_3": 1,
                                                                     "COUNTER": counter & 3})

  def _start(self, lin_bus):
    self.safety.set_timer(1_000_000)
    for i in range(6):
      self.safety.safety_rx_hook(self.packer.make_can_msg_safety("ENGINE_DATA", self.PT_BUS, {"XMISSION_SPEED": 36.}))
      self.safety.safety_rx_hook(self._lin(-50, i, lin_bus))
    self.safety.set_controls_allowed(True)

  def test_real_accord_word(self):
    self.assertEqual(self.PROFILE.index, 8)
    self.assertEqual(int(self.SAFETY_PARAM), 4355)

  def test_angle_frames_on_the_powertrain_bus(self):
    self._start(self.PT_BUS)
    self.assertTrue(self.safety.safety_tx_hook(self._e4(-50, 0x4C, 1)))     # DRIVE at the wheel, on bus 1
    self.assertFalse(self.safety.safety_tx_hook(self._e4(-50, 0x4C, 0)))    # never on the radar bus with the radar disabled
    self.assertTrue(self.safety.safety_tx_hook(self._e4(0, 0x0D, 1)))       # STANDBY
    self.assertFalse(self.safety.safety_tx_hook(self._e4(-50 + 200, 0x4C, 1)))   # a 20 deg jump

  def test_linear_angle_only_from_the_powertrain_bus(self):
    self._start(0)
    self.assertFalse(self.safety.safety_tx_hook(self._e4(-50, 0x4C, 1)))


class TestHondaNidecFitAngleSafety(_HondaAngleStandardTests, th.TestHondaNidecPcmAltSafety):
  """
    Fit (T5R-C020, T5R-C030) on angle-profile row 7 (PROVISIONAL: its CarSpecs model, no Fit routes): the profile rule (0x6A2 the RX
    check, the vehicle model) on the Nidec hooks with alt SCM messages. Every Nidec alt PCM test still runs.
  """
  PROFILE = ANGLE_PROFILES[HONDA_CAR.HONDA_FIT]
  SAFETY_PARAM = HondaSafetyFlags.NIDEC_ALT | HondaSafetyFlags.ANGLE | safety_param_bits(PROFILE)
  ANGLE_MAX_CAN = 5785
  JUMP = TestHondaNidecClarityAngleSafety.JUMP
  _angle_msg = TestHondaBoschAltBrakeLinearAngleSafety._angle_msg
  _raw_e4 = TestHondaBoschAltBrakeLinearAngleSafety._raw_e4
  _v3_msg = TestHondaBoschAltBrakeLinearAngleSafety._v3_msg
  _lin_msg = TestHondaBoschAltBrakeLinearAngleSafety._lin_msg
  _set_meas = TestHondaBoschAltBrakeLinearAngleSafety._set_meas
  _meas_msg = TestHondaBoschAltBrakeLinearAngleSafety._meas_msg
  _set_speed = TestHondaBoschAltBrakeLinearAngleSafety._set_speed
  _start = TestHondaBoschAltBrakeLinearAngleSafety._start
  _lim = TestHondaBoschAltBrakeLinearAngleSafety._lim
  _std = TestHondaBoschAltBrakeLinearAngleSafety._std
  _step = TestHondaBoschAltBrakeLinearAngleSafety._step
  test_angle_frames_need_lateral = TestHondaBoschAltBrakeLinearAngleSafety.test_angle_frames_need_lateral
  test_inactive_frame_is_standby_or_zero = TestHondaBoschAltBrakeLinearAngleSafety.test_inactive_frame_is_standby_or_zero
  test_first_target_within_one_step_of_the_wheel = TestHondaBoschAltBrakeLinearAngleSafety.test_first_target_within_one_step_of_the_wheel
  test_step_limit_by_speed = TestHondaBoschAltBrakeLinearAngleSafety.test_step_limit_by_speed
  test_lateral_accel_limit = TestHondaBoschAltBrakeLinearAngleSafety.test_lateral_accel_limit
  test_drift_never_passes_the_limit = TestHondaBoschAltBrakeLinearAngleSafety.test_drift_never_passes_the_limit
  test_stale_or_invalid_measured_angle = TestHondaBoschAltBrakeLinearAngleSafety.test_stale_or_invalid_measured_angle
  test_no_measured_angle_after_init = TestHondaBoschAltBrakeLinearAngleSafety.test_no_measured_angle_after_init
  test_other_angle_messages_do_not_feed = TestHondaBoschAltBrakeLinearAngleSafety.test_other_angle_messages_do_not_feed
  test_angle_bit_needs_the_linear_angle = TestHondaBoschAltBrakeLinearAngleSafety.test_angle_bit_needs_the_linear_angle

  def test_limit_numbers(self):
    # row 7 = the Fit's own model: 3.6 m/s^2 angle at speed - 1 m/s, 0.1 deg, +1 (panda's rounding), capped at 578.4 deg
    for v in (6., 11., 21., 31., 41.):
      self.assertEqual(self._lim(v), int(vm_angle_limit(v - 1., self.PROFILE) * 10 + 1), v)
    self.assertEqual(self._lim(2.), 5785)


class TestHondaNidecRidgelineAngleSafety(TestHondaNidecProfileAngleSafety):
  """
    Profile 5 (HONDA_RIDGELINE, V850 T6Z-A110 angle build 0x0C): the profile rule on the Nidec hooks with the Ridgeline row
  """
  PROFILE = ANGLE_PROFILES[HONDA_CAR.HONDA_RIDGELINE]
  SAFETY_PARAM = HondaSafetyFlags.ANGLE | safety_param_bits(PROFILE)
  LIMITS = {21.: 383, 31.: 220, 11.: 1266, 2.: 5785}

  def test_limit_numbers(self):
    # row 5 (measured: SR 18.01, wheelbase 3.18, slip -0.00075; 3.0 + g x roll = 3.59 m/s^2): 38.3 deg at 20 m/s, 21.9 at 30, 126.6 at 10; capped at 578.4 deg
    self.assertEqual(self.PROFILE, ANGLE_PROFILES[HONDA_CAR.HONDA_RIDGELINE])
    for v, lim in self.LIMITS.items():
      self.assertEqual(self._lim(v), lim, v)
      self.assertAlmostEqual(self._lim(v) / 10., min(self._std(v - 1.), 578.4), delta=0.15)


class TestHondaNidecPilotAngleSafety(TestHondaNidecRidgelineAngleSafety):
  """
    Profile 6 (HONDA_PILOT, V850 TG7-A070 angle build 0x0C; measured geometry from one public route)
  """
  PROFILE = ANGLE_PROFILES[HONDA_CAR.HONDA_PILOT]
  SAFETY_PARAM = HondaSafetyFlags.ANGLE | safety_param_bits(PROFILE)
  LIMITS = {21.: 388, 31.: 248, 11.: 1148, 2.: 5785}

  def test_limit_numbers(self):
    # row 6 (measured: SR 17.47, wheelbase 2.82, slip -0.001329; 3.59 m/s^2): 38.8 deg at 20 m/s, 24.7 at 30, 114.8 at 10; capped at 578.4 deg
    self.assertEqual(self.PROFILE, ANGLE_PROFILES[HONDA_CAR.HONDA_PILOT])
    for v, lim in self.LIMITS.items():
      self.assertEqual(self._lim(v), lim, v)
      self.assertAlmostEqual(self._lim(v) / 10., min(self._std(v - 1.), 578.4), delta=0.15)


if __name__ == "__main__":
  unittest.main()
