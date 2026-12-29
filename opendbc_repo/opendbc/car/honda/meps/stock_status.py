"""Angle-mode EPS status from stock frames only, for a car whose CAN gateway drops the EPS's 0x6A2-0x6A4: the RDX
(39990-TJB-A220 carry build, meps/carry_18f.py). Stands in for the 0x6A4 interlock (meps/cal_status.py) there. The 10th-gen Accord uses it too (below).

  - build: the EPS firmware query at startup (the angle image's '+' ident, values.is_angle_image) AND the carry itself:
    the linear angle is carried in 0x18F, only the carry build sends it and only in angle MODE 1, so the '+' ident alone
    never lets an angle request out
  - 0x1AB OUTPUT_DISABLED: the EPS has cut motor output
  - the EPS's own angle-loop faults (jump, stale, invalid angle) zero its output but leave every stock signal as it was, so
    openpilot watches the wheel itself: the tracking monitor (Tracking) faults when the wheel stops following the target
    while nobody holds it. The fault drops the request, and dropping the request is what clears the EPS's fault latch.
  - no 0x18F STEER_CONTROL_ACTIVE check (loop_start_frames None): on the TJB it has not been measured in angle mode (bench
    closed loop: it follows the stock enable machine and rose 4 s after the first request), so the tracking monitor arms on
    the request alone and catches a loop that does not steer.

10th-gen Accord (39990-TVA build, meps/tva_angle.py): the same stock-frame interlock, with two differences.
  - the linear angle is inverted from 0x14A, so the build check is the '+' ident alone. On any other EPS an angle frame is
    inert (request bit 0), and the loop check below faults
  - loop running: 0x18F STEER_CONTROL_ACTIVE, which the angle loop needs. It rises with the first engage; after a disengage the
    stock lane re-ramps and it comes back up to 1.59 s after the request (emulator, 15 windows), so LOOP_START_FRAMES allows 2.0 s
A fault is temporary (carState.steerFaultTemporary); the request is retried at the next engage.
"""
from opendbc.car.honda.values import CAR

STOCK_FRAME_CARS = frozenset({CAR.HONDA_ACCORD, CAR.ACURA_RDX_3G, CAR.ACURA_RDX_3G_MMR})
CARRY_CARS = frozenset({CAR.ACURA_RDX_3G, CAR.ACURA_RDX_3G_MMR})   # linear angle from 0x18F (carry_18f.py), not 0x14A
STOCK_BUILD = 0x15   # the protocol of both cars' builds; the '+' ident carries no build number

# carState updates (100 Hz) an angle request may go without 0x18F STEER_CONTROL_ACTIVE: 2.0 s. Measured (emulator, 15 replay
# windows): first engage 1-2 frames, a press 10-18, the longest a re-engage after a disengage, 159 (the stock lane re-ramps)
LOOP_START_FRAMES = 200
LOOP_START: dict[str, int | None] = {CAR.ACURA_RDX_3G: None, CAR.ACURA_RDX_3G_MMR: None}   # default LOOP_START_FRAMES

# Tracking monitor. A faulted angle loop drives no motor current and leaves the wheel where it is; the EPS's own override law
# right after a driver lets go also holds output at 0 for a while, and a loop that lags a fast target swing leaves the wheel
# behind while it moves. Only a wheel that is off target AND still AND not driven, for long enough, is a fault. Per frame
# while requesting with the loop running and not pressed: |target - wheel| > TRACK_DEG + TRACK_REL * |target| with
# |0x14A STEER_ANGLE_RATE| <= STILL_DEGS and 0x1AB MOTOR_TORQUE <= MOTOR_IDLE counts up, any other frame counts down by one;
# TRACK_FRAMES trips.
# Emulator, 0x15 image closed loop on 15 replay windows of real drives (417 s steering): no trip, the count peaks at 70 (an override
# release in a turn); the EPS's fault latch forced mid-drive in 5 windows: tripped 1.7-5.0 s later in all 5.
# Car, the two 0x15 road tests (12-05: 83 s lateral, 12-06: 136 s): 0x1AB MOTOR_TORQUE reads <= 10 on 87 % of lateral-active
# frames while the EPS steers, so the motor term alone does not tell a working loop from a faulted one. Without the still-wheel
# term the monitor tripped once on 12-06, at the end of a 1.6 s lag behind a fast target swing (-22 deg target, wheel 7 deg
# behind and moving at a median 11 deg/s); with it: no trip on either drive, the count peaks at 42 / 38 (of 150). STEER_ANGLE_RATE
# (integer deg/s, the published angle's rate) tracks the angle's derivative (correlation 0.97) and reads <= 2 deg/s (p95) on a
# still wheel (12-06; <= 5 on 12-05), so STILL_DEGS 5 still counts a stopped wheel. A driver holding the wheel below the press
# threshold while the EPS has let go counts as not following. 12-08 road test (cascade build): the motor-only monitor tripped
# once more, hands off and unwinding at 9 m/s, with the wheel moving > 5 deg/s on 96 % of the out-of-bound frames; with the
# still-wheel term: no trip.
TRACK_DEG = 3.0
TRACK_REL = 0.15
MOTOR_IDLE = 10           # 0x1AB MOTOR_TORQUE raw
STILL_DEGS = 5.0          # |0x14A STEER_ANGLE_RATE|, deg/s
TRACK_FRAMES = 150        # 1.5 s: about 2x the normal peak
TRACK_HOLD_FRAMES = 100   # a trip stays a fault for 1 s (request off long enough to clear the EPS latch), then re-arms


def stock_frames(CP) -> bool:
  return CP.carFingerprint in STOCK_FRAME_CARS


def carry(CP) -> bool:
  return CP.carFingerprint in CARRY_CARS


def loop_start_frames(CP) -> int | None:
  """carState updates an angle request may go without STEER_CONTROL_ACTIVE; None: not checked"""
  return LOOP_START.get(CP.carFingerprint, LOOP_START_FRAMES)


class Tracking:
  def __init__(self):
    self.count = 0
    self.hold = 0

  def update(self, armed: bool, target_deg: float, wheel_deg: float, motor_torque: float, wheel_rate_deg: float) -> bool:
    """armed: angle request sent, loop running, angle valid, not pressed. wheel_rate_deg: 0x14A STEER_ANGLE_RATE (deg/s).
    Returns True while tripped (and TRACK_HOLD_FRAMES after)."""
    if self.hold > 0:
      self.hold -= 1
      self.count = 0
      return True
    if not armed:
      self.count = 0
      return False
    off = abs(target_deg - wheel_deg) > TRACK_DEG + TRACK_REL * abs(target_deg)
    stuck = off and abs(wheel_rate_deg) <= STILL_DEGS and motor_torque <= MOTOR_IDLE
    self.count = self.count + 1 if stuck else max(self.count - 1, 0)
    if self.count >= TRACK_FRAMES:
      self.count, self.hold = 0, TRACK_HOLD_FRAMES
      return True
    return False
