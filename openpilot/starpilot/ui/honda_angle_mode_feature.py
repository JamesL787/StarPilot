"""Vehicle-page settings for the Honda modified-EPS angle mode (opendbc car/honda/meps), shown on a Honda with an angle
profile row. Angle Mode is read at car start, Steering Prediction Time at modeld start; the
speed and rate limits are re-read once a second while driving."""
import hashlib
import math
from dataclasses import replace

from opendbc.car.honda.meps.angle_mode import ANGLE_MODE_PARAM
from opendbc.car.honda.meps.angle_profiles import angle_profile
from opendbc.car.honda.meps.modified_eps import ANGLE_RATE_LIMIT_MAX_DEG_S
from openpilot.starpilot.saved_document import commit_exact
from openpilot.starpilot.ui.feature_settings_state import FeatureRow

MIN_STEER_SPEED_KEY = "HondaMinSteerSpeed"
RATE_LIMIT_KEY = "HondaEpsAngleRateLimit"
LOOKAHEAD_KEY = "HondaAngleLookaheadMs"
BOOL_KEYS = (ANGLE_MODE_PARAM,)
# key: (minimum, maximum, step, unit, default)
NUMBER_SPECS = {
  MIN_STEER_SPEED_KEY: (0, 45, 1, "mph", 1),
  RATE_LIMIT_KEY: (0, int(ANGLE_RATE_LIMIT_MAX_DEG_S), 5, "deg/s", 170),
  LOOKAHEAD_KEY: (0, 400, 5, "ms", 0),
}
KEYS = frozenset((*BOOL_KEYS, *NUMBER_SPECS))


class HondaAngleModeFeature:
  def __init__(self, owner):
    self.owner = owner

  def capability(self):
    cp = self.owner.vehicle_params()
    if cp is None or cp.brand != "honda" or angle_profile(cp) is None:
      return None
    reader = cp.as_reader() if hasattr(cp, "as_reader") else cp
    return (str(cp.carFingerprint), hashlib.sha256(reader.as_builder().to_bytes()).hexdigest())

  def _bool_row(self, key, label, allowed, capability, reason):
    row = self.owner._bool_row(key, label, allowed, reason)
    return replace(row, capability=capability, available=row.available and self.owner._readable(key))

  def _number_row(self, key, label, allowed, capability, reason):
    low, high, step, unit, default = NUMBER_SPECS[key]
    value, raw, valid = self.owner._value(key)
    try:
      number = float(value)
      valid = valid and math.isfinite(number) and number.is_integer() and low <= number <= high and int(number) % step == 0
    except ValueError:
      valid = False
    return FeatureRow(key, label, str(int(float(value))) if valid else f"Saved {value}", raw,
                      step=float(step) if valid else 0.0, minimum=float(low), maximum=float(high), unit=unit,
                      available=allowed and valid, default_value=str(default), capability=capability,
                      repair_value="" if valid else str(default),
                      reason="Invalid saved value" if not valid else reason if allowed else
                             "Unavailable with the current vehicle or feature settings")

  def rows(self, parked):
    capability = self.capability()
    if capability is None:
      return []
    allowed = parked and self.owner.authority("parked_preferences")
    rows = [self._bool_row(ANGLE_MODE_PARAM, "Angle Mode", allowed, capability,
                           "Steer by angle on a modified EPS running an angle image. Off runs the stock torque mode. "
                           "Applies next drive.")]
    rows.append(self._number_row(MIN_STEER_SPEED_KEY, "Min Steer Speed", allowed, capability,
                                 "Angle mode sends no steering below this speed. 0 steers down to a stop."))
    rows.append(self._number_row(RATE_LIMIT_KEY, "Steering Angle Rate Limit", allowed, capability,
                                 "Ceiling on how fast the angle target may move. 0 turns it off."))
    rows.append(self._number_row(LOOKAHEAD_KEY, "Steering Prediction Time", allowed, capability,
                                 "Angle mode: a fixed lateral horizon for models with a timed action head. "
                                 "0 keeps the model's own timing. Applies next drive."))
    return rows

  def apply(self, request):
    capability = self.capability()
    if capability is None or request.capability != capability or request.key not in KEYS:
      return False
    if request.key in BOOL_KEYS:
      if request.value not in ("Off", "On"):
        return False
      raw = b"1" if request.value == "On" else b"0"
    else:
      low, high, step, _, _ = NUMBER_SPECS[request.key]
      try:
        number = float(request.value)
      except (TypeError, ValueError):
        return False
      if not math.isfinite(number) or not number.is_integer() or not low <= number <= high or int(number) % step:
        return False
      raw = str(int(number)).encode("ascii")

    def authorized():
      return self.owner.authority("parked_preferences") and self.capability() == capability
    result = commit_exact(self.owner.params, key=request.key, max_bytes=8, expected=request.expected, raw=raw,
                          authorized=authorized, temp_prefix=".honda-angle-")
    return result.committed and result.verified
