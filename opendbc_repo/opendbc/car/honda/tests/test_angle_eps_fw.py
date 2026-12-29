"""Angle-capable modified EPS images ('+' in both separator slots, ANGLE_EPS_FW) next to the ',' torque-mod images
(MODIFIED_EPS_FW): an angle image talks the 0x6A4 interlock (EPS_MODIFIED) but keeps the stock tune and never gets the
torque-mod lookups or ModifiedCivicSteering, angle mode on or off. The ',' path is unchanged (test_modified_eps.py)."""
import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.honda.carcontroller import CarController
from opendbc.car.honda.fingerprints import FW_VERSIONS
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.meps.angle_mode import apply_angle_mode
from opendbc.car.honda.meps.cal_status import interlock_enabled
from opendbc.car.honda.values import ANGLE_EPS_FW, CAR, DBC, CarControllerParams, HondaFlags, MODIFIED_EPS_FW, \
                                     is_angle_image, torque_mod_eps

Ecu = structs.CarParams.Ecu
ANGLE_CASES = [(car, version) for car, versions in ANGLE_EPS_FW.items() for version in versions]


def params(candidate, versions):
  fingerprint = gen_empty_fingerprint()
  initial = CarInterface.get_params(candidate, fingerprint, [], False, False, False)
  fingerprint[CanBus(initial).pt][0x1A3] = 8
  firmware = [structs.CarParams.CarFw(ecu=Ecu.eps, address=0x18DA30F1, subAddress=0, fwVersion=v, brand="honda") for v in versions]
  cp = CarInterface.get_params(candidate, fingerprint, firmware, False, False, False)
  cp.carFw = firmware   # as car_helpers.get_car does, before the startup hook and the car controller
  return cp


def test_angle_images_are_plus_images_and_fingerprint():
  for car, version in ANGLE_CASES:
    assert is_angle_image(version), (car, version)
    eps_versions = [v for (ecu, _, _), versions in FW_VERSIONS[car].items() if ecu == Ecu.eps for v in versions]
    assert not eps_versions or version in eps_versions, (car, version)   # (the RDX MMR's fingerprint lists no EPS)
  for versions in MODIFIED_EPS_FW.values():
    assert not any(is_angle_image(v) for v in versions)   # the torque-mod list stays ',' only


def test_no_9th_gen_accord_angle_image():
  # its EPS has no CAN diagnostics, so there is no version to recognise an angle image by
  assert CAR.HONDA_ACCORD_9G not in ANGLE_EPS_FW


@pytest.mark.parametrize("candidate,version", ANGLE_CASES)
@pytest.mark.parametrize("angle_on", [False, True])
def test_angle_image_keeps_stock_tune_and_lookups(candidate, version, angle_on):
  stock = params(candidate, [])
  cp = params(candidate, [version])
  assert cp.flags & HondaFlags.EPS_MODIFIED and not cp.dashcamOnly
  assert not torque_mod_eps(cp)
  # the torque tune is the stock one, never the torque-mod PID
  assert cp.lateralTuning.which() == stock.lateralTuning.which()
  if stock.lateralTuning.which() == "pid":
    assert list(cp.lateralTuning.pid.kpV) == list(stock.lateralTuning.pid.kpV)
    assert list(cp.lateralTuning.pid.kiV) == list(stock.lateralTuning.pid.kiV)
  cp = apply_angle_mode(cp, angle_on)
  assert bool(cp.flags & HondaFlags.MEPS_ANGLE_MODE) == angle_on
  assert bool(cp.flags & HondaFlags.EPS_MODIFIED) == angle_on   # angle mode off: stock end to end
  lookup, stock_lookup = CarControllerParams(cp), CarControllerParams(stock)
  assert (lookup.STEER_MAX, lookup.STEER_LOOKUP, lookup.STEER_LOOKUP_V) == \
         (stock_lookup.STEER_MAX, stock_lookup.STEER_LOOKUP, stock_lookup.STEER_LOOKUP_V)
  cc = CarController(DBC[candidate], cp)
  assert cc.modified_civic_steering is None
  assert (cc.angle_sender is not None) == angle_on


@pytest.mark.parametrize("candidate,version", [
  (CAR.HONDA_CIVIC, b'39990+TBA+A099\x00\x00'),        # unknown '+' image
  (CAR.HONDA_ACCORD, b'39990+TVA+A140\x00\x00'),       # no angle build for this app
  (CAR.HONDA_CRV_5G, b'39990+TBA+A030\x00\x00'),       # another car's image
])
def test_unknown_angle_image_is_dashcam(candidate, version):
  cp = params(candidate, [version])
  assert cp.dashcamOnly


def test_torque_mod_image_keeps_the_torque_mod_path():
  cp = params(CAR.HONDA_CIVIC, [b'39990-TBA,A030\x00\x00'])
  assert torque_mod_eps(cp)
  assert CarControllerParams(cp).STEER_MAX == 8000


@pytest.mark.parametrize("candidate,version", [(CAR.HONDA_CLARITY, b'39990-TRW,A020\x00\x00'),
                                               (CAR.HONDA_CIVIC_BOSCH, b'39990-TGG,A120\x00\x00')])
def test_torque_mod_image_gets_no_angle_mode_extras(candidate, version):
  # the ',' torque path stays as upstream had it: no 0x6A4 interlock (and so no fault text), whatever
  # the angle-mode setting says
  for angle_on in (False, True):
    cp = apply_angle_mode(params(candidate, [version]), angle_on)
    assert torque_mod_eps(cp) and not cp.flags & HondaFlags.MEPS_ANGLE_MODE
    assert not interlock_enabled(cp)


@pytest.mark.parametrize("candidate,version", ANGLE_CASES)
def test_angle_image_gets_the_extras_only_in_angle_mode(candidate, version):
  off = apply_angle_mode(params(candidate, [version]), False)
  assert not interlock_enabled(off)
  on = apply_angle_mode(params(candidate, [version]), True)
  if on.dashcamOnly:
    return
  assert on.flags & HondaFlags.MEPS_ANGLE_MODE
  assert interlock_enabled(on)
