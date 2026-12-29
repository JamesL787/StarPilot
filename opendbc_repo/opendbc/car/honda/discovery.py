from opendbc.car.honda.hondacan import honda_checksum
from opendbc.car.honda.values import CAR


# Classic Bosch: PT on bus 1 and the stock ACC camera on bus 2. This selects
# diagnostic wiring only; fresh firmware and CAN fingerprinting own identity.
NORMAL_BUS_LAYOUT = {(1, 0x158): 8, (1, 0x17C): 8, (1, 0x18F): 7,
                     (1, 0x296): 4, (2, 0xE4): 5, (2, 0x400): 4}


# Radarless Bosch splits the powertrain CAN between buses 0 and 2.
RADARLESS_BUS0_LAYOUT = {(0, 0x14A): 8, (0, 0x158): 8, (0, 0x17C): 8,
                         (0, 0x18F): 7, (2, 0xE4): 5}


# Nidec uses two SCM layouts and two EPS status lengths on normal bus 0.
NIDEC_BUS0_COMMON = {(0, 0x158): 8, (0, 0x17C): 8}
NIDEC_BUS0_LAYOUTS = (
  *({**NIDEC_BUS0_COMMON, (0, 0x18F): eps_length, (0, 0x1A6): 8, (0, 0x156): 6} for eps_length in (6, 7)),
  {**NIDEC_BUS0_COMMON, (0, 0x18F): 7, (0, 0x296): 4, (0, 0x326): 8},
)


def normal_bus_topology(packets, *, layout=NORMAL_BUS_LAYOUT):
  observed = set()
  for packet in packets:
    for frame in packet:
      key = (frame.src, frame.address)
      if key in layout:
        if (len(frame.dat) != layout[key] or
            honda_checksum(frame.address, None, frame.dat) != frame.dat[-1] & 0xF):
          return False
        observed.add(key)
  return observed == layout.keys()


def radarless_bus0_topology(packets):
  return (not any(frame.src == 1 for packet in packets for frame in packet) and
          normal_bus_topology(packets, layout=RADARLESS_BUS0_LAYOUT))


def nidec_bus0_topology(packets):
  return any(normal_bus_topology(packets, layout=layout) for layout in NIDEC_BUS0_LAYOUTS)


# EPSes that answer only through the OBD port, never on the normal bus 1 wiring. The Accord's: its firmware family decides
# between angle and torque steering. The RDX 3G's, behind its CAN gateway: the EPS image decides modified-EPS angle mode
# (ANGLE_EPS_FW; route 412ed2539bfc2c42/0000005f--bb6aafcb48: the normal pass read the camera and radar but no EPS, the
# OBD pass read 39990+TJB+A220).
EPS_OBD_ONLY = (CAR.HONDA_ACCORD, CAR.ACURA_RDX_3G, CAR.ACURA_RDX_3G_MMR)


def eps_needs_obd(candidates, car_fw) -> bool:
  """A normal-bus read that names one of EPS_OBD_ONLY but carries no EPS firmware is not complete."""
  return any(c in candidates for c in EPS_OBD_ONLY) and not any(fw.ecu == "eps" and not fw.logging for fw in car_fw)
