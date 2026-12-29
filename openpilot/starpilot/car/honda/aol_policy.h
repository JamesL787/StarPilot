#pragma once

#include "selfdrive/pandad/aol_protocol.h"

inline bool honda_aol_param(uint16_t param) {
  return (param == 34U) || (param == 35U) || (param == 163U);
}

inline constexpr AolSafetyProfile HONDA_AOL_PROFILE{20U, honda_aol_param, false};


// Honda angle mode adds the angle bit (4096) and the car's angle profile (bits 15:13 and 8) to the word (opendbc
// meps/angle_profiles.py angle_param_mask); panda masks them out (honda.h honda_param_without_angle), and so does this check.
// Bits 15:13 and 8 are angle bits only next to the angle bit: without it they stay, for StarPilot's own words (the
// radarless cluster's 8202 / 8203, the Nidec Odyssey TWN words 260 / 804).
inline uint16_t honda_param_without_angle(uint16_t param_raw) {
  const uint16_t mask = ((param_raw & 0x1000U) != 0U) ? 0xF100U : 0U;
  return param_raw & static_cast<uint16_t>(~mask);
}

inline bool honda_stock_aol_param(uint16_t param_raw) {
  const uint16_t param = honda_param_without_angle(param_raw);
  return (param == 0U) || (param == 1U) || (param == 8U) || (param == 9U) || (param == 10U) || (param == 8202U) || (param == 8203U) || (param == 11U) || (param == 16U) || (param == 17U) || (param == 80U) || (param == 81U) || (param == 512U) || (param == 513U) ||
         (param == 1058U) || (param == 1059U) || (param == 1570U) || (param == 1571U) || (param == 2082U) || (param == 2083U) || (param == 2211U) ||
         (param == 4096U) || (param == 4097U) || (param == 6178U) || (param == 6179U);
}

inline bool honda_nidec_aol_param(uint16_t param_raw) {
  const uint16_t param = honda_param_without_angle(param_raw);
  return (param == 0U) || (param == 4U) || (param == 260U) || (param == 544U) || (param == 548U) || (param == 804U);
}

inline constexpr AolSafetyProfile HONDA_STOCK_AOL_PROFILE{20U, honda_stock_aol_param, true};
inline constexpr AolSafetyProfile HONDA_NIDEC_AOL_PROFILE{1U, honda_nidec_aol_param, true};
