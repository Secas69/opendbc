"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from opendbc.car.structs import CarParams
from opendbc.car.mazda.values import CAR

Ecu = CarParams.Ecu

FW_VERSIONS_EXT = {
  CAR.MAZDA_CX5_2022: {
    (Ecu.engine, 0x7e0, None): [
      b'PX2G-188K2-K\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
  },
}
