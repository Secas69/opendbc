"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from opendbc.car.structs import CarParams
from opendbc.car.subaru.values import CAR

Ecu = CarParams.Ecu

FW_VERSIONS_EXT = {
  CAR.SUBARU_IMPREZA_2020: {
    (Ecu.abs, 0x7b0, None): [
      b'\xa2 !X\x00',
    ],
    (Ecu.eps, 0x746, None): [
      b'\n\xc0\x0c\x00',
    ],
    (Ecu.fwdCamera, 0x787, None): [
      b'\x00\x00e\x92\x1f@ (',
    ],
    (Ecu.engine, 0x7e0, None): [
      b'\xcc\xf1fA\x07',
    ],
    (Ecu.transmission, 0x7e1, None): [
      b'\xe7\xc5\x823\x00',
    ],
  },
}
