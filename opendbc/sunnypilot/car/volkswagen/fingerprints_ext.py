"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from opendbc.car.structs import CarParams
from opendbc.car.volkswagen.values import CAR

Ecu = CarParams.Ecu

FW_VERSIONS_EXT = {
  CAR.VOLKSWAGEN_GOLF_MK7: {
    (Ecu.engine, 0x7e0, None): [
      b'\xf1\x8704L906021M \xf1\x895517',
    ],
    (Ecu.srs, 0x715, None): [
      b'\xf1\x875Q0959655D \xf1\x890385\xf1\x82\x111413001113120006110417121A101A9113',
    ],
    (Ecu.eps, 0x712, None): [
      b'\xf1\x875Q0909144P \xf1\x891043\xf1\x82\x0511A00503A0',
    ],
  },
  CAR.VOLKSWAGEN_TIGUAN_MK2: {
    (Ecu.engine, 0x7e0, None): [
      b'\xf1\x875NA907115E \xf1\x890007',
    ],
    (Ecu.transmission, 0x7e1, None): [
      b'\xf1\x870DL300013G \xf1\x892620',
    ],
    (Ecu.srs, 0x715, None): [
      b'\xf1\x875Q0959655BR\xf1\x890403\xf1\x82\x1312110031333300314240013750379333423100',
    ],
    (Ecu.fwdRadar, 0x757, None): [
      b'\xf1\x872Q0907572AC\xf1\x890401',
    ],
  },
  CAR.VOLKSWAGEN_TRANSPORTER_T61: {
    (Ecu.engine, 0x7e0, None): [
      b'\xf1\x8705L906023KG\xf1\x892671',
    ],
    (Ecu.transmission, 0x7e1, None): [
      b'\xf1\x870DV300046D \xf1\x893701',
    ],
    (Ecu.fwdRadar, 0x757, None): [
      b'\xf1\x872Q0907572AA\xf1\x89X390',
    ],
  },
}
