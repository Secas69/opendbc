from opendbc.car.structs import CarParams
from opendbc.car.toyota.values import CAR

Ecu = CarParams.Ecu

FW_VERSIONS_EXT = {
  CAR.TOYOTA_COROLLA_TSS2: {
    (Ecu.engine, 0x700, None): [
      b'\x02896630A67000\x00\x00\x00\x008966A4703000\x00\x00\x00\x00',
    ],
    (Ecu.eps, 0x7a1, None): [
      b'8965B16210\x00\x00\x00\x00\x00\x00',
    ],
    (Ecu.fwdCamera, 0x750, 0x6d): [
      b'\x028646F1619000\x00\x00\x00\x008646G2601400\x00\x00\x00\x00',
    ],
  },
}
