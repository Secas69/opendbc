#!/usr/bin/env python3
import math
import unittest
from decimal import ROUND_FLOOR, Decimal
from types import SimpleNamespace

import numpy as np

from opendbc.car import Bus, structs
from opendbc.car.byd.carcontroller import CarController as BydCarController
from opendbc.car.byd.interface import CarInterface as BydInterface
from opendbc.car.byd.values import CAR as BYD_CAR, DBC as BYD_DBC, CarControllerParams as BydCarControllerParams
from opendbc.car.lateral import (
  AngleSteeringLimits,
  apply_steer_angle_limits_vm,
  apply_std_steer_angle_limits,
  get_max_angle_delta_vm,
  get_max_angle_vm,
)
from opendbc.car.nissan.carcontroller import CarController as NissanCarController
from opendbc.car.nissan.interface import CarInterface as NissanInterface
from opendbc.car.nissan.values import CAR as NISSAN_CAR, DBC as NISSAN_DBC, CarControllerParams as NissanCarControllerParams
from opendbc.car.psa.carcontroller import CarController as PsaCarController
from opendbc.car.psa.interface import CarInterface as PsaInterface
from opendbc.car.psa.values import CAR as PSA_CAR, DBC as PSA_DBC, CarControllerParams as PsaCarControllerParams
from opendbc.car.tesla.carcontroller import CarController
from opendbc.car.tesla.interface import CarInterface
from opendbc.car.tesla.values import CAR, DBC, CarControllerParams
from opendbc.car.toyota.carcontroller import CarController as ToyotaCarController
from opendbc.car.toyota.interface import CarInterface as ToyotaInterface
from opendbc.car.toyota.values import CAR as TOYOTA_CAR, DBC as TOYOTA_DBC, CarControllerParams as ToyotaCarControllerParams
from opendbc.car.vehicle_model import VehicleModel

# Mirror the tesla_legacy.h VM safety constants
MAX_LATERAL_ACCEL = 3.0 + 9.81 * 0.06
MAX_LATERAL_JERK = 3.0 + 9.81 * 0.06
WHEELBASE = 2.96
STEER_RATIO = 15.0
SLIP_FACTOR = -0.0005666493436310427
FREQUENCY = 50.0
ANGLE_DEG_TO_CAN = 10.0
MAX_ANGLE_CAN = 3600  # 360 deg in 0.1 deg CAN units


def _desired_angle_can(angle_deg: float) -> int:
  """Quantize a controller steering angle the same way DAS_steeringControl does.

  CarController sends DAS_steeringAngleRequest = -angle_deg with factor 0.1 deg/LSB
  and offset -1638.35. CANPacker packs with floor(x + 0.5), and the Tesla legacy
  safety decodes desired_angle = raw - 16384. Decimal preserves the exact
  floor(x + 0.5) semantics at 0.1 deg boundaries.
  """
  request = -Decimal(str(angle_deg))
  offset = Decimal("-1638.35")
  factor = Decimal("0.1")
  raw = int(((request - offset) / factor + Decimal("0.5")).to_integral_value(rounding=ROUND_FLOOR))
  return raw - 16384


def _decode_das_steering_control(dat: bytes) -> float:
  """Decode DAS_steeringControl bytes back to controller steeringAngleDeg."""
  raw = ((dat[0] & 0x7F) << 8) | dat[1]
  desired_angle = raw - 16384
  return -desired_angle / ANGLE_DEG_TO_CAN


def _clamp(value: int, low: int, high: int) -> int:
  return max(low, min(high, value))


class _TeslaLegacySafetyVM:
  """Pure-python mirror of the relevant VM angle check in opendbc/safety/lateral.h."""

  def __init__(self, v_ego_raw: float, measured_can_angle: int):
    self.v_ego_raw = v_ego_raw
    self.measured_can_angle = measured_can_angle
    self.desired_angle_last = _clamp(measured_can_angle, -MAX_ANGLE_CAN, MAX_ANGLE_CAN)

  def reset_to_measurement(self) -> None:
    self.desired_angle_last = _clamp(self.measured_can_angle, -MAX_ANGLE_CAN, MAX_ANGLE_CAN)

  def check(self, desired_angle: int, steer_control_enabled: bool = True,
            controls_allowed: bool = True) -> tuple[bool, int | None]:
    fudged_speed = max(self.v_ego_raw - 1.0, 1.0)
    curvature_factor = 1.0 / (1.0 - SLIP_FACTOR * fudged_speed ** 2) / WHEELBASE
    violation = False
    max_angle_delta_can = None

    if controls_allowed and steer_control_enabled:
      max_curvature_rate_sec = MAX_LATERAL_JERK / (fudged_speed ** 2)
      max_angle_rate_sec = max_curvature_rate_sec * STEER_RATIO / curvature_factor * (180.0 / math.pi)
      max_angle_delta = max_angle_rate_sec / FREQUENCY
      max_angle_delta_can = int(max_angle_delta * ANGLE_DEG_TO_CAN + 1.0)
      highest_desired_angle = self.desired_angle_last + max_angle_delta_can
      lowest_desired_angle = self.desired_angle_last - max_angle_delta_can
      violation |= desired_angle > highest_desired_angle or desired_angle < lowest_desired_angle

      max_curvature = MAX_LATERAL_ACCEL / (fudged_speed ** 2)
      max_angle = max_curvature * STEER_RATIO / curvature_factor * (180.0 / math.pi)
      max_angle_can = int(max_angle * ANGLE_DEG_TO_CAN + 1.0)
      violation |= desired_angle > max_angle_can or desired_angle < -max_angle_can

    self.desired_angle_last = desired_angle

    if not steer_control_enabled:
      # steer_angle_cmd_inactive_check: command must be within 1 CAN unit of measurement
      violation |= abs(desired_angle - self.measured_can_angle) > 1

    if not (controls_allowed and steer_control_enabled):
      violation |= steer_control_enabled

    if violation or not controls_allowed:
      self.reset_to_measurement()

    return violation, max_angle_delta_can


class TestAngleSteeringEngageIncident(unittest.TestCase):
  """Regression vector from route 0000000f--f13ae19fa8 segment 66."""

  def setUp(self):
    self.VM = VehicleModel(CarInterface.get_non_essential_params("TESLA_MODEL_S_HW3"))
    self.v_ego = 14.6
    # DAS_steeringAngleRequest = -steeringAngleDeg, so a +4.9 deg request
    # corresponds to a measured controller angle of -4.9 deg.
    self.measured_deg = -4.9
    self.stale_last_deg = -5.4
    self.measured_can = _desired_angle_can(self.measured_deg)
    self.plan_can = [61, 70, 80, 89, 98, 108, 117, 126, 128, 128, 132, 132, 138, 138]
    self.plan_deg = [-q / ANGLE_DEG_TO_CAN for q in self.plan_can]

  def test_quantization_matches_incident_units(self):
    self.assertEqual(self.measured_can, 49)
    self.assertEqual(_desired_angle_can(-6.1), 61)
    for plan_can, plan_deg in zip(self.plan_can, self.plan_deg, strict=False):
      self.assertEqual(_desired_angle_can(plan_deg), plan_can)

  def test_old_behavior_first_frame_rejected(self):
    safety = _TeslaLegacySafetyVM(self.v_ego, self.measured_can)
    safety.reset_to_measurement()
    apply_angle_last = self.stale_last_deg
    blocked = 0
    outputs_can = []
    max_step = None

    for plan_deg in self.plan_deg:
      apply_angle_last = apply_steer_angle_limits_vm(
        plan_deg, apply_angle_last, self.v_ego, self.measured_deg, True,
        CarControllerParams, self.VM, lat_active_prev=None,
      )
      desired_can = _desired_angle_can(apply_angle_last)
      outputs_can.append(desired_can)
      violation, max_step = safety.check(desired_can)
      blocked += int(violation)

    self.assertEqual(max_step, 11)
    self.assertEqual(outputs_can[0], 61)
    self.assertEqual(blocked, 14)

  def test_old_behavior_prev_true_matches_baseline(self):
    safety = _TeslaLegacySafetyVM(self.v_ego, self.measured_can)
    safety.reset_to_measurement()
    apply_angle_last = self.stale_last_deg
    blocked = 0

    for plan_deg in self.plan_deg:
      apply_angle_last = apply_steer_angle_limits_vm(
        plan_deg, apply_angle_last, self.v_ego, self.measured_deg, True,
        CarControllerParams, self.VM, lat_active_prev=True,
      )
      violation, _ = safety.check(_desired_angle_can(apply_angle_last))
      blocked += int(violation)

    self.assertEqual(blocked, 14)

  def test_fixed_behavior_anchors_on_first_frame(self):
    safety = _TeslaLegacySafetyVM(self.v_ego, self.measured_can)
    safety.reset_to_measurement()
    apply_angle_last = self.stale_last_deg
    lat_active_last = False
    blocked = 0
    outputs_can = []
    max_step = None

    for plan_deg in self.plan_deg:
      apply_angle_last = apply_steer_angle_limits_vm(
        plan_deg, apply_angle_last, self.v_ego, self.measured_deg, True,
        CarControllerParams, self.VM, lat_active_prev=lat_active_last,
      )
      lat_active_last = True
      desired_can = _desired_angle_can(apply_angle_last)
      outputs_can.append(desired_can)
      violation, max_step = safety.check(desired_can)
      blocked += int(violation)

    self.assertEqual(max_step, 11)
    self.assertEqual(outputs_can[0], 49)
    self.assertEqual(blocked, 0)

    previous = self.measured_can
    for desired_can in outputs_can:
      self.assertLessEqual(abs(desired_can - previous), 11)
      previous = desired_can

    # The plan ramp itself stays within the 11 CAN unit safety step
    for previous_plan, next_plan in zip(self.plan_can, self.plan_can[1:], strict=False):
      self.assertLessEqual(abs(next_plan - previous_plan), 11)


class TestAngleLimitFunctions(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.VM = VehicleModel(CarInterface.get_non_essential_params("TESLA_MODEL_S_HW3"))
    cls.vm_limits = CarControllerParams
    cls.std_limits = AngleSteeringLimits(
      STEER_ANGLE_MAX=30.0,
      ANGLE_RATE_LIMIT_UP=([0.0, 30.0], [4.0, 4.0]),
      ANGLE_RATE_LIMIT_DOWN=([0.0, 30.0], [2.0, 2.0]),
    )

  def _vm_max_delta(self, v_ego: float) -> float:
    v_ego = max(v_ego, 1)
    return min(get_max_angle_delta_vm(v_ego, self.VM, self.vm_limits),
               self.vm_limits.ANGLE_LIMITS.MAX_ANGLE_RATE)

  def test_vm_rising_edge_holds_measured_exactly_one_frame(self):
    v_ego = 14.6
    steering_angle = -4.9
    apply_angle = -10.0

    edge = apply_steer_angle_limits_vm(
      apply_angle, -5.4, v_ego, steering_angle, True, self.vm_limits, self.VM, lat_active_prev=False)
    self.assertEqual(edge, steering_angle)

    max_delta = self._vm_max_delta(v_ego)
    second = apply_steer_angle_limits_vm(
      apply_angle, edge, v_ego, steering_angle, True, self.vm_limits, self.VM, lat_active_prev=True)
    self.assertAlmostEqual(second, edge - max_delta, places=12)

    third = apply_steer_angle_limits_vm(
      apply_angle, second, v_ego, steering_angle, True, self.vm_limits, self.VM, lat_active_prev=True)
    self.assertAlmostEqual(third, second - max_delta, places=12)

  def test_vm_prev_none_and_true_preserve_old_behavior(self):
    v_ego = 14.6
    steering_angle = -4.9
    apply_angle = -6.1

    old = apply_steer_angle_limits_vm(
      apply_angle, -5.4, v_ego, steering_angle, True, self.vm_limits, self.VM, lat_active_prev=None)
    old_prev_true = apply_steer_angle_limits_vm(
      apply_angle, -5.4, v_ego, steering_angle, True, self.vm_limits, self.VM, lat_active_prev=True)
    rising_edge = apply_steer_angle_limits_vm(
      apply_angle, -5.4, v_ego, steering_angle, True, self.vm_limits, self.VM, lat_active_prev=False)

    self.assertAlmostEqual(old, -6.1, places=12)
    self.assertEqual(old, old_prev_true)
    self.assertEqual(rising_edge, steering_angle)

  def test_vm_inactive_returns_steering_angle(self):
    for lat_active_prev in (None, False, True):
      out = apply_steer_angle_limits_vm(
        -10.0, -5.4, 14.6, -4.9, False, self.vm_limits, self.VM, lat_active_prev=lat_active_prev)
      self.assertEqual(out, -4.9)

  def test_vm_negative_and_positive_angles(self):
    v_ego = 14.6
    max_delta = self._vm_max_delta(v_ego)

    negative_edge = apply_steer_angle_limits_vm(
      -20.0, 0.0, v_ego, -10.0, True, self.vm_limits, self.VM, lat_active_prev=False)
    self.assertEqual(negative_edge, -10.0)
    negative_next = apply_steer_angle_limits_vm(
      -20.0, negative_edge, v_ego, -10.0, True, self.vm_limits, self.VM, lat_active_prev=True)
    self.assertAlmostEqual(negative_next, -10.0 - max_delta, places=12)

    positive_edge = apply_steer_angle_limits_vm(
      20.0, 0.0, v_ego, 10.0, True, self.vm_limits, self.VM, lat_active_prev=False)
    self.assertEqual(positive_edge, 10.0)
    positive_next = apply_steer_angle_limits_vm(
      20.0, positive_edge, v_ego, 10.0, True, self.vm_limits, self.VM, lat_active_prev=True)
    self.assertAlmostEqual(positive_next, 10.0 + max_delta, places=12)

  def test_vm_v_ego_zero(self):
    steering_angle = 2.0
    edge = apply_steer_angle_limits_vm(
      30.0, 0.0, 0.0, steering_angle, True, self.vm_limits, self.VM, lat_active_prev=False)
    self.assertEqual(edge, steering_angle)
    second = apply_steer_angle_limits_vm(
      30.0, edge, 0.0, steering_angle, True, self.vm_limits, self.VM, lat_active_prev=True)
    max_delta = self._vm_max_delta(1.0)
    self.assertAlmostEqual(second, edge + max_delta, places=12)
    self.assertGreaterEqual(second, -self.vm_limits.ANGLE_LIMITS.STEER_ANGLE_MAX)
    self.assertLessEqual(second, self.vm_limits.ANGLE_LIMITS.STEER_ANGLE_MAX)
    self.assertLessEqual(abs(second), get_max_angle_vm(1.0, self.VM, self.vm_limits))

  def test_vm_steer_angle_max_clip(self):
    max_angle = self.vm_limits.ANGLE_LIMITS.STEER_ANGLE_MAX
    edge = apply_steer_angle_limits_vm(
      500.0, 0.0, 14.6, 500.0, True, self.vm_limits, self.VM, lat_active_prev=False)
    self.assertEqual(edge, max_angle)
    inactive = apply_steer_angle_limits_vm(
      500.0, 0.0, 14.6, 500.0, False, self.vm_limits, self.VM, lat_active_prev=False)
    self.assertEqual(inactive, max_angle)
    negative_edge = apply_steer_angle_limits_vm(
      -500.0, 0.0, 14.6, -500.0, True, self.vm_limits, self.VM, lat_active_prev=False)
    self.assertEqual(negative_edge, -max_angle)

  def test_std_rising_edge_holds_measured_exactly_one_frame(self):
    v_ego = 10.0
    steering_angle = 1.0
    apply_angle = 50.0

    edge = apply_std_steer_angle_limits(
      apply_angle, 0.0, v_ego, steering_angle, True, self.std_limits, lat_active_prev=False)
    self.assertEqual(edge, steering_angle)

    second = apply_std_steer_angle_limits(
      apply_angle, edge, v_ego, steering_angle, True, self.std_limits, lat_active_prev=True)
    self.assertAlmostEqual(second, edge + 4.0, places=12)

    third = apply_std_steer_angle_limits(
      apply_angle, second, v_ego, steering_angle, True, self.std_limits, lat_active_prev=True)
    self.assertAlmostEqual(third, second + 4.0, places=12)

  def test_std_prev_none_and_true_preserve_old_behavior(self):
    old = apply_std_steer_angle_limits(
      50.0, 0.0, 10.0, 1.0, True, self.std_limits, lat_active_prev=None)
    old_prev_true = apply_std_steer_angle_limits(
      50.0, 0.0, 10.0, 1.0, True, self.std_limits, lat_active_prev=True)
    rising_edge = apply_std_steer_angle_limits(
      50.0, 0.0, 10.0, 1.0, True, self.std_limits, lat_active_prev=False)

    self.assertAlmostEqual(old, 4.0, places=12)
    self.assertEqual(old, old_prev_true)
    self.assertEqual(rising_edge, 1.0)

  def test_std_inactive_returns_steering_angle(self):
    for lat_active_prev in (None, False, True):
      out = apply_std_steer_angle_limits(
        50.0, 0.0, 10.0, 1.5, False, self.std_limits, lat_active_prev=lat_active_prev)
      self.assertEqual(out, 1.5)

  def test_std_negative_and_down_rate(self):
    edge = apply_std_steer_angle_limits(
      -50.0, 0.0, 10.0, -1.5, True, self.std_limits, lat_active_prev=False)
    self.assertEqual(edge, -1.5)
    second = apply_std_steer_angle_limits(
      -50.0, edge, 10.0, -1.5, True, self.std_limits, lat_active_prev=True)
    self.assertAlmostEqual(second, -5.5, places=12)

    unwind_edge = apply_std_steer_angle_limits(
      0.0, 10.0, 10.0, 10.0, True, self.std_limits, lat_active_prev=False)
    self.assertEqual(unwind_edge, 10.0)
    unwind_second = apply_std_steer_angle_limits(
      0.0, unwind_edge, 10.0, 10.0, True, self.std_limits, lat_active_prev=True)
    self.assertAlmostEqual(unwind_second, 8.0, places=12)

  def test_std_v_ego_zero(self):
    edge = apply_std_steer_angle_limits(
      50.0, 0.0, 0.0, 1.0, True, self.std_limits, lat_active_prev=False)
    self.assertEqual(edge, 1.0)
    second = apply_std_steer_angle_limits(
      50.0, edge, 0.0, 1.0, True, self.std_limits, lat_active_prev=True)
    self.assertAlmostEqual(second, 5.0, places=12)

  def test_std_steer_angle_max_clip(self):
    max_angle = self.std_limits.STEER_ANGLE_MAX
    edge = apply_std_steer_angle_limits(
      200.0, 0.0, 10.0, 100.0, True, self.std_limits, lat_active_prev=False)
    self.assertEqual(edge, max_angle)
    inactive = apply_std_steer_angle_limits(
      200.0, 0.0, 10.0, -100.0, False, self.std_limits, lat_active_prev=False)
    self.assertEqual(inactive, -max_angle)
    negative_edge = apply_std_steer_angle_limits(
      -200.0, 0.0, 10.0, -100.0, True, self.std_limits, lat_active_prev=False)
    self.assertEqual(negative_edge, -max_angle)


class TestTeslaAngleControllerEngage(unittest.TestCase):
  V_EGO = 14.6
  MEASURED = -4.9
  PLAN = -10.0

  @staticmethod
  def _make_cc(lat_active: bool, plan_angle: float):
    cc = structs.CarControl()
    cc.enabled = True
    cc.latActive = lat_active
    cc.actuators.steeringAngleDeg = plan_angle
    return cc.as_reader()

  @classmethod
  def _make_cs(cls, measured_angle: float):
    out = SimpleNamespace(
      vEgoRaw=cls.V_EGO,
      steeringAngleDeg=measured_angle,
      vEgo=cls.V_EGO,
      gasPressed=False,
      stockLkas=False,
    )
    return SimpleNamespace(out=out, hands_on_level=0, das_control={"DAS_controlCounter": 0},
                           autopark=False, ap_status={}, ap_status_ts=0,
                           autopilot_off_msgs={"DAS_status2": ({}, 0), "DAS_warningMatrix3": ({}, 0)})

  @staticmethod
  def _extract_das_angle(can_sends) -> float:
    steering_msgs = [dat for addr, dat, _ in can_sends if addr == 0x488]
    assert len(steering_msgs) == 1, f"expected one DAS_steeringControl, got {len(steering_msgs)}"
    return _decode_das_steering_control(steering_msgs[0])

  def _make_controller(self, car_model):
    CP = CarInterface.get_non_essential_params(car_model)
    CP_SP = CarInterface.get_non_essential_params_sp(CP, car_model)
    return CarController(DBC[car_model], CP, CP_SP)

  def _assert_engage_vector(self, car_model):
    controller = self._make_controller(car_model)
    CC_SP = structs.CarControlSP()
    CS = self._make_cs(self.MEASURED)
    now_nanos = 0

    # Two inactive frames establish the stale last-applied angle
    for _ in range(2):
      actuators, _ = controller.update(self._make_cc(False, self.PLAN), CC_SP, CS, now_nanos)
      self.assertAlmostEqual(actuators.steeringAngleDeg, self.MEASURED, places=6)
      now_nanos += 20_000_000

    # Frame 2: first active DAS_steeringControl frame holds the measured angle
    actuators, can_sends = controller.update(self._make_cc(True, self.PLAN), CC_SP, CS, now_nanos)
    first_active_angle = self._extract_das_angle(can_sends)
    self.assertAlmostEqual(first_active_angle, self.MEASURED, places=6)
    self.assertAlmostEqual(actuators.steeringAngleDeg, self.MEASURED, places=6)
    now_nanos += 20_000_000

    # Frame 3: not a steering cadence frame
    controller.update(self._make_cc(True, self.PLAN), CC_SP, CS, now_nanos)
    now_nanos += 20_000_000

    # Frame 4: second active DAS_steeringControl frame ramps toward the plan
    actuators, can_sends = controller.update(self._make_cc(True, self.PLAN), CC_SP, CS, now_nanos)
    second_active_angle = self._extract_das_angle(can_sends)
    max_delta = min(get_max_angle_delta_vm(self.V_EGO, controller.VM, CarControllerParams),
                    CarControllerParams.ANGLE_LIMITS.MAX_ANGLE_RATE)
    self.assertLess(second_active_angle, first_active_angle)
    self.assertGreater(abs(second_active_angle - first_active_angle), 0.0)
    self.assertLessEqual(abs(second_active_angle - first_active_angle), max_delta + 0.11)
    self.assertAlmostEqual(actuators.steeringAngleDeg, second_active_angle, delta=0.1)

  def test_modern_controller_holds_measured_then_ramps(self):
    self._assert_engage_vector(CAR.TESLA_MODEL_3)

  def test_legacy_controller_holds_measured_then_ramps(self):
    self._assert_engage_vector(CAR.TESLA_MODEL_S_HW1)


V_EGO = 14.6
MEASURED = 1.0
PLAN = 20.0


def _make_cc(lat_active: bool, plan_angle: float):
  cc = structs.CarControl()
  cc.enabled = True
  cc.latActive = lat_active
  cc.actuators.steeringAngleDeg = plan_angle
  return cc.as_reader()


class _ZeroDict(dict):
  """Stand-in for stock CAN message dicts: every signal reads as 0."""

  def __missing__(self, key):
    return 0


def _std_up_rate(v_ego: float, limits: AngleSteeringLimits) -> float:
  return float(np.interp(v_ego, limits.ANGLE_RATE_LIMIT_UP[0], limits.ANGLE_RATE_LIMIT_UP[1]))


class TestBydAngleControllerEngage(unittest.TestCase):
  def _make_controller(self):
    CP = BydInterface.get_non_essential_params(BYD_CAR.BYD_ATTO_3)
    CP_SP = BydInterface.get_non_essential_params_sp(CP, BYD_CAR.BYD_ATTO_3)
    return BydCarController(BYD_DBC[BYD_CAR.BYD_ATTO_3], CP, CP_SP)

  @staticmethod
  def _make_cs(measured_angle: float):
    out = SimpleNamespace(vEgoRaw=V_EGO, vEgo=V_EGO, steeringAngleDeg=measured_angle)
    return SimpleNamespace(out=out, lkas_hud=_ZeroDict())

  def test_rising_edge_holds_measured_then_ramps(self):
    controller = self._make_controller()
    cc_sp = structs.CarControlSP()
    cs = self._make_cs(MEASURED)
    now_nanos = 0

    for _ in range(3):
      controller.update(_make_cc(False, PLAN), cc_sp, cs, now_nanos)
      now_nanos += 20_000_000

    # Steering commands are sent on odd frames
    self.assertEqual(controller.frame % 2, 1)
    first_active, can_sends = controller.update(_make_cc(True, PLAN), cc_sp, cs, now_nanos)
    now_nanos += 20_000_000
    self.assertTrue(can_sends)
    self.assertAlmostEqual(first_active.steeringAngleDeg, MEASURED, places=6)

    controller.update(_make_cc(True, PLAN), cc_sp, cs, now_nanos)
    now_nanos += 20_000_000
    second_active, can_sends = controller.update(_make_cc(True, PLAN), cc_sp, cs, now_nanos)
    self.assertTrue(can_sends)

    max_delta = min(get_max_angle_delta_vm(V_EGO, controller.VM, BydCarControllerParams),
                    BydCarControllerParams.ANGLE_LIMITS.MAX_ANGLE_RATE)
    delta = second_active.steeringAngleDeg - first_active.steeringAngleDeg
    self.assertGreater(delta, 0.0)
    self.assertLessEqual(delta, max_delta + 1e-6)


class TestNissanAngleControllerEngage(unittest.TestCase):
  def _make_controller(self):
    CP = NissanInterface.get_non_essential_params(NISSAN_CAR.NISSAN_XTRAIL)
    CP_SP = NissanInterface.get_non_essential_params_sp(CP, NISSAN_CAR.NISSAN_XTRAIL)
    return NissanCarController(NISSAN_DBC[NISSAN_CAR.NISSAN_XTRAIL], CP, CP_SP)

  @staticmethod
  def _make_cs(measured_angle: float):
    out = SimpleNamespace(
      vEgoRaw=V_EGO,
      vEgo=V_EGO,
      steeringAngleDeg=measured_angle,
      steeringPressed=False,
      steeringTorque=0.0,
      cruiseState=SimpleNamespace(enabled=False),
    )
    return SimpleNamespace(
      out=out,
      lkas_hud_msg=_ZeroDict(),
      lkas_hud_info_msg=_ZeroDict(),
      cruise_throttle_msg=_ZeroDict(),
    )

  def test_rising_edge_holds_measured_then_ramps(self):
    controller = self._make_controller()
    cc_sp = structs.CarControlSP()
    cs = self._make_cs(MEASURED)
    now_nanos = 0

    for _ in range(3):
      controller.update(_make_cc(False, PLAN), cc_sp, cs, now_nanos)
      now_nanos += 20_000_000

    first_active, can_sends = controller.update(_make_cc(True, PLAN), cc_sp, cs, now_nanos)
    now_nanos += 20_000_000
    self.assertTrue(can_sends)
    self.assertAlmostEqual(first_active.steeringAngleDeg, MEASURED, places=6)

    second_active, can_sends = controller.update(_make_cc(True, PLAN), cc_sp, cs, now_nanos)
    self.assertTrue(can_sends)

    rate = _std_up_rate(V_EGO, NissanCarControllerParams.ANGLE_LIMITS)
    delta = second_active.steeringAngleDeg - first_active.steeringAngleDeg
    self.assertGreater(delta, 0.0)
    self.assertLessEqual(delta, rate + 1e-6)


class TestPsaAngleControllerEngage(unittest.TestCase):
  def _make_controller(self):
    car_model = PSA_CAR.PSA_PEUGEOT_208
    CP = PsaInterface.get_non_essential_params(car_model)
    CP_SP = PsaInterface.get_non_essential_params_sp(CP, car_model)
    dbc_names = {Bus.main: PSA_DBC[car_model][Bus.pt]}
    return PsaCarController(dbc_names, CP, CP_SP)

  @staticmethod
  def _make_cs(measured_angle: float):
    out = SimpleNamespace(vEgoRaw=V_EGO, steeringAngleDeg=measured_angle, steeringPressed=False)
    return SimpleNamespace(out=out, eps_active=False)

  def test_rising_edge_holds_measured_then_ramps(self):
    controller = self._make_controller()
    cc_sp = structs.CarControlSP()
    cs = self._make_cs(MEASURED)
    now_nanos = 0

    for _ in range(3):
      controller.update(_make_cc(False, PLAN), cc_sp, cs, now_nanos)
      now_nanos += 20_000_000

    # Steering commands are sent every 5th frame
    while controller.frame % 5 != 0:
      controller.update(_make_cc(True, PLAN), cc_sp, cs, now_nanos)
      now_nanos += 20_000_000

    first_active, can_sends = controller.update(_make_cc(True, PLAN), cc_sp, cs, now_nanos)
    now_nanos += 20_000_000
    self.assertTrue(can_sends)
    self.assertAlmostEqual(first_active.steeringAngleDeg, MEASURED, places=6)

    while controller.frame % 5 != 0:
      controller.update(_make_cc(True, PLAN), cc_sp, cs, now_nanos)
      now_nanos += 20_000_000

    second_active, can_sends = controller.update(_make_cc(True, PLAN), cc_sp, cs, now_nanos)
    self.assertTrue(can_sends)

    rate = _std_up_rate(V_EGO, PsaCarControllerParams.ANGLE_LIMITS)
    delta = second_active.steeringAngleDeg - first_active.steeringAngleDeg
    self.assertGreater(delta, 0.0)
    self.assertLessEqual(delta, rate + 1e-6)


class TestToyotaAngleControllerEngage(unittest.TestCase):
  OFFSET = 0.7

  def _make_controller(self):
    car_model = TOYOTA_CAR.TOYOTA_RAV4_TSS2_2023
    CP = ToyotaInterface.get_non_essential_params(car_model)
    CP_SP = ToyotaInterface.get_non_essential_params_sp(CP, car_model)
    return ToyotaCarController(TOYOTA_DBC[car_model], CP, CP_SP)

  def _make_cs(self, measured_angle: float):
    out = SimpleNamespace(
      vEgoRaw=V_EGO,
      vEgo=V_EGO,
      steeringAngleDeg=measured_angle,
      steeringAngleOffsetDeg=self.OFFSET,
      steeringTorque=0.0,
      steeringTorqueEps=0.0,
      steeringRateDeg=0.0,
      standstill=False,
      cruiseState=SimpleNamespace(standstill=False),
    )
    return SimpleNamespace(out=out, lkas_hud=_ZeroDict(), pcm_acc_status=0)

  def test_rising_edge_holds_measured_then_ramps(self):
    controller = self._make_controller()
    cc_sp = structs.CarControlSP()
    cs = self._make_cs(MEASURED)
    now_nanos = 0

    for _ in range(3):
      controller.update(_make_cc(False, PLAN), cc_sp, cs, now_nanos)
      now_nanos += 20_000_000

    # LTA steering commands are sent every 2nd frame
    while controller.frame % 2 != 0:
      controller.update(_make_cc(True, PLAN), cc_sp, cs, now_nanos)
      now_nanos += 20_000_000

    first_active, can_sends = controller.update(_make_cc(True, PLAN), cc_sp, cs, now_nanos)
    now_nanos += 20_000_000
    self.assertTrue(can_sends)
    self.assertAlmostEqual(first_active.steeringAngleDeg, MEASURED + self.OFFSET, places=6)

    while controller.frame % 2 != 0:
      controller.update(_make_cc(True, PLAN), cc_sp, cs, now_nanos)
      now_nanos += 20_000_000

    second_active, can_sends = controller.update(_make_cc(True, PLAN), cc_sp, cs, now_nanos)
    self.assertTrue(can_sends)

    rate = _std_up_rate(V_EGO, ToyotaCarControllerParams.ANGLE_LIMITS)
    delta = second_active.steeringAngleDeg - first_active.steeringAngleDeg
    self.assertGreater(delta, 0.0)
    self.assertLessEqual(delta, rate + 1e-6)


if __name__ == "__main__":
  unittest.main()
