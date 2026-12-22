#!/usr/bin/env python3
import math
import unittest
from types import SimpleNamespace

import numpy as np

from opendbc.can import CANParser
from opendbc.car import Bus, structs
from opendbc.car.byd.carcontroller import CarController as BydCarController
from opendbc.car.byd.interface import CarInterface as BydInterface
from opendbc.car.byd.values import CAR as BYD_CAR, DBC as BYD_DBC, CarControllerParams as BydCarControllerParams
from opendbc.car.lateral import get_max_angle_delta_vm
from opendbc.car.nissan.carcontroller import CarController as NissanCarController
from opendbc.car.nissan.interface import CarInterface as NissanInterface
from opendbc.car.nissan.values import CAR as NISSAN_CAR, DBC as NISSAN_DBC, CarControllerParams as NissanCarControllerParams
from opendbc.car.psa.carcontroller import CarController as PsaCarController
from opendbc.car.psa.interface import CarInterface as PsaInterface
from opendbc.car.psa.values import CAR as PSA_CAR, DBC as PSA_DBC, CarControllerParams as PsaCarControllerParams
from opendbc.car.tesla.carcontroller import CarController as TeslaCarController
from opendbc.car.tesla.interface import CarInterface as TeslaInterface
from opendbc.car.tesla.values import CANBUS, CAR as TESLA_CAR, DBC as TESLA_DBC, CarControllerParams as TeslaCarControllerParams
from opendbc.car.toyota.carcontroller import CarController as ToyotaCarController, MAX_USER_TORQUE
from opendbc.car.toyota.interface import CarInterface as ToyotaInterface
from opendbc.car.toyota.values import CAR as TOYOTA_CAR, DBC as TOYOTA_DBC, CarControllerParams as ToyotaCarControllerParams

MEASURED = 1.0
PLAN = 20.0
V_EGO = 14.6
STEP_NANOS = 20_000_000


class _ZeroDict(dict):
  """Stand-in for stock CAN message dicts: every signal reads as 0."""

  def __missing__(self, key):
    return 0


def _make_cc(lat_active: bool, plan_angle: float, enabled: bool = True):
  cc = structs.CarControl()
  cc.enabled = enabled
  cc.latActive = lat_active
  cc.actuators.steeringAngleDeg = plan_angle
  return cc.as_reader()


def _std_up_rate(v_ego: float, limits) -> float:
  return float(np.interp(v_ego, limits.ANGLE_RATE_LIMIT_UP[0], limits.ANGLE_RATE_LIMIT_UP[1]))


_CANBUS_ATTRS = ('party', 'vehicle', 'radar', 'autopilot_party', 'powertrain', 'chassis', 'autopilot_powertrain')


def _snapshot_canbus() -> dict:
  return {name: getattr(CANBUS, name) for name in _CANBUS_ATTRS}


def _restore_canbus(snapshot: dict) -> None:
  for name, value in snapshot.items():
    setattr(CANBUS, name, value)


class _BrandAdapter:
  """Deterministic harness around one real brand angle steering controller."""

  cadence_period = 1
  cadence_phase = 0
  steer_msg = ""
  steer_dbc = ""
  steer_angle_signal = ""
  steer_angle_sign = 1.0
  can_tol = 0.11

  def __init__(self):
    self.cp = self._make_cp()
    self.cp_sp = self._make_cp_sp()
    self.controller = self._make_controller()
    self.cc_sp = structs.CarControlSP()
    self.cs = self._make_cs(MEASURED)
    self.now_nanos = 0

    self.parser = CANParser(self.steer_dbc, [(self.steer_msg, math.nan)], 0)
    for state in self.parser.message_states.values():
      state.ignore_checksum = True
      state.ignore_counter = True
    self.steer_addr = self.parser.dbc.name_to_msg[self.steer_msg].address

  def _make_cp(self):
    raise NotImplementedError

  def _make_cp_sp(self):
    raise NotImplementedError

  def _make_controller(self):
    raise NotImplementedError

  def _make_cs(self, measured_angle):
    raise NotImplementedError

  def anchor(self, measured_angle: float) -> float:
    return measured_angle

  def max_up_delta(self, v_ego_raw: float) -> float:
    raise NotImplementedError

  def steering_request_matches(self, decoded: dict, active: bool) -> bool:
    raise NotImplementedError

  def is_cadence(self) -> bool:
    return self.controller.frame % self.cadence_period == self.cadence_phase

  def _update_controller(self, cc, cc_sp, cs, now_nanos):
    return self.controller.update(cc, cc_sp, cs, now_nanos)

  def step(self, lat_active: bool, plan_angle: float = PLAN, enabled: bool = True, measured=None):
    if measured is not None:
      self.cs.out.steeringAngleDeg = measured
    actuators, can_sends = self._update_controller(
      _make_cc(lat_active, plan_angle, enabled), self.cc_sp, self.cs, self.now_nanos)
    self.now_nanos += STEP_NANOS
    return actuators, can_sends

  def step_to_next_cadence(self, lat_active: bool, plan_angle: float = PLAN,
                           enabled: bool = True, measured=None):
    steps = 0
    while not self.is_cadence():
      self.step(lat_active, plan_angle, enabled, measured)
      steps += 1
      assert steps < 32, "brand cadence did not arrive"
    return self.step(lat_active, plan_angle, enabled, measured)

  def decode(self, can_sends) -> dict | None:
    frames = [frame for frame in can_sends if frame[0] == self.steer_addr]
    if not frames:
      return None
    self.parser.update([self.now_nanos, frames])
    return dict(self.parser.vl[self.steer_msg])

  def decoded_angle(self, decoded: dict) -> float:
    return self.steer_angle_sign * decoded[self.steer_angle_signal]


class _TeslaAdapter(_BrandAdapter):
  model = TESLA_CAR.TESLA_MODEL_3
  cadence_period = 2
  cadence_phase = 0
  steer_msg = "DAS_steeringControl"
  steer_angle_signal = "DAS_steeringAngleRequest"
  steer_angle_sign = -1.0
  can_tol = 0.11

  def __init__(self):
    self.steer_dbc = TESLA_DBC[self.model][Bus.party]
    super().__init__()

  def _make_cp(self):
    return TeslaInterface.get_non_essential_params(self.model)

  def _make_cp_sp(self):
    return TeslaInterface.get_non_essential_params_sp(self.cp, self.model)

  def _make_controller(self):
    original = _snapshot_canbus()
    try:
      controller = TeslaCarController(TESLA_DBC[self.model], self.cp, self.cp_sp)
      self._canbus_controller = _snapshot_canbus()
      return controller
    finally:
      _restore_canbus(original)

  def _update_controller(self, cc, cc_sp, cs, now_nanos):
    original = _snapshot_canbus()
    try:
      _restore_canbus(self._canbus_controller)
      return self.controller.update(cc, cc_sp, cs, now_nanos)
    finally:
      _restore_canbus(original)

  def _make_cs(self, measured_angle):
    out = SimpleNamespace(
      vEgoRaw=V_EGO,
      vEgo=V_EGO,
      steeringAngleDeg=measured_angle,
      gasPressed=False,
      stockLkas=False,
    )
    return SimpleNamespace(out=out, hands_on_level=0, das_control={"DAS_controlCounter": 0},
                           autopark=False, ap_status={}, ap_status_ts=0,
                           autopilot_off_msgs={"DAS_status2": ({}, 0), "DAS_warningMatrix3": ({}, 0)})

  def max_up_delta(self, v_ego_raw: float) -> float:
    v_ego_raw = max(v_ego_raw, 1.0)
    return min(get_max_angle_delta_vm(v_ego_raw, self.controller.VM, TeslaCarControllerParams),
               TeslaCarControllerParams.ANGLE_LIMITS.MAX_ANGLE_RATE)

  def steering_request_matches(self, decoded: dict, active: bool) -> bool:
    return math.isclose(decoded["DAS_steeringControlType"], 1 if active else 0, abs_tol=1e-6)


class _TeslaModernAdapter(_TeslaAdapter):
  model = TESLA_CAR.TESLA_MODEL_3


class _TeslaLegacyAdapter(_TeslaAdapter):
  model = TESLA_CAR.TESLA_MODEL_S_HW1


class _BydAdapter(_BrandAdapter):
  model = BYD_CAR.BYD_ATTO_3
  cadence_period = 2
  cadence_phase = 1
  steer_msg = "STEERING_MODULE_ADAS"
  steer_angle_signal = "STEER_ANGLE"
  can_tol = 0.11

  def __init__(self):
    self.steer_dbc = BYD_DBC[self.model][Bus.pt]
    super().__init__()

  def _make_cp(self):
    return BydInterface.get_non_essential_params(self.model)

  def _make_cp_sp(self):
    return BydInterface.get_non_essential_params_sp(self.cp, self.model)

  def _make_controller(self):
    return BydCarController(BYD_DBC[self.model], self.cp, self.cp_sp)

  def _make_cs(self, measured_angle):
    out = SimpleNamespace(
      vEgoRaw=V_EGO,
      vEgo=V_EGO,
      steeringAngleDeg=measured_angle,
      steeringPressed=False,
      steeringTorque=0.0,
      steeringDisengage=False,
      gasPressed=False,
    )
    return SimpleNamespace(out=out, lkas_hud=_ZeroDict())

  def max_up_delta(self, v_ego_raw: float) -> float:
    v_ego_raw = max(v_ego_raw, 1.0)
    return min(get_max_angle_delta_vm(v_ego_raw, self.controller.VM, BydCarControllerParams),
               BydCarControllerParams.ANGLE_LIMITS.MAX_ANGLE_RATE)

  def steering_request_matches(self, decoded: dict, active: bool) -> bool:
    return math.isclose(decoded["STEER_REQ"], 1 if active else 0, abs_tol=1e-6)


class _NissanAdapter(_BrandAdapter):
  model = NISSAN_CAR.NISSAN_XTRAIL
  cadence_period = 1
  cadence_phase = 0
  steer_msg = "LKAS"
  steer_angle_signal = "DESIRED_ANGLE"
  can_tol = 0.011

  def __init__(self):
    self.steer_dbc = NISSAN_DBC[self.model][Bus.pt]
    super().__init__()

  def _make_cp(self):
    return NissanInterface.get_non_essential_params(self.model)

  def _make_cp_sp(self):
    return NissanInterface.get_non_essential_params_sp(self.cp, self.model)

  def _make_controller(self):
    return NissanCarController(NISSAN_DBC[self.model], self.cp, self.cp_sp)

  def _make_cs(self, measured_angle):
    out = SimpleNamespace(
      vEgoRaw=V_EGO,
      vEgo=V_EGO,
      steeringAngleDeg=measured_angle,
      steeringPressed=False,
      steeringTorque=0.0,
      gasPressed=False,
      cruiseState=SimpleNamespace(enabled=False),
    )
    return SimpleNamespace(
      out=out,
      lkas_hud_msg=_ZeroDict(),
      lkas_hud_info_msg=_ZeroDict(),
      cruise_throttle_msg=_ZeroDict(),
    )

  def max_up_delta(self, v_ego_raw: float) -> float:
    return _std_up_rate(v_ego_raw, NissanCarControllerParams.ANGLE_LIMITS)

  def steering_request_matches(self, decoded: dict, active: bool) -> bool:
    return math.isclose(decoded["LKA_ACTIVE"], 1 if active else 0, abs_tol=1e-6)


class _PsaAdapter(_BrandAdapter):
  model = PSA_CAR.PSA_PEUGEOT_208
  cadence_period = 5
  cadence_phase = 0
  steer_msg = "LANE_KEEP_ASSIST"
  steer_angle_signal = "SET_ANGLE"
  can_tol = 0.11

  def __init__(self):
    self.steer_dbc = PSA_DBC[self.model][Bus.pt]
    super().__init__()

  def _make_cp(self):
    return PsaInterface.get_non_essential_params(self.model)

  def _make_cp_sp(self):
    return PsaInterface.get_non_essential_params_sp(self.cp, self.model)

  def _make_controller(self):
    dbc_names = {Bus.main: PSA_DBC[self.model][Bus.pt]}
    return PsaCarController(dbc_names, self.cp, self.cp_sp)

  def _make_cs(self, measured_angle):
    out = SimpleNamespace(
      vEgoRaw=V_EGO,
      vEgo=V_EGO,
      steeringAngleDeg=measured_angle,
      steeringPressed=False,
      gasPressed=False,
    )
    return SimpleNamespace(out=out, eps_active=False)

  def max_up_delta(self, v_ego_raw: float) -> float:
    return _std_up_rate(v_ego_raw, PsaCarControllerParams.ANGLE_LIMITS)

  def steering_request_matches(self, decoded: dict, active: bool) -> bool:
    return math.isclose(decoded["TORQUE_FACTOR"], 100 if active else 0, abs_tol=1e-6)


class _ToyotaAdapter(_BrandAdapter):
  model = TOYOTA_CAR.TOYOTA_RAV4_TSS2_2023
  offset = 0.7
  cadence_period = 2
  cadence_phase = 0
  steer_msg = "STEERING_LTA"
  steer_angle_signal = "STEER_ANGLE_CMD"
  can_tol = 0.058

  def __init__(self):
    self.steer_dbc = TOYOTA_DBC[self.model][Bus.pt]
    super().__init__()

  def _make_cp(self):
    return ToyotaInterface.get_non_essential_params(self.model)

  def _make_cp_sp(self):
    return ToyotaInterface.get_non_essential_params_sp(self.cp, self.model)

  def _make_controller(self):
    return ToyotaCarController(TOYOTA_DBC[self.model], self.cp, self.cp_sp)

  def _make_cs(self, measured_angle):
    out = SimpleNamespace(
      vEgoRaw=V_EGO,
      vEgo=V_EGO,
      steeringAngleDeg=measured_angle,
      steeringAngleOffsetDeg=self.offset,
      steeringTorque=0.0,
      steeringTorqueEps=0.0,
      steeringRateDeg=0.0,
      standstill=False,
      cruiseState=SimpleNamespace(standstill=False),
      gasPressed=False,
    )
    return SimpleNamespace(out=out, lkas_hud=_ZeroDict(), pcm_acc_status=0)

  def anchor(self, measured_angle: float) -> float:
    return measured_angle + self.offset

  def max_up_delta(self, v_ego_raw: float) -> float:
    return _std_up_rate(v_ego_raw, ToyotaCarControllerParams.ANGLE_LIMITS)

  def steering_request_matches(self, decoded: dict, active: bool) -> bool:
    expected = 1 if active else 0
    return math.isclose(decoded["STEER_REQUEST"], expected, abs_tol=1e-6) and \
           math.isclose(decoded["STEER_REQUEST_2"], expected, abs_tol=1e-6)


class _AngleScenarioBase:
  """Shared deterministic per-brand scenario matrix."""

  def new_adapter(self):
    raise NotImplementedError

  def test_engage_in_curve_holds_measured_then_ramps(self):
    adapter = self.new_adapter()
    anchor = adapter.anchor(MEASURED)

    # Inactive frames track the measured angle.
    for _ in range(2):
      actuators, can_sends = adapter.step_to_next_cadence(False, PLAN, measured=MEASURED)
      decoded = adapter.decode(can_sends)
      assert decoded is not None
      self.assertAlmostEqual(actuators.steeringAngleDeg, anchor, places=6)
      self.assertAlmostEqual(adapter.decoded_angle(decoded), anchor, delta=adapter.can_tol)
      self.assertTrue(adapter.steering_request_matches(decoded, False))

    # First active cadence frame holds the measured angle (Toyota includes offset).
    first_active, can_sends = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = adapter.decode(can_sends)
    assert decoded is not None
    self.assertAlmostEqual(first_active.steeringAngleDeg, anchor, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), anchor, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

    # Next active cadence frame ramps toward the plan within the brand rate limit.
    second_active, can_sends = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = adapter.decode(can_sends)
    assert decoded is not None
    delta = second_active.steeringAngleDeg - anchor
    max_delta = adapter.max_up_delta(V_EGO)
    self.assertGreater(delta, 0.0)
    self.assertLessEqual(delta, max_delta + 1e-6)
    self.assertAlmostEqual(second_active.steeringAngleDeg, adapter.decoded_angle(decoded), delta=adapter.can_tol)
    self.assertAlmostEqual(adapter.decoded_angle(decoded) - anchor, delta, delta=2 * adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

  def test_gas_override_produces_identical_steering_output(self):
    """Controller invariance check: these angle controllers ignore gasPressed (no gas override path)."""
    no_gas = self.new_adapter()
    with_gas = self.new_adapter()
    no_gas.cs.out.gasPressed = False
    with_gas.cs.out.gasPressed = True

    for lat_active in (False, False, True, True, True):
      act_no_gas, sends_no_gas = no_gas.step_to_next_cadence(lat_active, PLAN, measured=MEASURED)
      act_with_gas, sends_with_gas = with_gas.step_to_next_cadence(lat_active, PLAN, measured=MEASURED)
      self.assertAlmostEqual(act_no_gas.steeringAngleDeg, act_with_gas.steeringAngleDeg, places=12)

      decoded_no_gas = no_gas.decode(sends_no_gas)
      decoded_with_gas = with_gas.decode(sends_with_gas)
      assert decoded_no_gas is not None and decoded_with_gas is not None
      self.assertEqual(decoded_no_gas, decoded_with_gas)

  def test_standstill_anchor_and_ramp_without_nan(self):
    adapter = self.new_adapter()
    adapter.cs.out.vEgoRaw = 0.0
    adapter.cs.out.vEgo = 0.0
    anchor = adapter.anchor(MEASURED)

    adapter.step_to_next_cadence(False, PLAN, measured=MEASURED)
    first_active, can_sends = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = adapter.decode(can_sends)
    assert decoded is not None
    self.assertTrue(math.isfinite(first_active.steeringAngleDeg))
    self.assertAlmostEqual(first_active.steeringAngleDeg, anchor, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), anchor, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

    second_active, can_sends = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = adapter.decode(can_sends)
    assert decoded is not None
    self.assertTrue(math.isfinite(second_active.steeringAngleDeg))
    self.assertTrue(math.isfinite(adapter.decoded_angle(decoded)))
    delta = second_active.steeringAngleDeg - anchor
    max_delta = adapter.max_up_delta(0.0)
    self.assertGreater(delta, 0.0)
    self.assertLessEqual(delta, max_delta + 1e-6)
    self.assertAlmostEqual(second_active.steeringAngleDeg, adapter.decoded_angle(decoded), delta=adapter.can_tol)

  def test_mads_lateral_only_matches_combined(self):
    """Controller invariance check: angle steering output ignores CC.enabled/CC_SP.mads."""
    mads = self.new_adapter()
    combined = self.new_adapter()
    mads.cc_sp.mads.available = True
    mads.cc_sp.mads.enabled = True
    mads.cc_sp.mads.active = True
    mads.cc_sp.mads.state = structs.ModularAssistiveDrivingSystem.ModularAssistiveDrivingSystemState.enabled

    for lat_active in (False, False, True, True, True):
      act_mads, sends_mads = mads.step_to_next_cadence(lat_active, PLAN, enabled=False, measured=MEASURED)
      act_combined, sends_combined = combined.step_to_next_cadence(lat_active, PLAN, enabled=True, measured=MEASURED)
      self.assertAlmostEqual(act_mads.steeringAngleDeg, act_combined.steeringAngleDeg, places=12)

      decoded_mads = mads.decode(sends_mads)
      decoded_combined = combined.decode(sends_combined)
      assert decoded_mads is not None and decoded_combined is not None
      self.assertEqual(decoded_mads, decoded_combined)


class TestTeslaModernAngleScenarios(_AngleScenarioBase, unittest.TestCase):
  def new_adapter(self):
    return _TeslaModernAdapter()

  def test_hands_on_level_three_disables_then_reanchors(self):
    adapter = self.new_adapter()
    adapter.step_to_next_cadence(False, PLAN, measured=MEASURED)

    first_active, sends = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(first_active.steeringAngleDeg, MEASURED, places=6)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

    second_active, _ = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    self.assertGreater(second_active.steeringAngleDeg, MEASURED)

    # hands_on_level >= 3 makes Tesla send inactive/measured frames.
    adapter.cs.hands_on_level = 3
    override_measured = 2.5
    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=override_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, override_measured, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), override_measured, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, False))

    override_measured_2 = 3.0
    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=override_measured_2)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, override_measured_2, places=6)
    self.assertTrue(adapter.steering_request_matches(decoded, False))

    # Dropping hands-on below 3 re-anchors at the current measured angle.
    adapter.cs.hands_on_level = 2
    reengage_measured = 3.5
    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=reengage_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, reengage_measured, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), reengage_measured, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=reengage_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    delta = acts.steeringAngleDeg - reengage_measured
    self.assertGreater(delta, 0.0)
    self.assertLessEqual(delta, adapter.max_up_delta(V_EGO) + 1e-6)
    self.assertTrue(adapter.steering_request_matches(decoded, True))


class TestTeslaLegacyAngleScenarios(_AngleScenarioBase, unittest.TestCase):
  def new_adapter(self):
    return _TeslaLegacyAdapter()

  def test_hands_on_level_three_disables_then_reanchors(self):
    adapter = self.new_adapter()
    adapter.step_to_next_cadence(False, PLAN, measured=MEASURED)

    first_active, sends = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(first_active.steeringAngleDeg, MEASURED, places=6)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

    adapter.cs.hands_on_level = 3
    override_measured = -4.0
    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=override_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, override_measured, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), override_measured, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, False))

    adapter.cs.hands_on_level = 0
    reengage_measured = -3.5
    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=reengage_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, reengage_measured, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), reengage_measured, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=reengage_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    delta = abs(acts.steeringAngleDeg - reengage_measured)
    self.assertGreater(delta, 0.0)
    self.assertLessEqual(delta, adapter.max_up_delta(V_EGO) + 1e-6)


class TestBydAngleScenarios(_AngleScenarioBase, unittest.TestCase):
  def new_adapter(self):
    return _BydAdapter()

  def test_lat_active_false_disengage_then_reanchor(self):
    adapter = self.new_adapter()
    self.assertFalse(adapter.cp.steerAtStandstill)
    adapter.step_to_next_cadence(False, PLAN, measured=MEASURED)

    first_active, sends = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(first_active.steeringAngleDeg, MEASURED, places=6)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

    second_active, _ = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    self.assertGreater(second_active.steeringAngleDeg, MEASURED)

    # Disengage via CC.latActive False: output returns to the measured angle.
    disengage_measured = 2.5
    acts, sends = adapter.step_to_next_cadence(False, PLAN, measured=disengage_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, disengage_measured, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), disengage_measured, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, False))

    # Re-engage: first active cadence re-anchors at the current measured angle.
    reengage_measured = 3.0
    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=reengage_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, reengage_measured, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), reengage_measured, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=reengage_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    delta = acts.steeringAngleDeg - reengage_measured
    self.assertGreater(delta, 0.0)
    self.assertLessEqual(delta, adapter.max_up_delta(V_EGO) + 1e-6)

  def test_override_state_lat_active_disengage_then_reanchor(self):
    adapter = self.new_adapter()
    adapter.step_to_next_cadence(False, PLAN, measured=MEASURED)

    first_active, sends = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(first_active.steeringAngleDeg, MEASURED, places=6)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

    second_active, _ = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    self.assertGreater(second_active.steeringAngleDeg, MEASURED)

    # BYD CarState derives steeringPressed/steeringDisengage from EPS torque
    # (STEER_DRIVER_OVERRIDE=10, STEER_DRIVER_DISENGAGE=30). The BYD controller
    # has no hands-on path, so a driver override drops CC.latActive upstream.
    adapter.cs.out.steeringTorque = BydCarControllerParams.STEER_DRIVER_DISENGAGE + 5.0
    adapter.cs.out.steeringPressed = True
    adapter.cs.out.steeringDisengage = True
    override_measured = 2.5
    acts, sends = adapter.step_to_next_cadence(False, PLAN, measured=override_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, override_measured, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), override_measured, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, False))
    self.assertAlmostEqual(decoded["ANGLE_RATE_LIMIT_UPPER"], 0, places=6)
    self.assertAlmostEqual(decoded["ANGLE_RATE_LIMIT_LOWER"], 0, places=6)

    # Clearing the override and re-engaging re-anchors at the measured angle.
    adapter.cs.out.steeringTorque = 0.0
    adapter.cs.out.steeringPressed = False
    adapter.cs.out.steeringDisengage = False
    reengage_measured = 3.0
    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=reengage_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, reengage_measured, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), reengage_measured, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, True))
    self.assertAlmostEqual(decoded["ANGLE_RATE_LIMIT_UPPER"], 299, places=6)

    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=reengage_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    delta = acts.steeringAngleDeg - reengage_measured
    self.assertGreater(delta, 0.0)
    self.assertLessEqual(delta, adapter.max_up_delta(V_EGO) + 1e-6)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

  def test_standstill_lat_inactive_then_moving_reanchor(self):
    adapter = self.new_adapter()
    adapter.cs.out.vEgoRaw = 0.0
    adapter.cs.out.vEgo = 0.0

    acts, sends = adapter.step_to_next_cadence(False, PLAN, measured=MEASURED)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, MEASURED, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), MEASURED, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, False))

    adapter.cs.out.vEgoRaw = V_EGO
    adapter.cs.out.vEgo = V_EGO
    moving_measured = 2.5
    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=moving_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, moving_measured, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), moving_measured, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=moving_measured)
    delta = acts.steeringAngleDeg - moving_measured
    self.assertGreater(delta, 0.0)
    self.assertLessEqual(delta, adapter.max_up_delta(V_EGO) + 1e-6)


class TestNissanAngleScenarios(_AngleScenarioBase, unittest.TestCase):
  def new_adapter(self):
    return _NissanAdapter()

  def test_steering_pressed_scales_lkas_torque_and_keeps_angle_valid(self):
    adapter = self.new_adapter()
    reference = self.new_adapter()
    adapter.step_to_next_cadence(False, PLAN, measured=MEASURED)
    reference.step_to_next_cadence(False, PLAN, measured=MEASURED)

    adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    reference.step_to_next_cadence(True, PLAN, measured=MEASURED)

    adapter.cs.out.steeringPressed = True
    adapter.cs.out.steeringTorque = 2.0
    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    ref_acts, ref_sends = reference.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = adapter.decode(sends)
    ref_decoded = reference.decode(ref_sends)
    assert decoded is not None and ref_decoded is not None

    expected_max_torque = max(
      NissanCarControllerParams.LKAS_MIN_TORQUE,
      NissanCarControllerParams.LKAS_MAX_TORQUE - 0.6 * max(
        0.0, abs(adapter.cs.out.steeringTorque) - NissanCarControllerParams.STEER_THRESHOLD),
    )
    self.assertAlmostEqual(decoded["MAX_TORQUE"], expected_max_torque, delta=0.011)
    self.assertLessEqual(decoded["MAX_TORQUE"], NissanCarControllerParams.LKAS_MAX_TORQUE)
    self.assertGreaterEqual(decoded["MAX_TORQUE"], NissanCarControllerParams.LKAS_MIN_TORQUE)
    self.assertEqual(decoded["LKA_ACTIVE"], 1)
    self.assertAlmostEqual(acts.steeringAngleDeg, ref_acts.steeringAngleDeg, places=12)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), adapter.decoded_angle(ref_decoded), delta=adapter.can_tol)
    self.assertTrue(math.isfinite(acts.steeringAngleDeg))
    self.assertAlmostEqual(adapter.decoded_angle(decoded), acts.steeringAngleDeg, delta=adapter.can_tol)

    # Large override torque clamps the scaled max torque at LKAS_MIN_TORQUE.
    adapter.cs.out.steeringTorque = 5.0
    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(decoded["MAX_TORQUE"], NissanCarControllerParams.LKAS_MIN_TORQUE, delta=0.011)
    self.assertEqual(decoded["LKA_ACTIVE"], 1)
    self.assertTrue(math.isfinite(acts.steeringAngleDeg))
    self.assertAlmostEqual(adapter.decoded_angle(decoded), acts.steeringAngleDeg, delta=adapter.can_tol)


class TestPsaAngleScenarios(_AngleScenarioBase, unittest.TestCase):
  def new_adapter(self):
    return _PsaAdapter()

  def test_eps_status_sequence_and_inactive_reset(self):
    # Normal active progression starts at READY (2) and steps 2 -> 3 -> 4.
    adapter = self.new_adapter()
    self.assertEqual(adapter.controller.status, 2)

    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(decoded["STATUS"], 3, places=6)
    self.assertAlmostEqual(acts.steeringAngleDeg, MEASURED, places=6)

    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(decoded["STATUS"], 4, places=6)
    self.assertGreater(acts.steeringAngleDeg, MEASURED)

    # Inactive frame resets status to READY (2) and reports the measured angle.
    acts, sends = adapter.step_to_next_cadence(False, PLAN, measured=MEASURED)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(decoded["STATUS"], 2, places=6)
    self.assertAlmostEqual(decoded["TORQUE_FACTOR"], 0, places=6)
    self.assertAlmostEqual(acts.steeringAngleDeg, MEASURED, places=6)

    # eps_active immediately authorizes on the active cadence, then resets inactive.
    eps_active = self.new_adapter()
    eps_active.cs.eps_active = True
    acts, sends = eps_active.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = eps_active.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(decoded["STATUS"], 4, places=6)
    self.assertAlmostEqual(decoded["TORQUE_FACTOR"], 100, places=6)
    self.assertAlmostEqual(acts.steeringAngleDeg, MEASURED, places=6)

    acts, sends = eps_active.step_to_next_cadence(False, PLAN, measured=MEASURED)
    decoded = eps_active.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(decoded["STATUS"], 2, places=6)
    self.assertAlmostEqual(decoded["TORQUE_FACTOR"], 0, places=6)
    self.assertAlmostEqual(acts.steeringAngleDeg, MEASURED, places=6)

    # steeringPressed also immediately authorizes on the active cadence.
    pressed = self.new_adapter()
    pressed.cs.out.steeringPressed = True
    acts, sends = pressed.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = pressed.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(decoded["STATUS"], 4, places=6)
    self.assertAlmostEqual(decoded["TORQUE_FACTOR"], 100, places=6)
    self.assertAlmostEqual(acts.steeringAngleDeg, MEASURED, places=6)


class TestToyotaAngleScenarios(_AngleScenarioBase, unittest.TestCase):
  def new_adapter(self):
    return _ToyotaAdapter()

  def test_steering_torque_override_disables_lta_then_reanchors(self):
    adapter = self.new_adapter()
    self.assertFalse(adapter.cp.steerAtStandstill)
    offset = adapter.offset
    adapter.step_to_next_cadence(False, PLAN, measured=MEASURED)

    first_active, sends = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(first_active.steeringAngleDeg, MEASURED + offset, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), MEASURED + offset, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

    second_active, _ = adapter.step_to_next_cadence(True, PLAN, measured=MEASURED)
    self.assertGreater(second_active.steeringAngleDeg, MEASURED + offset)

    # Driver torque above MAX_USER_TORQUE cuts LTA and the limiter goes inactive.
    adapter.cs.out.steeringTorque = MAX_USER_TORQUE + 100
    override_measured = 3.0
    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=override_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, override_measured + offset, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), override_measured + offset, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, False))

    # Once torque drops, the next active cadence re-anchors at the current measured angle.
    adapter.cs.out.steeringTorque = 0.0
    reengage_measured = 4.0
    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=reengage_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, reengage_measured + offset, places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), reengage_measured + offset, delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=reengage_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    delta = acts.steeringAngleDeg - (reengage_measured + offset)
    self.assertGreater(delta, 0.0)
    self.assertLessEqual(delta, adapter.max_up_delta(V_EGO) + 1e-6)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

  def test_standstill_lat_inactive_then_moving_reanchor(self):
    adapter = self.new_adapter()
    adapter.cs.out.vEgoRaw = 0.0
    adapter.cs.out.vEgo = 0.0

    acts, sends = adapter.step_to_next_cadence(False, PLAN, measured=MEASURED)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, adapter.anchor(MEASURED), places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), adapter.anchor(MEASURED), delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, False))

    adapter.cs.out.vEgoRaw = V_EGO
    adapter.cs.out.vEgo = V_EGO
    moving_measured = 2.5
    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=moving_measured)
    decoded = adapter.decode(sends)
    assert decoded is not None
    self.assertAlmostEqual(acts.steeringAngleDeg, adapter.anchor(moving_measured), places=6)
    self.assertAlmostEqual(adapter.decoded_angle(decoded), adapter.anchor(moving_measured), delta=adapter.can_tol)
    self.assertTrue(adapter.steering_request_matches(decoded, True))

    acts, sends = adapter.step_to_next_cadence(True, PLAN, measured=moving_measured)
    delta = acts.steeringAngleDeg - adapter.anchor(moving_measured)
    self.assertGreater(delta, 0.0)
    self.assertLessEqual(delta, adapter.max_up_delta(V_EGO) + 1e-6)


if __name__ == "__main__":
  unittest.main()
