import copy
import functools
import importlib.util
import math
import os
import re
import shutil
import unittest
from pathlib import Path

import numpy as np

from opendbc.car import Bus, DT_CTRL, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.lateral import MAX_LATERAL_ACCEL as PY_MAX_LATERAL_ACCEL
from opendbc.car.lateral import MAX_LATERAL_JERK as PY_MAX_LATERAL_JERK
from opendbc.car.values import PLATFORMS
from opendbc.car.vehicle_model import VehicleModel, calc_slip_factor

from opendbc.car.byd.carcontroller import CarController as BydCarController
from opendbc.car.byd.carcontroller import get_safety_CP as byd_get_safety_CP
from opendbc.car.byd.values import CAR as BYD_CAR
from opendbc.car.byd.values import DBC as BYD_DBC
from opendbc.car.byd.values import CarControllerParams as BydCarControllerParams
from opendbc.car.ford.values import CAR as FORD_CAR
from opendbc.car.ford.values import CarControllerParams as FordCarControllerParams
from opendbc.car.nissan.carcontroller import CarController as NissanCarController
from opendbc.car.nissan.values import CAR as NISSAN_CAR
from opendbc.car.nissan.values import DBC as NISSAN_DBC
from opendbc.car.nissan.values import CarControllerParams as NissanCarControllerParams
from opendbc.car.psa.carcontroller import CarController as PsaCarController
from opendbc.car.psa.values import CAR as PSA_CAR
from opendbc.car.psa.values import DBC as PSA_DBC
from opendbc.car.psa.values import CarControllerParams as PsaCarControllerParams
from opendbc.car.subaru.values import SubaruFlags
from opendbc.car.tesla.carcontroller import CarController as TeslaCarController
from opendbc.car.tesla.carcontroller import get_safety_CP as tesla_get_safety_CP
from opendbc.car.tesla.interface import CarInterface as TeslaInterface
from opendbc.car.tesla.values import CANBUS
from opendbc.car.tesla.values import CAR as TESLA_CAR
from opendbc.car.tesla.values import DBC as TESLA_DBC
from opendbc.car.tesla.values import LEGACY_CARS as TESLA_LEGACY_CARS
from opendbc.car.tesla.values import CarControllerParams as TeslaCarControllerParams
from opendbc.car.toyota.carcontroller import CarController as ToyotaCarController
from opendbc.car.toyota.values import CAR as TOYOTA_CAR
from opendbc.car.toyota.values import DBC as TOYOTA_DBC
from opendbc.car.toyota.values import CarControllerParams as ToyotaCarControllerParams

SAFETY_DIR = Path(__file__).resolve().parents[2] / 'safety'

REQUIRED_LIMIT_FIELDS_BASIC = ('max_angle', 'angle_deg_to_can', 'frequency')
REQUIRED_LIMIT_FIELDS_LOOKUP = ('max_angle', 'angle_deg_to_can', 'angle_rate_up_lookup', 'angle_rate_down_lookup')
REQUIRED_PARAM_FIELDS = ('slip_factor', 'steer_ratio', 'wheelbase')
REQUIRED_CURVATURE_FIELDS = ('max_curvature', 'curvature_to_can', 'frequency',
                             'max_curvature_error', 'curvature_error_min_speed', 'max_steer_power')

LOOKUP_TEST_SPEEDS = (0.0, 1.0, 5.0, 10.0, 15.0, 25.0, 30.0, 40.0)

_C_HEX_LITERAL_RE = re.compile(
  r'0[xX][0-9a-fA-F]+(?:[uU](?:ll|LL|[lL])?|(?:ll|LL|[lL])[uU]?)?'
)
_C_FLOAT_LITERAL_RE = re.compile(
  r'(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?:[fFlL])?'
)
_C_INT_LITERAL_RE = re.compile(
  r'\d+(?:[uU](?:ll|LL|[lL])?|(?:ll|LL|[lL])[uU]?)?'
)
_C_IDENT_RE = re.compile(r'[A-Za-z_]\w*')
_C_INT_SUFFIX_RE = re.compile(r'[uUlL]+$')


def _strip_c_comments(source: str) -> str:
  out = []
  i = 0
  n = len(source)
  state = 'code'
  while i < n:
    c = source[i]
    if state == 'code':
      if c == '/' and i + 1 < n and source[i + 1] == '/':
        state = 'line'
        i += 2
      elif c == '/' and i + 1 < n and source[i + 1] == '*':
        state = 'block'
        out.append(' ')
        i += 2
      elif c == '"':
        state = 'string'
        out.append(c)
        i += 1
      elif c == "'":
        state = 'char'
        out.append(c)
        i += 1
      else:
        out.append(c)
        i += 1
    elif state == 'line':
      if c == '\n':
        state = 'code'
        out.append('\n')
      i += 1
    elif state == 'block':
      if c == '*' and i + 1 < n and source[i + 1] == '/':
        state = 'code'
        out.append(' ')
        i += 2
      else:
        if c == '\n':
          out.append('\n')
        i += 1
    elif state == 'string':
      out.append(c)
      if c == '\\' and i + 1 < n:
        out.append(source[i + 1])
        i += 2
      else:
        if c == '"':
          state = 'code'
        i += 1
    else:
      out.append(c)
      if c == '\\' and i + 1 < n:
        out.append(source[i + 1])
        i += 2
      else:
        if c == "'":
          state = 'code'
        i += 1
  if state == 'block':
    raise ValueError('Unterminated block comment')
  return ''.join(out)


def _skip_quoted(text: str, index: int) -> int:
  quote = text[index]
  i = index + 1
  while i < len(text):
    if text[i] == '\\':
      i += 2
    elif text[i] == quote:
      return i + 1
    else:
      i += 1
  raise ValueError('Unterminated string or character literal')


def _matching_brace(text: str, start: int) -> int:
  if text[start] != '{':
    raise ValueError(f'Expected opening brace at index {start}')
  depth = 0
  i = start
  while i < len(text):
    ch = text[i]
    if ch in ('"', "'"):
      i = _skip_quoted(text, i)
      continue
    if ch == '{':
      depth += 1
    elif ch == '}':
      depth -= 1
      if depth == 0:
        return i
    i += 1
  raise ValueError('Unbalanced braces in C initializer')


def _split_top_level(text: str, delimiter: str = ',') -> list[str]:
  parts = []
  start = 0
  brace_depth = 0
  paren_depth = 0
  i = 0
  n = len(text)
  while i < n:
    ch = text[i]
    if ch in ('"', "'"):
      i = _skip_quoted(text, i)
      continue
    if ch == '{':
      brace_depth += 1
    elif ch == '}':
      brace_depth -= 1
    elif ch == '(':
      paren_depth += 1
    elif ch == ')':
      paren_depth -= 1
    elif ch == delimiter and brace_depth == 0 and paren_depth == 0:
      parts.append(text[start:i])
      start = i + 1
    i += 1
  if brace_depth != 0 or paren_depth != 0:
    raise ValueError('Unbalanced braces or parentheses in C expression')
  parts.append(text[start:])
  return parts


def _tokenize_c_expr(expr: str) -> list[tuple[str, object]]:
  tokens: list[tuple[str, object]] = []
  i = 0
  n = len(expr)
  while i < n:
    c = expr[i]
    if c.isspace():
      i += 1
      continue
    if c in '+-*/()':
      tokens.append(('op', c))
      i += 1
      continue
    if c.isdigit() or (c == '.' and i + 1 < n and expr[i + 1].isdigit()):
      match = None
      kind = None
      for candidate_kind, pattern in (
        ('hex', _C_HEX_LITERAL_RE),
        ('float', _C_FLOAT_LITERAL_RE),
        ('int', _C_INT_LITERAL_RE),
      ):
        candidate = pattern.match(expr, i)
        if candidate is not None:
          match = candidate
          kind = candidate_kind
          break
      if match is None:
        raise ValueError(f'Invalid numeric literal in C expression {expr!r}')
      end = match.end()
      if end < n and (expr[end].isalnum() or expr[end] in '_.'):
        raise ValueError(f'Invalid numeric literal/suffix in C expression {expr!r}')
      text = match.group(0)
      if kind == 'hex':
        digits = re.match(r'0[xX][0-9a-fA-F]+', text).group(0)
        tokens.append(('num', int(digits, 16)))
      elif kind == 'float':
        number = text[:-1] if text[-1] in 'fFlL' else text
        tokens.append(('num', float(number)))
      else:
        number = _C_INT_SUFFIX_RE.sub('', text)
        tokens.append(('num', int(number, 10)))
      i = end
      continue
    ident = _C_IDENT_RE.match(expr, i)
    if ident is not None:
      tokens.append(('name', ident.group(0)))
      i = ident.end()
      continue
    raise ValueError(f'Unsupported character {c!r} in C expression {expr!r}')
  return tokens


class _CExprParser:
  def __init__(self, expr: str, tokens: list[tuple[str, object]], env: dict[str, float]):
    self.expr = expr
    self.tokens = tokens
    self.env = env
    self.pos = 0

  def _peek(self):
    return self.tokens[self.pos] if self.pos < len(self.tokens) else (None, None)

  def _consume(self):
    token = self._peek()
    self.pos += 1
    return token

  def parse(self):
    if not self.tokens:
      raise ValueError('Empty C expression')
    value = self._parse_expr()
    if self.pos != len(self.tokens):
      raise ValueError(f'Unexpected token {self._peek()[1]!r} in C expression {self.expr!r}')
    return value

  def _parse_expr(self):
    value = self._parse_term()
    while True:
      kind, op = self._peek()
      if kind != 'op' or op not in '+-':
        return value
      self._consume()
      right = self._parse_term()
      value = value + right if op == '+' else value - right

  def _parse_term(self):
    value = self._parse_unary()
    while True:
      kind, op = self._peek()
      if kind != 'op' or op not in '*/':
        return value
      self._consume()
      right = self._parse_unary()
      if op == '*':
        value = value * right
      elif right == 0:
        raise ValueError(f'Division by zero in C expression {self.expr!r}')
      elif isinstance(value, int) and isinstance(right, int):
        quotient = abs(value) // abs(right)
        value = -quotient if (value < 0) != (right < 0) else quotient
      else:
        value = value / right

  def _parse_unary(self):
    kind, op = self._peek()
    if kind == 'op' and op in '+-':
      self._consume()
      value = self._parse_unary()
      return value if op == '+' else -value
    return self._parse_primary()

  def _parse_primary(self):
    kind, value = self._consume()
    if kind == 'num':
      return value
    if kind == 'name':
      if value in self.env:
        return self.env[value]
      raise ValueError(f'Unknown identifier {value!r} in C expression {self.expr!r}')
    if kind == 'op' and value == '(':
      inner = self._parse_expr()
      close_kind, close_value = self._consume()
      if close_kind != 'op' or close_value != ')':
        raise ValueError(f'Unbalanced parentheses in C expression {self.expr!r}')
      return inner
    raise ValueError(f'Unexpected token {value!r} in C expression {self.expr!r}')


def evaluate_c_expr(expr: str, env: dict[str, float] | None = None):
  if env is None:
    env = {}
  return _CExprParser(expr.strip(), _tokenize_c_expr(expr.strip()), env).parse()


def _parse_c_value(text: str):
  value = text.strip()
  if not value:
    raise ValueError('Empty initializer value')
  if value.startswith('{'):
    end = _matching_brace(value, 0)
    if end != len(value) - 1:
      raise ValueError(f'Trailing content after brace initializer: {text!r}')
    return _parse_brace_body(value[1:end])
  return evaluate_c_expr(value)


def _parse_brace_body(body: str):
  entries: list[tuple[str | None, object]] = []
  for raw in _split_top_level(body):
    part = raw.strip()
    if not part:
      continue
    match = re.match(r'^\.\s*([A-Za-z_]\w*)\s*=\s*(.+)$', part, re.S)
    if match:
      entries.append((match.group(1), _parse_c_value(match.group(2))))
    else:
      entries.append((None, _parse_c_value(part)))
  if not entries:
    return {}
  designated = [name for name, _ in entries if name is not None]
  if len(designated) == len(entries):
    result = {}
    for name, value in entries:
      if name in result:
        raise ValueError(f'Duplicate designated field {name!r} in initializer')
      result[name] = value
    return result
  if designated:
    raise ValueError('Mixed designated and positional fields in initializer')
  return [value for _, value in entries]


def _extract_initializer_body(source: str, symbol: str) -> str:
  code = _strip_c_comments(source)
  pattern = re.compile(rf'\b{re.escape(symbol)}\b\s*=\s*\{{')
  matches = list(pattern.finditer(code))
  if not matches:
    raise ValueError(f'Missing initializer for symbol {symbol}')
  if len(matches) > 1:
    raise ValueError(f'Multiple initializers found for symbol {symbol}')
  start = matches[0].end() - 1
  end = _matching_brace(code, start)
  return code[start + 1:end]


def parse_designated_initializer(source: str, symbol: str, required_fields=None) -> dict:
  body = _extract_initializer_body(source, symbol)
  parsed = _parse_brace_body(body)
  if not isinstance(parsed, dict):
    raise ValueError(f'Initializer for {symbol} is not a designated struct initializer')
  if required_fields:
    missing = [field for field in required_fields if field not in parsed]
    if missing:
      raise ValueError(f'Missing field(s) {missing} in initializer {symbol}')
  return parsed


def evaluate_c_const(source: str, name: str, env: dict[str, float] | None = None):
  code = _strip_c_comments(source)
  pattern = re.compile(rf'\b(?:static\s+)?const\s+(?:float|double)\s+{re.escape(name)}\s*=\s*([^;]+);')
  exprs = pattern.findall(code)
  if not exprs:
    raise ValueError(f'Missing static const definition for {name}')
  values = [evaluate_c_expr(expr, env) for expr in exprs]
  first = values[0]
  for value in values[1:]:
    if not math.isclose(float(value), float(first), rel_tol=1e-12, abs_tol=1e-12):
      raise ValueError(f'Conflicting definitions of {name}: {values}')
  return first


@functools.cache
def _read_safety_file(*parts: str) -> str:
  return SAFETY_DIR.joinpath(*parts).read_text(encoding='utf-8')


@functools.cache
def _stripped_safety_file(*parts: str) -> str:
  return _strip_c_comments(_read_safety_file(*parts))


@functools.cache
def _parsed_lateral_limits() -> dict[str, float]:
  code = _stripped_safety_file('lateral.h')
  env: dict[str, float] = {}
  for name in ('ISO_LATERAL_ACCEL', 'EARTH_G', 'AVERAGE_ROAD_ROLL'):
    env[name] = evaluate_c_const(code, name, env)
  result = dict(env)
  for name in ('MAX_LATERAL_ACCEL', 'MAX_LATERAL_JERK'):
    result[name] = evaluate_c_const(code, name, env)
  return result


@functools.cache
def _parsed_safety_structs() -> dict:
  return {
    'byd': {
      'limits': parse_designated_initializer(_read_safety_file('modes', 'byd.h'),
                                             'BYD_STEERING_LIMITS', REQUIRED_LIMIT_FIELDS_BASIC),
      'params': parse_designated_initializer(_read_safety_file('modes', 'byd.h'),
                                             'BYD_STEERING_PARAMS', REQUIRED_PARAM_FIELDS),
    },
    'tesla': {
      'limits': parse_designated_initializer(_read_safety_file('modes', 'tesla.h'),
                                             'TESLA_STEERING_LIMITS', REQUIRED_LIMIT_FIELDS_BASIC),
      'params': parse_designated_initializer(_read_safety_file('modes', 'tesla.h'),
                                             'TESLA_STEERING_PARAMS', REQUIRED_PARAM_FIELDS),
    },
    'tesla_legacy': {
      'limits': parse_designated_initializer(_read_safety_file('modes', 'tesla_legacy.h'),
                                             'TESLA_STEERING_LIMITS', REQUIRED_LIMIT_FIELDS_BASIC),
      'params': parse_designated_initializer(_read_safety_file('modes', 'tesla_legacy.h'),
                                             'TESLA_LEGACY_STEERING_PARAMS', REQUIRED_PARAM_FIELDS),
    },
    'toyota': {
      'limits': parse_designated_initializer(_read_safety_file('modes', 'toyota.h'),
                                             'TOYOTA_ANGLE_STEERING_LIMITS', REQUIRED_LIMIT_FIELDS_LOOKUP),
    },
    'nissan': {
      'limits': parse_designated_initializer(_read_safety_file('modes', 'nissan.h'),
                                             'NISSAN_STEERING_LIMITS', REQUIRED_LIMIT_FIELDS_LOOKUP),
    },
    'psa': {
      'limits': parse_designated_initializer(_read_safety_file('modes', 'psa.h'),
                                             'PSA_STEERING_LIMITS', REQUIRED_LIMIT_FIELDS_LOOKUP),
    },
    'ford': {
      'limits': parse_designated_initializer(_read_safety_file('modes', 'ford.h'),
                                             'FORD_STEERING_LIMITS', REQUIRED_CURVATURE_FIELDS),
    },
  }


def _normalize_lookup(value):
  if isinstance(value, dict):
    if 'x' not in value or 'y' not in value:
      raise ValueError('Designated lookup must contain x and y')
    xs, ys = value['x'], value['y']
  elif isinstance(value, (list, tuple)) and len(value) == 2:
    xs, ys = value
  else:
    raise ValueError(f'Unsupported lookup representation: {value!r}')
  if not isinstance(xs, (list, tuple)) or not isinstance(ys, (list, tuple)):
    raise ValueError(f'Lookup x/y must be arrays: {value!r}')
  xs = [float(x) for x in xs]
  ys = [float(y) for y in ys]
  if not xs or len(xs) != len(ys):
    raise ValueError(f'Lookup x/y length mismatch: {xs!r}, {ys!r}')
  for i in range(1, len(xs)):
    if xs[i] < xs[i - 1]:
      raise ValueError(f'Lookup breakpoints are not monotonic: {xs!r}')
  collapsed_xs = []
  collapsed_ys = []
  for x, y in zip(xs, ys, strict=True):
    if collapsed_xs and x == collapsed_xs[-1]:
      if y != collapsed_ys[-1]:
        raise ValueError(f'Duplicate lookup breakpoint {x!r} has differing y values: {collapsed_ys[-1]!r} vs {y!r}')
    else:
      collapsed_xs.append(x)
      collapsed_ys.append(y)
  return collapsed_xs, collapsed_ys


def _c_safety_interpolate(xs, ys, x):
  ret = ys[-1]
  if x <= xs[0]:
    ret = ys[0]
  else:
    for i in range(len(xs) - 1):
      if x < xs[i + 1]:
        x0 = xs[i]
        y0 = ys[i]
        dx = max(xs[i + 1] - x0, 0.0001)
        dy = ys[i + 1] - y0
        ret = (dy * (x - x0) / dx) + y0
        break
  return ret


def evaluate_lookup_semantics(value, speeds=LOOKUP_TEST_SPEEDS):
  xs, ys = _normalize_lookup(value)
  return np.interp(np.asarray(speeds, dtype=float),
                   np.asarray(xs, dtype=float),
                   np.asarray(ys, dtype=float))


def compare_lookup_tables(safety_lookup, python_lookup, speeds=LOOKUP_TEST_SPEEDS, tol=1e-9) -> list[str]:
  safety_values = evaluate_lookup_semantics(safety_lookup, speeds)
  python_values = evaluate_lookup_semantics(python_lookup, speeds)
  mismatches = []
  for speed, safety_value, python_value in zip(speeds, safety_values, python_values, strict=True):
    if not math.isclose(float(safety_value), float(python_value), rel_tol=tol, abs_tol=tol):
      mismatches.append(f'speed={speed}: safety={float(safety_value)!r} python={float(python_value)!r}')
  return mismatches


def compare_vm_to_safety(vm: VehicleModel, safety_params: dict) -> list[str]:
  checks = (
    ('wheelbase', vm.l, safety_params['wheelbase'], 1e-4),
    ('steer_ratio', vm.sR, safety_params['steer_ratio'], 1e-4),
    ('slip_factor', calc_slip_factor(vm), safety_params['slip_factor'], 1e-8),
  )
  mismatches = []
  for field, vm_value, safety_value, abs_tol in checks:
    if not math.isclose(vm_value, safety_value, rel_tol=1e-5, abs_tol=abs_tol):
      mismatches.append(f'{field}: VM={vm_value!r} safety={safety_value!r}')
  return mismatches


def _dbc_by_name(dbc_map):
  return {str(k): v for k, v in dbc_map.items()}


BYD_DBC_BY_NAME = _dbc_by_name(BYD_DBC)
TESLA_DBC_BY_NAME = _dbc_by_name(TESLA_DBC)
TOYOTA_DBC_BY_NAME = _dbc_by_name(TOYOTA_DBC)
NISSAN_DBC_BY_NAME = _dbc_by_name(NISSAN_DBC)
PSA_DBC_BY_NAME = _dbc_by_name(PSA_DBC)

BYD_VM_PLATFORMS = {str(BYD_CAR.BYD_ATTO_3)}
TESLA_LEGACY_PLATFORMS = {str(c) for c in TESLA_LEGACY_CARS}
TESLA_ALL_PLATFORMS = {str(c) for c in TESLA_CAR}
TESLA_MODERN_PLATFORMS = TESLA_ALL_PLATFORMS - TESLA_LEGACY_PLATFORMS
VM_PLATFORMS = BYD_VM_PLATFORMS | TESLA_MODERN_PLATFORMS | TESLA_LEGACY_PLATFORMS

NISSAN_PLATFORMS = {str(c) for c in NISSAN_CAR}
TOYOTA_LOOKUP_PLATFORMS = {str(TOYOTA_CAR.TOYOTA_RAV4_TSS2_2023)}
PSA_LOOKUP_PLATFORMS = {str(PSA_CAR.PSA_PEUGEOT_208)}
LOOKUP_PLATFORMS = TOYOTA_LOOKUP_PLATFORMS | NISSAN_PLATFORMS | PSA_LOOKUP_PLATFORMS

FORD_PLATFORMS = {str(c) for c in FORD_CAR}
SUBARU_EXEMPT_TORQUE_PLATFORMS = {
  'SUBARU_FORESTER_2022',
  'SUBARU_OUTBACK_2023',
  'SUBARU_ASCENT_2023',
}
NOT_CAR_PLATFORMS = {'COMMA_BODY'}

LOOKUP_PLATFORM_BRAND = {
  **{platform: 'toyota' for platform in TOYOTA_LOOKUP_PLATFORMS},
  **{platform: 'nissan' for platform in NISSAN_PLATFORMS},
  **{platform: 'psa' for platform in PSA_LOOKUP_PLATFORMS},
}

LOOKUP_BRAND_PARAMS = {
  'toyota': ToyotaCarControllerParams,
  'nissan': NissanCarControllerParams,
  'psa': PsaCarControllerParams,
}

LOOKUP_EXPECTED_ANGLE_DEG_TO_CAN = {
  'toyota': 17.452007,
  'nissan': 100.0,
  'psa': 10.0,
}

LOOKUP_EXPECTED_MAX_ANGLE = {
  'toyota': 1657,
  'nissan': 60000,
  'psa': 3900,
}


def _get_params(platform: str):
  CarInterface = interfaces[platform]
  CP = CarInterface.get_non_essential_params(platform)
  CP_SP = CarInterface.get_non_essential_params_sp(CP, platform)
  return CP, CP_SP


def instantiate_controller(platform: str):
  CP, CP_SP = _get_params(platform)
  if platform in BYD_VM_PLATFORMS:
    return BydCarController(BYD_DBC_BY_NAME[platform], CP, CP_SP)
  if platform in TESLA_MODERN_PLATFORMS or platform in TESLA_LEGACY_PLATFORMS:
    old_powertrain = CANBUS.powertrain
    old_autopilot_powertrain = CANBUS.autopilot_powertrain
    try:
      return TeslaCarController(TESLA_DBC_BY_NAME[platform], CP, CP_SP)
    finally:
      CANBUS.powertrain = old_powertrain
      CANBUS.autopilot_powertrain = old_autopilot_powertrain
  if platform in TOYOTA_LOOKUP_PLATFORMS:
    return ToyotaCarController(TOYOTA_DBC_BY_NAME[platform], CP, CP_SP)
  if platform in NISSAN_PLATFORMS:
    return NissanCarController(NISSAN_DBC_BY_NAME[platform], CP, CP_SP)
  if platform in PSA_LOOKUP_PLATFORMS:
    return PsaCarController({Bus.main: PSA_DBC_BY_NAME[platform][Bus.pt]}, CP, CP_SP)
  raise ValueError(f'No controller factory registered for platform {platform}')


class TestCHeaderParserSourceHandling(unittest.TestCase):
  SYNTHETIC_SOURCE = '''
    // header comment containing .max_angle = 999,
    /* block comment containing .frequency = 123U, */
    static const AngleSteeringParams SYNTH_PARAMS = {
      /* .wheelbase = 99., */
      .steer_ratio = 12.0f,  // .steer_ratio = 1.0,
      .slip_factor = -580374383851451e-18,
      .wheelbase = (2.0 + 0.89),
    };

    static const AngleSteeringLimits SYNTH_LIMITS = {
      .frequency = 100U / 2U,
      .angle_rate_down_lookup = {
        {0., 5., 15.},
        {5., 3.5, .4},
      },
      .angle_rate_up_lookup = {
        .x = {0, 5, 15},
        .y = {5, .8, .15},
      },
      .angle_deg_to_can = 10,
      .max_angle = 3900UL,
    };

    static const AngleSteeringLimits SYNTH_INCOMPLETE = {
      .max_angle = 100,
      .angle_deg_to_can = 10,
    };
  '''

  def test_synthetic_reordered_and_commented_initializers_parse(self):
    params = parse_designated_initializer(self.SYNTHETIC_SOURCE, 'SYNTH_PARAMS', REQUIRED_PARAM_FIELDS)
    self.assertEqual(set(params), set(REQUIRED_PARAM_FIELDS))
    self.assertAlmostEqual(params['wheelbase'], 2.89, places=12)
    self.assertAlmostEqual(params['steer_ratio'], 12.0, places=12)
    self.assertAlmostEqual(params['slip_factor'], -0.000580374383851451, places=15)

    limits = parse_designated_initializer(self.SYNTHETIC_SOURCE, 'SYNTH_LIMITS',
                                          ('max_angle', 'angle_deg_to_can', 'frequency',
                                           'angle_rate_up_lookup', 'angle_rate_down_lookup'))
    self.assertEqual(limits['max_angle'], 3900)
    self.assertAlmostEqual(limits['angle_deg_to_can'], 10, places=12)
    self.assertAlmostEqual(limits['frequency'], 50, places=12)
    self.assertEqual(limits['angle_rate_down_lookup'], [[0.0, 5.0, 15.0], [5.0, 3.5, 0.4]])
    self.assertEqual(limits['angle_rate_up_lookup'], {'x': [0, 5, 15], 'y': [5, 0.8, 0.15]})
    speeds = [0.0, 5.0, 10.0, 15.0, 40.0]
    expected = np.interp(speeds, [0.0, 5.0, 15.0], [5.0, 0.8, 0.15])
    np.testing.assert_allclose(evaluate_lookup_semantics(limits['angle_rate_up_lookup'], speeds), expected)

  def test_missing_field_and_missing_symbol_raise(self):
    with self.assertRaises(ValueError):
      parse_designated_initializer(self.SYNTHETIC_SOURCE, 'SYNTH_INCOMPLETE',
                                   ('max_angle', 'angle_deg_to_can', 'frequency'))
    with self.assertRaises(ValueError):
      parse_designated_initializer(self.SYNTHETIC_SOURCE, 'SYNTH_DOES_NOT_EXIST')

  def test_arithmetic_and_suffix_evaluation(self):
    self.assertAlmostEqual(evaluate_c_expr('(2.0 + 0.89) * 1U'), 2.89, places=12)
    self.assertAlmostEqual(evaluate_c_expr('100UL / 2U'), 50, places=12)
    self.assertAlmostEqual(evaluate_c_expr('1.5e-3f'), 0.0015, places=15)
    self.assertAlmostEqual(evaluate_c_expr('3.0 + (9.81 * 0.06)'), 3.5886, places=12)

  def test_hex_literals_and_valid_suffixes(self):
    self.assertEqual(evaluate_c_expr('0x1f'), 31)
    self.assertEqual(evaluate_c_expr('0x1FU'), 31)
    self.assertEqual(evaluate_c_expr('0xFF'), 255)
    self.assertEqual(evaluate_c_expr('0x1f + 0x2 * 3'), 37)
    self.assertEqual(evaluate_c_expr('0xFF - 0x1f'), 224)
    with self.assertRaises(ValueError):
      evaluate_c_expr('1.0U')
    with self.assertRaises(ValueError):
      evaluate_c_expr('123abc')

  def test_c_integer_division_semantics(self):
    self.assertEqual(evaluate_c_expr('5/2'), 2)
    self.assertIsInstance(evaluate_c_expr('5/2'), int)
    self.assertEqual(evaluate_c_expr('-5/2'), -2)
    self.assertEqual(evaluate_c_expr('5/-2'), -2)
    self.assertEqual(evaluate_c_expr('-7/3'), -2)
    self.assertAlmostEqual(evaluate_c_expr('5/2.0'), 2.5, places=12)
    self.assertAlmostEqual(evaluate_c_expr('-5/2.0'), -2.5, places=12)
    self.assertEqual(evaluate_c_expr('(5/2) + (7/3)'), 4)
    self.assertEqual(evaluate_c_expr('(5 + 3) / 2'), 4)
    self.assertEqual(evaluate_c_expr('100UL / 2U'), 50)

  def test_lookup_duplicate_breakpoints(self):
    base = {'x': [0.0, 5.0, 15.0], 'y': [5.0, 0.8, 0.15]}
    duplicate_same = {'x': [0.0, 5.0, 5.0, 15.0], 'y': [5.0, 0.8, 0.8, 0.15]}
    speeds = [0.0, 2.5, 5.0, 10.0, 15.0, 20.0]
    np.testing.assert_allclose(evaluate_lookup_semantics(duplicate_same, speeds),
                               evaluate_lookup_semantics(base, speeds))
    duplicate_diff = {'x': [0.0, 5.0, 5.0, 15.0], 'y': [5.0, 0.8, 0.9, 0.15]}
    with self.assertRaises(ValueError):
      evaluate_lookup_semantics(duplicate_diff, speeds)

  def test_np_interp_matches_c_interpolation_on_sample_grid(self):
    lookups = (
      ([0.0, 5.0, 15.0], [5.0, 0.8, 0.15]),
      ([5.0, 25.0, 40.0], [0.3, 0.15, 0.05]),
    )
    speeds = np.linspace(-5.0, 50.0, 111)
    for xs, ys in lookups:
      np_values = np.interp(speeds, xs, ys)
      c_values = [_c_safety_interpolate(xs, ys, float(speed)) for speed in speeds]
      np.testing.assert_allclose(np_values, c_values, rtol=0, atol=1e-12)
      self.assertAlmostEqual(_c_safety_interpolate(xs, ys, xs[0]), ys[0], places=12)
      self.assertAlmostEqual(_c_safety_interpolate(xs, ys, xs[-1] + 10.0), ys[-1], places=12)

  def test_unsupported_expressions_are_rejected(self):
    with self.assertRaises(ValueError):
      evaluate_c_expr('__import__("os").system("echo bad")')
    with self.assertRaises(ValueError):
      evaluate_c_expr('unknown_identifier + 1')


class TestSafetyHeaderParsing(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.lateral = _parsed_lateral_limits()
    cls.headers = _parsed_safety_structs()

  def _assert_lookup_raw_close(self, actual, expected_x, expected_y):
    if isinstance(actual, dict):
      xs, ys = actual['x'], actual['y']
    else:
      self.assertEqual(len(actual), 2)
      xs, ys = actual
    self.assertEqual(len(xs), len(expected_x))
    self.assertEqual(len(ys), len(expected_y))
    for a, e in zip(xs, expected_x, strict=True):
      self.assertAlmostEqual(float(a), float(e), places=12)
    for a, e in zip(ys, expected_y, strict=True):
      self.assertAlmostEqual(float(a), float(e), places=12)

  def test_lateral_limits_globals_and_derived_values(self):
    self.assertAlmostEqual(self.lateral['ISO_LATERAL_ACCEL'], 3.0, places=12)
    self.assertAlmostEqual(self.lateral['EARTH_G'], 9.81, places=12)
    self.assertAlmostEqual(self.lateral['AVERAGE_ROAD_ROLL'], 0.06, places=12)
    self.assertAlmostEqual(self.lateral['MAX_LATERAL_ACCEL'], 3.5886, places=9)
    self.assertAlmostEqual(self.lateral['MAX_LATERAL_JERK'], 3.5886, places=9)
    self.assertAlmostEqual(self.lateral['MAX_LATERAL_ACCEL'], PY_MAX_LATERAL_ACCEL, places=9)
    self.assertAlmostEqual(self.lateral['MAX_LATERAL_JERK'], PY_MAX_LATERAL_JERK, places=9)

  def test_vm_brand_structs_expected_values(self):
    byd_limits = self.headers['byd']['limits']
    byd_params = self.headers['byd']['params']
    self.assertEqual(byd_limits['max_angle'], 3900)
    self.assertAlmostEqual(byd_limits['angle_deg_to_can'], 10, places=12)
    self.assertEqual(byd_limits['frequency'], 50)
    self.assertAlmostEqual(byd_params['wheelbase'], 2.72, places=12)
    self.assertAlmostEqual(byd_params['steer_ratio'], 14.8, places=12)
    self.assertAlmostEqual(byd_params['slip_factor'], -0.0006166479109059387, places=15)

    tesla_limits = self.headers['tesla']['limits']
    tesla_params = self.headers['tesla']['params']
    self.assertEqual(tesla_limits['max_angle'], 3600)
    self.assertAlmostEqual(tesla_limits['angle_deg_to_can'], 10, places=12)
    self.assertEqual(tesla_limits['frequency'], 50)
    self.assertAlmostEqual(tesla_params['wheelbase'], 2.89, places=12)
    self.assertAlmostEqual(tesla_params['steer_ratio'], 12.0, places=12)
    self.assertAlmostEqual(tesla_params['slip_factor'], -0.000580374383851451, places=15)

    legacy_limits = self.headers['tesla_legacy']['limits']
    legacy_params = self.headers['tesla_legacy']['params']
    self.assertEqual(legacy_limits['max_angle'], 3600)
    self.assertAlmostEqual(legacy_limits['angle_deg_to_can'], 10, places=12)
    self.assertEqual(legacy_limits['frequency'], 50)
    self.assertAlmostEqual(legacy_params['wheelbase'], 2.96, places=12)
    self.assertAlmostEqual(legacy_params['steer_ratio'], 15.0, places=12)
    self.assertAlmostEqual(legacy_params['slip_factor'], -0.0005666493436310427, places=15)

  def test_lookup_brand_structs_expected_values(self):
    toyota = self.headers['toyota']['limits']
    self.assertEqual(toyota['max_angle'], 1657)
    self.assertAlmostEqual(toyota['angle_deg_to_can'], 17.452007, places=12)
    self._assert_lookup_raw_close(toyota['angle_rate_up_lookup'], [5.0, 25.0, 25.0], [0.3, 0.15, 0.15])
    self._assert_lookup_raw_close(toyota['angle_rate_down_lookup'], [5.0, 25.0, 25.0], [0.36, 0.26, 0.26])

    nissan = self.headers['nissan']['limits']
    self.assertEqual(nissan['max_angle'], 60000)
    self.assertAlmostEqual(nissan['angle_deg_to_can'], 100, places=12)
    self._assert_lookup_raw_close(nissan['angle_rate_up_lookup'], [0.0, 5.0, 15.0], [5.0, 0.8, 0.15])
    self._assert_lookup_raw_close(nissan['angle_rate_down_lookup'], [0.0, 5.0, 15.0], [5.0, 3.5, 0.4])

    psa = self.headers['psa']['limits']
    self.assertEqual(psa['max_angle'], 3900)
    self.assertAlmostEqual(psa['angle_deg_to_can'], 10, places=12)
    self._assert_lookup_raw_close(psa['angle_rate_up_lookup'], [0.0, 5.0, 25.0], [2.5, 1.5, 0.2])
    self._assert_lookup_raw_close(psa['angle_rate_down_lookup'], [0.0, 5.0, 25.0], [5.0, 2.0, 0.3])

  def test_ford_structs_expected_values(self):
    ford = self.headers['ford']['limits']
    self.assertEqual(ford['max_curvature'], 1000)
    self.assertAlmostEqual(ford['curvature_to_can'], 50000, places=12)
    self.assertEqual(ford['frequency'], 20)
    self.assertEqual(ford['max_curvature_error'], 100)
    self.assertAlmostEqual(ford['curvature_error_min_speed'], 10.0, places=12)
    self.assertEqual(ford['max_steer_power'], 0)


class TestAnglePlatformRegistry(unittest.TestCase):
  def test_every_angle_platform_is_explicitly_categorized(self):
    angle_platforms = set()
    for platform in sorted(PLATFORMS):
      if platform == 'MOCK':
        continue
      CP = interfaces[platform].get_non_essential_params(platform)
      if CP.steerControlType == structs.CarParams.SteerControlType.angle:
        angle_platforms.add(str(platform))

    categories = {
      'vm': VM_PLATFORMS,
      'lookup': LOOKUP_PLATFORMS,
      'curvature': FORD_PLATFORMS,
      'exempt_torque': SUBARU_EXEMPT_TORQUE_PLATFORMS,
      'exempt_not_car': NOT_CAR_PLATFORMS,
    }
    seen = set()
    for category_name, members in categories.items():
      overlap = seen & members
      self.assertFalse(overlap, f'Platform(s) in multiple categories including {category_name}: {sorted(overlap)}')
      seen |= members

    all_known = set().union(*categories.values())
    unknown = angle_platforms - all_known
    self.assertFalse(unknown, f'New angle-steering platform(s) not covered by explicit registry: {sorted(unknown)}')
    missing = all_known - angle_platforms
    self.assertFalse(missing, f'Registry platform(s) no longer angle-steering: {sorted(missing)}')

  def test_exempt_torque_subaru_platforms_are_dashcam_only_without_angle_safety_structs(self):
    for platform in sorted(SUBARU_EXEMPT_TORQUE_PLATFORMS):
      CP = interfaces[platform].get_non_essential_params(platform)
      self.assertEqual(CP.steerControlType, structs.CarParams.SteerControlType.angle)
      self.assertTrue(CP.dashcamOnly, f'{platform} should be dashcamOnly')
      self.assertTrue(CP.flags & SubaruFlags.LKAS_ANGLE.value, f'{platform} should have LKAS_ANGLE flag')
    code = _stripped_safety_file('modes', 'subaru.h')
    self.assertNotRegex(code, r'\bAngleSteering(?:Limits|Params)\b')
    self.assertNotIn('CurvatureSteeringLimits', code)

  def test_exempt_not_car_body_platform(self):
    CP = interfaces['COMMA_BODY'].get_non_essential_params('COMMA_BODY')
    self.assertTrue(CP.notCar)
    self.assertTrue(NOT_CAR_PLATFORMS == {'COMMA_BODY'})


class TestVMSafetyParity(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.headers = _parsed_safety_structs()
    cls.lateral = _parsed_lateral_limits()

  def _assert_vm_matches(self, vm: VehicleModel, safety_params: dict, context: str):
    mismatches = compare_vm_to_safety(vm, safety_params)
    self.assertFalse(mismatches, f'{context} VM params mismatch: {mismatches}')

  def _assert_vm_controller_limits(self, params_module, safety_limits: dict, expected_max_angle: float):
    limits = params_module.ANGLE_LIMITS
    self.assertEqual(params_module.STEER_STEP, 2)
    self.assertAlmostEqual(safety_limits['angle_deg_to_can'], 10, places=12)
    self.assertEqual(safety_limits['frequency'], 50)
    self.assertEqual(int(round(1 / DT_CTRL)) // params_module.STEER_STEP, safety_limits['frequency'])
    self.assertAlmostEqual(limits.STEER_ANGLE_MAX, expected_max_angle, places=6)
    self.assertAlmostEqual(limits.STEER_ANGLE_MAX,
                           safety_limits['max_angle'] / safety_limits['angle_deg_to_can'], places=6)
    self.assertAlmostEqual(limits.MAX_LATERAL_ACCEL, 3.5886, places=6)
    self.assertAlmostEqual(limits.MAX_LATERAL_JERK, 3.5886, places=6)
    self.assertAlmostEqual(limits.MAX_LATERAL_ACCEL, self.lateral['MAX_LATERAL_ACCEL'], places=9)
    self.assertAlmostEqual(limits.MAX_LATERAL_JERK, self.lateral['MAX_LATERAL_JERK'], places=9)

  def test_byd_vm_matches_safety_params(self):
    safety = self.headers['byd']
    safety_cp = byd_get_safety_CP()
    self.assertEqual(safety_cp.carFingerprint, 'BYD_ATTO_3')
    self.assertTrue(safety_cp.safetyConfigs)
    for cfg in safety_cp.safetyConfigs:
      self.assertEqual(cfg.safetyModel, structs.CarParams.SafetyModel.byd)
    self._assert_vm_matches(VehicleModel(safety_cp), safety['params'], 'BYD safety CP')
    self._assert_vm_controller_limits(BydCarControllerParams, safety['limits'], 390)
    controller = instantiate_controller('BYD_ATTO_3')
    self._assert_vm_matches(controller.VM, safety['params'], 'BYD controller')

  def test_tesla_modern_vm_matches_safety_params(self):
    safety = self.headers['tesla']
    safety_cp = tesla_get_safety_CP()
    self.assertEqual(safety_cp.carFingerprint, 'TESLA_MODEL_Y')
    self._assert_vm_matches(VehicleModel(safety_cp), safety['params'], 'Tesla safety CP')
    self._assert_vm_controller_limits(TeslaCarControllerParams, safety['limits'], 360)
    for platform in sorted(TESLA_MODERN_PLATFORMS):
      CP = interfaces[platform].get_non_essential_params(platform)
      self.assertEqual(CP.carFingerprint, platform)
      self.assertTrue(CP.safetyConfigs, f'{platform} has no safety configs')
      for cfg in CP.safetyConfigs:
        self.assertEqual(cfg.safetyModel, structs.CarParams.SafetyModel.tesla)
      controller = instantiate_controller(platform)
      self._assert_vm_matches(controller.VM, safety['params'], f'{platform} controller')

  def test_tesla_legacy_vm_matches_safety_params(self):
    safety = self.headers['tesla_legacy']
    expected_cp = TeslaInterface.get_non_essential_params('TESLA_MODEL_S_HW3')
    self._assert_vm_matches(VehicleModel(expected_cp), safety['params'], 'TESLA_MODEL_S_HW3 VM')
    self._assert_vm_controller_limits(TeslaCarControllerParams, safety['limits'], 360)
    for platform in sorted(TESLA_LEGACY_PLATFORMS):
      CP = interfaces[platform].get_non_essential_params(platform)
      self.assertIn(CP.carFingerprint, TESLA_LEGACY_CARS)
      self.assertTrue(CP.safetyConfigs, f'{platform} has no safety configs')
      for cfg in CP.safetyConfigs:
        self.assertEqual(cfg.safetyModel, structs.CarParams.SafetyModel.teslaLegacy)
      controller = instantiate_controller(platform)
      self._assert_vm_matches(controller.VM, safety['params'], f'{platform} controller')


class TestLookupSafetyParity(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.headers = _parsed_safety_structs()

  def _assert_lookup_platform(self, platform: str):
    brand = LOOKUP_PLATFORM_BRAND[platform]
    safety_limits = self.headers[brand]['limits']
    params_module = LOOKUP_BRAND_PARAMS[brand]
    limits = params_module.ANGLE_LIMITS

    self.assertEqual(safety_limits['max_angle'], LOOKUP_EXPECTED_MAX_ANGLE[brand])
    self.assertAlmostEqual(safety_limits['angle_deg_to_can'],
                           LOOKUP_EXPECTED_ANGLE_DEG_TO_CAN[brand], places=12)
    expected_max_angle = safety_limits['max_angle'] / safety_limits['angle_deg_to_can']
    self.assertTrue(
      math.isclose(limits.STEER_ANGLE_MAX, expected_max_angle, rel_tol=1e-5, abs_tol=1e-4),
      f'{platform}: STEER_ANGLE_MAX={limits.STEER_ANGLE_MAX!r} expected={expected_max_angle!r}')
    for attr, lookup_key in (
      ('ANGLE_RATE_LIMIT_UP', 'angle_rate_up_lookup'),
      ('ANGLE_RATE_LIMIT_DOWN', 'angle_rate_down_lookup'),
    ):
      mismatches = compare_lookup_tables(safety_limits[lookup_key], getattr(limits, attr))
      self.assertFalse(mismatches, f'{platform} {lookup_key} mismatch: {mismatches}')
    controller = instantiate_controller(platform)
    self.assertFalse(hasattr(controller, 'VM'), f'{platform} controller unexpectedly exposes VM')

  def test_lookup_platform_limits_and_rates_match_safety(self):
    for platform in sorted(LOOKUP_PLATFORMS):
      with self.subTest(platform=platform):
        self._assert_lookup_platform(platform)

  def test_lookup_safety_modes_call_non_vm_angle_checks(self):
    for brand in ('toyota', 'nissan', 'psa'):
      code = _stripped_safety_file('modes', f'{brand}.h')
      self.assertRegex(code, r'\bsteer_angle_cmd_checks\s*\(')
      self.assertNotRegex(code, r'\bsteer_angle_cmd_checks_vm\b')


class TestFordCurvatureParity(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.headers = _parsed_safety_structs()
    cls.lateral = _parsed_lateral_limits()

  def test_ford_curvature_limits_match_safety(self):
    safety = self.headers['ford']['limits']
    limits = FordCarControllerParams.CURVATURE_LIMITS
    self.assertEqual(safety['max_curvature'], 1000)
    self.assertAlmostEqual(safety['curvature_to_can'], 50000, places=12)
    self.assertEqual(safety['max_curvature_error'], 100)
    self.assertEqual(safety['frequency'], 20)
    self.assertEqual(FordCarControllerParams.STEER_STEP, 5)
    self.assertEqual(int(round(1 / DT_CTRL)) // FordCarControllerParams.STEER_STEP, safety['frequency'])
    self.assertAlmostEqual(limits.CURVATURE_MAX,
                           safety['max_curvature'] / safety['curvature_to_can'], places=9)
    self.assertAlmostEqual(limits.CURVATURE_MAX, 1000 / 50000, places=9)
    self.assertAlmostEqual(FordCarControllerParams.CURVATURE_ERROR,
                           safety['max_curvature_error'] / safety['curvature_to_can'], places=9)
    self.assertAlmostEqual(FordCarControllerParams.CURVATURE_ERROR, 100 / 50000, places=9)
    self.assertAlmostEqual(limits.MAX_LATERAL_ACCEL, 3.5886, places=6)
    self.assertAlmostEqual(limits.MAX_LATERAL_JERK, 3.5886, places=6)
    self.assertAlmostEqual(limits.MAX_LATERAL_ACCEL, self.lateral['MAX_LATERAL_ACCEL'], places=9)
    self.assertAlmostEqual(limits.MAX_LATERAL_JERK, self.lateral['MAX_LATERAL_JERK'], places=9)

  def test_ford_safety_header_uses_curvature_check_and_no_angle_structs(self):
    code = _stripped_safety_file('modes', 'ford.h')
    self.assertRegex(code, r'\bsteer_curvature_cmd_checks\s*\(')
    self.assertNotIn('AngleSteeringParams', code)
    self.assertNotIn('AngleSteeringLimits', code)
    self.assertNotRegex(code, r'\bsteer_angle_cmd_checks(?:_vm)?\s*\(')


class TestNegativeAndSelfTests(unittest.TestCase):
  def test_model3_vm_mismatch_and_model_y_matches_tesla_safety(self):
    safety_params = _parsed_safety_structs()['tesla']['params']
    model3_vm = VehicleModel(TeslaInterface.get_non_essential_params('TESLA_MODEL_3'))
    self.assertAlmostEqual(model3_vm.l, 2.875, places=6)
    self.assertAlmostEqual(calc_slip_factor(model3_vm), -0.0005834025, places=8)
    mismatches = compare_vm_to_safety(model3_vm, safety_params)
    self.assertTrue(mismatches, 'Model 3 VM should not match Model Y safety params')
    self.assertTrue(any('wheelbase' in mismatch for mismatch in mismatches), mismatches)
    self.assertTrue(any('slip_factor' in mismatch for mismatch in mismatches), mismatches)

    model_y_vm = VehicleModel(TeslaInterface.get_non_essential_params('TESLA_MODEL_Y'))
    self.assertFalse(compare_vm_to_safety(model_y_vm, safety_params))

  def test_perturbed_safety_params_trigger_mismatch(self):
    safety_params = _parsed_safety_structs()['tesla']['params']
    model_y_vm = VehicleModel(TeslaInterface.get_non_essential_params('TESLA_MODEL_Y'))
    bad_wheelbase = dict(safety_params)
    bad_wheelbase['wheelbase'] += 0.01
    mismatches = compare_vm_to_safety(model_y_vm, bad_wheelbase)
    self.assertTrue(mismatches, 'Perturbed wheelbase should trigger mismatch')
    self.assertTrue(any('wheelbase' in mismatch for mismatch in mismatches), mismatches)

    bad_slip = copy.deepcopy(safety_params)
    bad_slip['slip_factor'] += 1e-6
    mismatches = compare_vm_to_safety(model_y_vm, bad_slip)
    self.assertTrue(mismatches, 'Perturbed slip factor should trigger mismatch')
    self.assertTrue(any('slip_factor' in mismatch for mismatch in mismatches), mismatches)

  def test_perturbed_lookup_table_triggers_mismatch(self):
    safety_limits = _parsed_safety_structs()['nissan']['limits']
    python_up = NissanCarControllerParams.ANGLE_LIMITS.ANGLE_RATE_LIMIT_UP
    self.assertFalse(compare_lookup_tables(safety_limits['angle_rate_up_lookup'], python_up))
    bad_lookup = copy.deepcopy(safety_limits['angle_rate_up_lookup'])
    bad_lookup[1][1] += 0.05
    mismatches = compare_lookup_tables(bad_lookup, python_up)
    self.assertTrue(mismatches, 'Perturbed lookup table should trigger mismatch')


def _can_build_libsafety() -> bool:
  if os.name == 'nt':
    return False
  try:
    cffi_spec = importlib.util.find_spec('cffi')
  except Exception:
    cffi_spec = None
  if cffi_spec is None:
    return False
  return shutil.which('cc') is not None


class TestLibsafetyBuildAndSafetyModeSmoke(unittest.TestCase):
  """Builds libsafety via cc (through libsafety_py) and smoke-tests safety-mode selection."""

  @unittest.skipUnless(_can_build_libsafety(), 'requires cffi and cc (libsafety_py invokes cc)')
  def test_libsafety_builds_and_sets_safety_modes(self):
    from opendbc.safety.tests.libsafety import libsafety_py
    safety = libsafety_py.libsafety
    for model in (
      structs.CarParams.SafetyModel.byd,
      structs.CarParams.SafetyModel.tesla,
      structs.CarParams.SafetyModel.teslaLegacy,
    ):
      safety.set_safety_hooks(int(model), 0)
      self.assertEqual(safety.get_current_safety_mode(), int(model),
                       f'libsafety failed to select safety mode {model!r}')


if __name__ == '__main__':
  unittest.main()
