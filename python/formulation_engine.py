#!/usr/bin/env python3
"""
FormulationBench Zero-Dependency Python 3 Parity Engine.

Mirrors all 5 TypeScript modules bit-for-bit:
  1. Safe recursive-descent formula engine + cycle detection
  2. Two-Phase Simplex LP solver + 6 Uncountable KB diagnostics + IIS + verified relaxations
  3. ANYinstrument deterministic delimiter/unit/censor/curve parser
  4. RBF Gaussian Process regressor (Cholesky + exact LOO CV) + Halton simplex Bayesian optimizer
  5. UncountablePythonSDK v0.0.217 QueryBuilder budget validator, NL parser, SQL compiler & Objective Search

Run `--eval` to execute all 56 shared eval cases and print the bit-exact PARITY_SHA256 digest.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
SHARED_DIR = ROOT_DIR / "shared"


def js_round_int(x: float) -> int:
    return math.floor(x + 0.5)


def round_n(x: float, digits: int) -> float:
    factor = 10.0 ** digits
    r = math.floor(x * factor + 0.5) / factor
    return 0.0 if abs(r) < 1e-12 else r


def round6(x: float) -> float:
    return round_n(x, 6)


def canonical_json(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        r = round6(float(value))
        if abs(r - round(r)) < 1e-9 and abs(r) < 1e15:
            return str(int(round(r)))
        return f"{r:.6f}".rstrip("0").rstrip(".")
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonical_json(v) for v in value) + "]"
    if isinstance(value, dict):
        parts = []
        for k in sorted(value.keys()):
            parts.append(f"{json.dumps(str(k), ensure_ascii=False)}:{canonical_json(value[k])}")
        return "{" + ",".join(parts) + "}"
    return json.dumps(str(value), ensure_ascii=False)


# =============================================================================
# 0. Shared Datasets & Spec Helpers
# =============================================================================


def _load_projects_bundle() -> Dict[str, Any]:
    with (SHARED_DIR / "projects.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def get_initial_projects() -> List[Dict[str, Any]]:
    return copy.deepcopy(_load_projects_bundle()["projects"])


def get_solver_failure_presets() -> List[Dict[str, Any]]:
    return copy.deepcopy(_load_projects_bundle()["solverFailurePresets"])


def get_instrument_samples() -> List[Dict[str, Any]]:
    with (SHARED_DIR / "instrument_samples.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_spec_status(spec: Dict[str, Any], value: Optional[float]) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "untested"
    eps = 1e-9
    op = spec["operator"]
    if op == ">=":
        min_val = spec.get("min", -math.inf)
        return "pass" if value >= min_val - eps else "miss"
    if op == "<=":
        max_val = spec.get("max", math.inf)
        return "pass" if value <= max_val + eps else "miss"
    min_val = spec.get("min", -math.inf)
    max_val = spec.get("max", math.inf)
    return "pass" if (value >= min_val - eps and value <= max_val + eps) else "miss"


def format_spec_target(spec: Dict[str, Any]) -> str:
    unit = spec.get("unit", "")
    suffix = f" {unit}" if unit else ""
    op = spec["operator"]
    if op == ">=":
        return f">= {spec.get('min', 0)}{suffix}"
    if op == "<=":
        return f"<= {spec.get('max', 0)}{suffix}"
    return f"{spec.get('min', 0)}-{spec.get('max', 0)}{suffix}"


# =============================================================================
# 1. Safe Recursive-Descent Formula Engine
# =============================================================================


class FormulaError(Exception):
    pass


def _tokenize_formula(text: str) -> List[Tuple[str, str, int]]:
    tokens: List[Tuple[str, str, int]] = []
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            tokens.append(("LPAREN", "(", i))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ")", i))
            i += 1
            continue
        if ch == ",":
            tokens.append(("COMMA", ",", i))
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            start = i
            i += 1
            chars: List[str] = []
            while i < n and text[i] != quote:
                if text[i] == "\\" and i + 1 < n:
                    i += 1
                    chars.append(text[i])
                else:
                    chars.append(text[i])
                i += 1
            if i >= n:
                raise FormulaError(f"Unterminated string literal at position {start}")
            i += 1
            tokens.append(("STRING", "".join(chars), start))
            continue

        two = text[i : i + 2]
        if two in (">=", "<=", "==", "!=", "<>"):
            tokens.append(("OP", two, i))
            i += 2
            continue
        if ch in "+-*/><=!":
            tokens.append(("OP", ch, i))
            i += 1
            continue

        if ch.isdigit() or (ch == "." and i + 1 < n and text[i + 1].isdigit()):
            start = i
            while i < n and (text[i].isdigit() or text[i] == "."):
                i += 1
            if i < n and text[i] in ("e", "E"):
                i += 1
                if i < n and text[i] in ("+", "-"):
                    i += 1
                while i < n and text[i].isdigit():
                    i += 1
            tokens.append(("NUMBER", text[start:i], start))
            continue

        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (text[i].isalnum() or text[i] == "_"):
                i += 1
            word = text[start:i]
            upper = word.upper()
            if upper in ("AND", "OR"):
                tokens.append(("OP", upper, start))
            else:
                tokens.append(("IDENT", word, start))
            continue

        raise FormulaError(f"Unexpected character '{ch}' at position {i}")

    tokens.append(("EOF", "", n))
    return tokens


class _FormulaParser:
    def __init__(self, tokens: List[Tuple[str, str, int]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> Tuple[str, str, int]:
        return self.tokens[self.pos]

    def consume(self) -> Tuple[str, str, int]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> Dict[str, Any]:
        node = self.parse_or()
        if self.peek()[0] != "EOF":
            raise FormulaError(f"Unexpected token '{self.peek()[1]}' at position {self.peek()[2]}")
        return node

    def parse_or(self) -> Dict[str, Any]:
        left = self.parse_and()
        while self.peek()[0] == "OP" and self.peek()[1] == "OR":
            op = self.consume()[1]
            right = self.parse_and()
            left = {"kind": "binary", "op": op, "left": left, "right": right}
        return left

    def parse_and(self) -> Dict[str, Any]:
        left = self.parse_comparison()
        while self.peek()[0] == "OP" and self.peek()[1] == "AND":
            op = self.consume()[1]
            right = self.parse_comparison()
            left = {"kind": "binary", "op": op, "left": left, "right": right}
        return left

    def parse_comparison(self) -> Dict[str, Any]:
        left = self.parse_add()
        cmp_ops = {">=", "<=", ">", "<", "==", "=", "!=", "<>"}
        while self.peek()[0] == "OP" and self.peek()[1] in cmp_ops:
            op = self.consume()[1]
            right = self.parse_add()
            left = {"kind": "binary", "op": op, "left": left, "right": right}
        return left

    def parse_add(self) -> Dict[str, Any]:
        left = self.parse_mul()
        while self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
            op = self.consume()[1]
            right = self.parse_mul()
            left = {"kind": "binary", "op": op, "left": left, "right": right}
        return left

    def parse_mul(self) -> Dict[str, Any]:
        left = self.parse_unary()
        while self.peek()[0] == "OP" and self.peek()[1] in ("*", "/"):
            op = self.consume()[1]
            right = self.parse_unary()
            left = {"kind": "binary", "op": op, "left": left, "right": right}
        return left

    def parse_unary(self) -> Dict[str, Any]:
        if self.peek()[0] == "OP" and self.peek()[1] in ("+", "-", "!"):
            op = self.consume()[1]
            return {"kind": "unary", "op": op, "arg": self.parse_unary()}
        return self.parse_primary()

    def parse_primary(self) -> Dict[str, Any]:
        tok_type, tok_val, tok_pos = self.peek()
        if tok_type == "NUMBER":
            self.consume()
            try:
                val = float(tok_val)
            except ValueError as exc:
                raise FormulaError(f"Invalid numeric literal '{tok_val}'") from exc
            return {"kind": "number", "value": val}
        if tok_type == "STRING":
            self.consume()
            return {"kind": "string", "value": tok_val}
        if tok_type == "IDENT":
            self.consume()
            if self.peek()[0] == "LPAREN":
                self.consume()
                args: List[Dict[str, Any]] = []
                if self.peek()[0] != "RPAREN":
                    args.append(self.parse_or())
                    while self.peek()[0] == "COMMA":
                        self.consume()
                        args.append(self.parse_or())
                if self.peek()[0] != "RPAREN":
                    raise FormulaError(f"Expected ')' after arguments to {tok_val}")
                self.consume()
                return {"kind": "call", "name": tok_val.upper(), "args": args}
            return {"kind": "ident", "name": tok_val}
        if tok_type == "LPAREN":
            self.consume()
            expr = self.parse_or()
            if self.peek()[0] != "RPAREN":
                raise FormulaError(f"Expected ')' at position {self.peek()[2]}")
            self.consume()
            return expr
        raise FormulaError(f"Unexpected token '{tok_val or 'EOF'}' at position {tok_pos}")


def parse_formula_ast(formula: str) -> Dict[str, Any]:
    trimmed = formula.strip()
    if not trimmed:
        raise FormulaError("Empty formula")
    return _FormulaParser(_tokenize_formula(trimmed)).parse()


def _collect_deps(node: Dict[str, Any], deps: Set[str], known_calc_ids: Optional[Set[str]]) -> None:
    kind = node["kind"]
    if kind in ("number", "string"):
        return
    if kind == "ident":
        name = node["name"]
        if name != "wt":
            if known_calc_ids is None or name in known_calc_ids:
                deps.add(name)
        return
    if kind == "unary":
        _collect_deps(node["arg"], deps, known_calc_ids)
        return
    if kind == "binary":
        _collect_deps(node["left"], deps, known_calc_ids)
        _collect_deps(node["right"], deps, known_calc_ids)
        return
    if kind == "call":
        name = node["name"]
        if name in ("WEIGHTED_SUM", "WEIGHTED_AVG", "SUMIFS"):
            return
        if name == "SUM" and len(node["args"]) == 1 and node["args"][0]["kind"] == "ident" and node["args"][0]["name"] == "wt":
            return
        for arg in node["args"]:
            _collect_deps(arg, deps, known_calc_ids)


def _analyze_linearity(
    node: Dict[str, Any], calc_solver_compat: Optional[Dict[str, bool]]
) -> Tuple[bool, bool, Optional[str]]:
    # returns (is_constant, is_linear, reason)
    kind = node["kind"]
    if kind in ("number", "string"):
        return True, True, None
    if kind == "ident":
        name = node["name"]
        if calc_solver_compat is not None and name in calc_solver_compat:
            if not calc_solver_compat[name]:
                return False, False, f"References non-solver-compatible calculation '{name}'."
        return False, True, None
    if kind == "unary":
        if node["op"] == "!":
            return False, False, "Logical negation '!' is non-linear and incompatible with the LP solver."
        return _analyze_linearity(node["arg"], calc_solver_compat)
    if kind == "binary":
        lc, ll, lr = _analyze_linearity(node["left"], calc_solver_compat)
        rc, rl, rr = _analyze_linearity(node["right"], calc_solver_compat)
        if not ll:
            return lc, ll, lr
        if not rl:
            return rc, rl, rr
        op = node["op"]
        if op in ("+", "-"):
            return (lc and rc), True, None
        if op == "*":
            if lc or rc:
                return (lc and rc), True, None
            return False, False, "Product of two variable expressions is quadratic/non-linear."
        if op == "/":
            if rc:
                return lc, True, None
            return False, False, "Division by a variable or calculation is non-linear and incompatible with the LP solver."
        return False, False, f"Comparison/logical operator '{op}' is non-linear and incompatible with the LP solver."
    if kind == "call":
        name = node["name"]
        if name in ("SUM", "SUMIFS", "WEIGHTED_SUM"):
            if name == "SUM":
                for arg in node["args"]:
                    if not (arg["kind"] == "ident" and arg["name"] == "wt"):
                        ac, al, ar = _analyze_linearity(arg, calc_solver_compat)
                        if not al:
                            return ac, al, ar
            return False, True, None
        if name == "WEIGHTED_AVG":
            return (
                False,
                False,
                "WEIGHTED_AVG divides by total weight (ratio expression); use WEIGHTED_SUM / 100 with Total = 100 for linear solver compatibility.",
            )
        return False, False, f"Function '{name}' is non-linear/conditional and incompatible with the linear constraint solver."
    return False, False, "Unsupported AST node"


def _get_ingredient_field(ing: Dict[str, Any], field: str) -> Any:
    if field in ("role", "step", "supplier", "id", "name", "lotNumber"):
        return ing.get(field)
    attrs = ing.get("attributes", {})
    return attrs.get(field)


def _matches_criterion(field_val: Any, criterion: Any) -> bool:
    if field_val is None:
        return False
    if isinstance(criterion, (int, float)) and not isinstance(criterion, bool):
        try:
            num_val = float(field_val)
        except (TypeError, ValueError):
            return False
        return abs(num_val - float(criterion)) < 1e-9
    trimmed = str(criterion).strip()
    m = re.match(r"^(>=|<=|!=|<>|==|=|>|<)\s*(-?\d+(?:\.\d+)?)$", trimmed)
    if m:
        op, target_s = m.group(1), m.group(2)
        target = float(target_s)
        try:
            num_val = float(field_val)
        except (TypeError, ValueError):
            return False
        if op == ">=":
            return num_val >= target - 1e-9
        if op == "<=":
            return num_val <= target + 1e-9
        if op == ">":
            return num_val > target + 1e-9
        if op == "<":
            return num_val < target - 1e-9
        if op in ("==", "="):
            return abs(num_val - target) < 1e-9
        if op in ("!=", "<>"):
            return abs(num_val - target) >= 1e-9
        return False
    return str(field_val).strip().lower() == trimmed.lower()


def _eval_node(node: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
    kind = node["kind"]
    if kind == "number":
        return float(node["value"])
    if kind == "string":
        return str(node["value"])
    if kind == "ident":
        name = node["name"]
        calc_vals = ctx.get("calcValues") or {}
        if name in calc_vals:
            v = calc_vals[name]
            if v is None:
                raise FormulaError(f"Referenced calculation '{name}' has no valid value")
            return float(v)
        amounts = ctx.get("amounts") or {}
        if name in amounts:
            return float(amounts[name] or 0.0)
        proc = ctx.get("processParams") or {}
        if name in proc:
            return float(proc[name])
        outputs = ctx.get("outputs") or {}
        if name in outputs:
            v = outputs[name]
            if v is None:
                raise FormulaError(f"Output '{name}' is untested")
            return float(v)
        variables = ctx.get("variables") or {}
        if name in variables:
            v = variables[name]
            if v is None:
                raise FormulaError(f"Variable '{name}' is null")
            return float(v)
        raise FormulaError(f"Unknown identifier '{name}'")
    if kind == "unary":
        v = float(_eval_node(node["arg"], ctx))
        op = node["op"]
        if op == "+":
            return +v
        if op == "-":
            return -v
        if op == "!":
            return 1.0 if v == 0.0 else 0.0
        raise FormulaError(f"Unsupported unary operator '{op}'")
    if kind == "binary":
        op = node["op"]
        if op == "AND":
            if float(_eval_node(node["left"], ctx)) == 0.0:
                return 0.0
            return 1.0 if float(_eval_node(node["right"], ctx)) != 0.0 else 0.0
        if op == "OR":
            if float(_eval_node(node["left"], ctx)) != 0.0:
                return 1.0
            return 1.0 if float(_eval_node(node["right"], ctx)) != 0.0 else 0.0
        left = _eval_node(node["left"], ctx)
        right = _eval_node(node["right"], ctx)
        if op in ("==", "=") and isinstance(left, str) and isinstance(right, str):
            return 1.0 if left.lower() == right.lower() else 0.0
        if op in ("!=", "<>") and isinstance(left, str) and isinstance(right, str):
            return 1.0 if left.lower() != right.lower() else 0.0
        ln = float(left)
        rn = float(right)
        if op == "+":
            return ln + rn
        if op == "-":
            return ln - rn
        if op == "*":
            return ln * rn
        if op == "/":
            if abs(rn) < 1e-12:
                raise FormulaError("Division by zero")
            return ln / rn
        if op == ">=":
            return 1.0 if ln >= rn - 1e-12 else 0.0
        if op == "<=":
            return 1.0 if ln <= rn + 1e-12 else 0.0
        if op == ">":
            return 1.0 if ln > rn + 1e-12 else 0.0
        if op == "<":
            return 1.0 if ln < rn - 1e-12 else 0.0
        if op in ("==", "="):
            return 1.0 if abs(ln - rn) < 1e-12 else 0.0
        if op in ("!=", "<>"):
            return 1.0 if abs(ln - rn) >= 1e-12 else 0.0
        raise FormulaError(f"Unsupported binary operator '{op}'")
    if kind == "call":
        return _eval_call(node["name"], node["args"], ctx)
    raise FormulaError(f"Unknown AST node kind '{kind}'")


def _eval_call(name: str, args: List[Dict[str, Any]], ctx: Dict[str, Any]) -> float:
    ingredients = ctx.get("ingredients") or []
    amounts = ctx.get("amounts") or {}

    if name == "SUM":
        if len(args) == 1 and args[0]["kind"] == "ident" and args[0]["name"] == "wt":
            total = 0.0
            if ingredients:
                for ing in ingredients:
                    amt = amounts.get(ing["id"])
                    if amt is not None:
                        total += float(amt)
            else:
                for val in amounts.values():
                    if val is not None:
                        total += float(val)
            return total
        return sum(float(_eval_node(a, ctx)) for a in args)

    if name == "SUMIFS":
        if len(args) < 3 or (len(args) - 1) % 2 != 0:
            raise FormulaError("SUMIFS requires (sum_range, range1, criteria1, ...)")
        sum_target = args[0]["name"] if args[0]["kind"] == "ident" else str(_eval_node(args[0], ctx))
        pairs: List[Tuple[str, Any]] = []
        for i in range(1, len(args), 2):
            field = args[i]["name"] if args[i]["kind"] == "ident" else str(_eval_node(args[i], ctx))
            crit = _eval_node(args[i + 1], ctx)
            pairs.append((field, crit))
        total = 0.0
        for ing in ingredients:
            amt = amounts.get(ing["id"])
            if amt is None:
                continue
            if all(_matches_criterion(_get_ingredient_field(ing, f), c) for f, c in pairs):
                if sum_target == "wt":
                    total += float(amt)
                else:
                    attr_val = ing.get("attributes", {}).get(sum_target)
                    if attr_val is not None:
                        total += float(amt) * float(attr_val)
        return total

    if name == "WEIGHTED_SUM":
        if len(args) != 2:
            raise FormulaError("WEIGHTED_SUM requires (wt, attribute_key)")
        attr_key = args[1]["name"] if args[1]["kind"] == "ident" else str(_eval_node(args[1], ctx))
        total = 0.0
        for ing in ingredients:
            amt = amounts.get(ing["id"])
            if amt is None or float(amt) == 0.0:
                continue
            attr_val = ing.get("attributes", {}).get(attr_key)
            if attr_val is None:
                raise FormulaError(f"Missing attribute '{attr_key}' for ingredient '{ing['name']}'")
            total += float(amt) * float(attr_val)
        return total

    if name == "WEIGHTED_AVG":
        if len(args) != 2:
            raise FormulaError("WEIGHTED_AVG requires (wt, attribute_key)")
        attr_key = args[1]["name"] if args[1]["kind"] == "ident" else str(_eval_node(args[1], ctx))
        weighted_sum = 0.0
        total_wt = 0.0
        for ing in ingredients:
            amt = amounts.get(ing["id"])
            if amt is None or float(amt) == 0.0:
                continue
            attr_val = ing.get("attributes", {}).get(attr_key)
            if attr_val is None:
                raise FormulaError(f"Missing attribute '{attr_key}' for ingredient '{ing['name']}'")
            weighted_sum += float(amt) * float(attr_val)
            total_wt += float(amt)
        if abs(total_wt) < 1e-12:
            return 0.0
        return weighted_sum / total_wt

    if name == "IF":
        if len(args) != 3:
            raise FormulaError("IF requires (condition, value_if_true, value_if_false)")
        cond = float(_eval_node(args[0], ctx))
        return float(_eval_node(args[1] if cond != 0.0 else args[2], ctx))

    if name == "MIN":
        if not args:
            raise FormulaError("MIN requires at least 1 argument")
        return min(float(_eval_node(a, ctx)) for a in args)

    if name == "MAX":
        if not args:
            raise FormulaError("MAX requires at least 1 argument")
        return max(float(_eval_node(a, ctx)) for a in args)

    if name == "AVG":
        if not args:
            raise FormulaError("AVG requires at least 1 argument")
        vals = [float(_eval_node(a, ctx)) for a in args]
        return sum(vals) / len(vals)

    if name == "ABS":
        if len(args) != 1:
            raise FormulaError("ABS requires 1 argument")
        return abs(float(_eval_node(args[0], ctx)))

    if name == "ROUND":
        if len(args) < 1 or len(args) > 2:
            raise FormulaError("ROUND requires (value, [digits])")
        val = float(_eval_node(args[0], ctx))
        digits = int(float(_eval_node(args[1], ctx))) if len(args) == 2 else 0
        factor = 10.0 ** digits
        return math.floor((val + 2.220446049250313e-16) * factor + 0.5) / factor

    if name == "SQRT":
        if len(args) != 1:
            raise FormulaError("SQRT requires 1 argument")
        val = float(_eval_node(args[0], ctx))
        if val < 0:
            raise FormulaError("SQRT of negative number")
        return math.sqrt(val)

    if name == "POW":
        if len(args) != 2:
            raise FormulaError("POW requires (base, exponent)")
        return math.pow(float(_eval_node(args[0], ctx)), float(_eval_node(args[1], ctx)))

    raise FormulaError(f"Unknown function '{name}'")


def evaluate_formula_expression(formula: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    ctx = context or {}
    known_calc_ids = ctx.get("knownCalcIds")
    calc_compat = ctx.get("calcSolverCompat")
    try:
        ast = parse_formula_ast(formula)
        deps: Set[str] = set()
        _collect_deps(ast, deps, known_calc_ids)
        _, is_linear, reason = _analyze_linearity(ast, calc_compat)
        raw = _eval_node(ast, ctx)
        val = float(raw)
        if math.isnan(val) or not math.isfinite(val):
            return {
                "value": None,
                "error": "Formula evaluated to non-finite value",
                "dependencies": sorted(deps),
                "solverCompatible": is_linear,
                "incompatibilityReason": reason,
            }
        return {
            "value": val,
            "error": None,
            "dependencies": sorted(deps),
            "solverCompatible": is_linear,
            "incompatibilityReason": reason,
        }
    except Exception as exc:
        msg = str(exc)
        deps_list: List[str] = []
        is_linear = False
        reason: Optional[str] = msg
        try:
            ast = parse_formula_ast(formula)
            deps_set: Set[str] = set()
            _collect_deps(ast, deps_set, known_calc_ids)
            deps_list = sorted(deps_set)
            _, is_linear, reason = _analyze_linearity(ast, calc_compat)
        except Exception:
            pass
        return {
            "value": None,
            "error": msg,
            "dependencies": deps_list,
            "solverCompatible": is_linear,
            "incompatibilityReason": reason,
        }


def _format_calc_display(value: Optional[float], unit: str) -> str:
    if value is None or math.isnan(value):
        return "—"
    rounded = 0.0 if abs(value) < 1e-12 else value
    if unit in ("g/cm³", "g/cm3"):
        formatted = f"{rounded:.4f}"
    elif unit in ("$/kg", "$/kg-PCR"):
        formatted = f"{rounded:.3f}"
    else:
        formatted = f"{rounded:.2f}"
    return f"{formatted} {unit}" if unit else formatted


def evaluate_project_calculations(
    project: Dict[str, Any],
    source: Dict[str, Any],
    process_params: Optional[Dict[str, float]] = None,
) -> Dict[str, Dict[str, Any]]:
    if "ingredients" in source and isinstance(source["ingredients"], dict):
        amounts = source["ingredients"]
        proc = source.get("processParams") or {}
        outputs = source.get("outputs")
    else:
        amounts = source
        proc = process_params or {}
        outputs = None

    calcs = project["calculations"]
    calc_map = {c["id"]: c for c in calcs}
    known_calc_ids = set(calc_map.keys())

    parse_errors: Dict[str, str] = {}
    dep_map: Dict[str, List[str]] = {}
    for calc in calcs:
        try:
            ast = parse_formula_ast(calc["formula"])
            deps: Set[str] = set()
            _collect_deps(ast, deps, known_calc_ids)
            dep_map[calc["id"]] = sorted(deps)
        except Exception as exc:
            parse_errors[calc["id"]] = str(exc)
            dep_map[calc["id"]] = []

    color: Dict[str, int] = {c["id"]: 0 for c in calcs}
    cycle_errors: Dict[str, str] = {}
    eval_order: List[str] = []
    stack: List[str] = []

    def dfs(cid: str) -> bool:
        color[cid] = 1
        stack.append(cid)
        has_cycle = False
        for dep in dep_map.get(cid, []):
            if dep not in calc_map:
                continue
            c = color.get(dep, 0)
            if c == 1:
                cycle_start = stack.index(dep)
                cycle_path = " -> ".join(stack[cycle_start:] + [dep])
                msg = f"Circular dependency detected: {cycle_path}"
                for k in range(cycle_start, len(stack)):
                    cycle_errors[stack[k]] = msg
                has_cycle = True
            elif c == 0:
                if dfs(dep):
                    if cid not in cycle_errors:
                        cycle_errors[cid] = cycle_errors.get(dep, f"Circular dependency involving '{dep}'")
                    has_cycle = True
            elif dep in cycle_errors:
                if cid not in cycle_errors:
                    cycle_errors[cid] = cycle_errors.get(dep, f"Depends on circular calculation '{dep}'")
                has_cycle = True
        stack.pop()
        color[cid] = 2
        eval_order.append(cid)
        return has_cycle

    for calc in calcs:
        if color[calc["id"]] == 0:
            dfs(calc["id"])

    results: Dict[str, Dict[str, Any]] = {}
    calc_values: Dict[str, Optional[float]] = {}
    calc_compat: Dict[str, bool] = {}

    for cid in eval_order:
        calc = calc_map[cid]
        deps = dep_map.get(cid, [])
        if cid in cycle_errors:
            err = cycle_errors[cid]
            calc_values[cid] = None
            calc_compat[cid] = False
            results[cid] = {
                "calcId": cid,
                "value": None,
                "display": "ERR",
                "error": err,
                "dependencies": deps,
                "solverCompatible": False,
                "incompatibilityReason": err,
            }
            continue
        if cid in parse_errors:
            err = parse_errors[cid]
            calc_values[cid] = None
            calc_compat[cid] = False
            results[cid] = {
                "calcId": cid,
                "value": None,
                "display": "ERR",
                "error": err,
                "dependencies": deps,
                "solverCompatible": False,
                "incompatibilityReason": err,
            }
            continue

        outcome = evaluate_formula_expression(
            calc["formula"],
            {
                "ingredients": project["ingredients"],
                "amounts": amounts,
                "processParams": proc,
                "outputs": outputs,
                "calcValues": calc_values,
                "knownCalcIds": known_calc_ids,
                "calcSolverCompat": calc_compat,
            },
        )
        is_compat = (
            calc["calcType"] != "composite"
            and bool(calc["solverCompatible"])
            and bool(outcome["solverCompatible"])
        )
        incompat_reason = outcome["incompatibilityReason"]
        if not is_compat and not incompat_reason:
            incompat_reason = f"Calculation '{calc['label']}' ({calc['calcType']}) is not linear/solver-compatible."

        calc_values[cid] = outcome["value"]
        calc_compat[cid] = is_compat
        results[cid] = {
            "calcId": cid,
            "value": outcome["value"],
            "display": "ERR" if outcome["error"] else _format_calc_display(outcome["value"], calc.get("unit", "")),
            "error": outcome["error"],
            "dependencies": deps,
            "solverCompatible": is_compat,
            "incompatibilityReason": None if is_compat else incompat_reason,
        }

    return results


# =============================================================================
# 2. Two-Phase Simplex LP Solver + KB Diagnostics + IIS + Relaxations
# =============================================================================

PIVOT_EPS = 1e-9
FEAS_EPS = 1e-7
RATIO_TIE_EPS = 1e-12


def _pivot_tableau(tab: List[List[float]], leave_row: int, enter_col: int) -> None:
    num_rows = len(tab)
    num_cols = len(tab[0])
    pivot = tab[leave_row][enter_col]
    leave_arr = tab[leave_row]
    for j in range(num_cols):
        leave_arr[j] /= pivot
    leave_arr[enter_col] = 1.0

    for r in range(num_rows):
        if r == leave_row:
            continue
        row_arr = tab[r]
        factor = row_arr[enter_col]
        if abs(factor) < 1e-15:
            continue
        for j in range(num_cols):
            row_arr[j] -= factor * leave_arr[j]
        row_arr[enter_col] = 0.0


def _run_simplex_iterations(
    tab: List[List[float]], basis: List[int], active_cols: int, max_iter: int
) -> Tuple[str, int]:
    m = len(basis)
    rhs_col = len(tab[0]) - 1
    iterations = 0

    while iterations < max_iter:
        enter_col = -1
        obj_row = tab[m]
        for j in range(active_cols):
            if obj_row[j] < -PIVOT_EPS:
                enter_col = j
                break
        if enter_col == -1:
            return "optimal", iterations

        leave_row = -1
        best_ratio = math.inf
        for i in range(m):
            a = tab[i][enter_col]
            if a > PIVOT_EPS:
                rhs = 0.0 if (tab[i][rhs_col] < 0.0 and tab[i][rhs_col] > -1e-12) else tab[i][rhs_col]
                ratio = rhs / a
                if (
                    ratio < best_ratio - RATIO_TIE_EPS
                    or (abs(ratio - best_ratio) <= RATIO_TIE_EPS and leave_row != -1 and basis[i] < basis[leave_row])
                ):
                    best_ratio = ratio
                    leave_row = i

        if leave_row == -1:
            return "unbounded", iterations

        _pivot_tableau(tab, leave_row, enter_col)
        basis[leave_row] = enter_col
        iterations += 1

    return "max_iter", iterations


def solve_two_phase_simplex(
    num_vars: int, objective_c: List[float], rows: List[Dict[str, Any]]
) -> Dict[str, Any]:
    if num_vars == 0:
        for row in rows:
            op = row["op"]
            rhs = row["rhs"]
            if op == "=" and abs(rhs) > FEAS_EPS:
                return {"status": "infeasible", "x": [], "objective": 0.0, "iterations": 0}
            if op == "<=" and 0.0 > rhs + FEAS_EPS:
                return {"status": "infeasible", "x": [], "objective": 0.0, "iterations": 0}
            if op == ">=" and 0.0 < rhs - FEAS_EPS:
                return {"status": "infeasible", "x": [], "objective": 0.0, "iterations": 0}
        return {"status": "optimal", "x": [], "objective": 0.0, "iterations": 0}

    norm_rows: List[Dict[str, Any]] = []
    for row in rows:
        rhs = float(row["rhs"])
        if rhs < -1e-12:
            op = ">=" if row["op"] == "<=" else ("<=" if row["op"] == ">=" else "=")
            norm_rows.append({"coeffs": [-float(v) for v in row["coeffs"]], "op": op, "rhs": -rhs})
        else:
            norm_rows.append(
                {
                    "coeffs": [float(v) for v in row["coeffs"]],
                    "op": row["op"],
                    "rhs": 0.0 if abs(rhs) <= 1e-12 else rhs,
                }
            )

    m = len(norm_rows)
    next_col = num_vars
    slack_cols: List[Tuple[int, int, float]] = []
    art_cols: List[Tuple[int, int]] = []

    for i in range(m):
        op = norm_rows[i]["op"]
        if op == "<=":
            slack_cols.append((i, next_col, 1.0))
            next_col += 1
        elif op == ">=":
            slack_cols.append((i, next_col, -1.0))
            next_col += 1

    non_art_cols = next_col
    for i in range(m):
        op = norm_rows[i]["op"]
        if op in (">=", "="):
            art_cols.append((i, next_col))
            next_col += 1

    total_cols = next_col
    rhs_col = total_cols
    tab = [[0.0] * (total_cols + 1) for _ in range(m + 1)]
    basis = [-1] * m

    for i in range(m):
        coeffs = norm_rows[i]["coeffs"]
        for j in range(num_vars):
            tab[i][j] = coeffs[j] if j < len(coeffs) else 0.0
        tab[i][rhs_col] = norm_rows[i]["rhs"]

    for r_idx, col_idx, sign in slack_cols:
        tab[r_idx][col_idx] = sign
        if sign == 1.0:
            basis[r_idx] = col_idx

    art_set: Set[int] = set()
    for r_idx, col_idx in art_cols:
        tab[r_idx][col_idx] = 1.0
        basis[r_idx] = col_idx
        art_set.add(col_idx)

    total_iterations = 0

    if art_cols:
        for _, col_idx in art_cols:
            tab[m][col_idx] = 1.0
        for i in range(m):
            if basis[i] in art_set:
                for j in range(rhs_col + 1):
                    tab[m][j] -= tab[i][j]

        _, it1 = _run_simplex_iterations(tab, basis, total_cols, 600)
        total_iterations += it1

        phase1_obj = -tab[m][rhs_col]
        if phase1_obj > FEAS_EPS:
            return {
                "status": "infeasible",
                "x": [0.0] * num_vars,
                "objective": phase1_obj,
                "iterations": total_iterations,
            }

        keep_rows = [True] * m
        for i in range(m):
            if basis[i] not in art_set:
                continue
            pivot_col = -1
            for j in range(non_art_cols):
                if abs(tab[i][j]) > PIVOT_EPS:
                    pivot_col = j
                    break
            if pivot_col != -1:
                _pivot_tableau(tab, i, pivot_col)
                basis[i] = pivot_col
            else:
                keep_rows[i] = False

        active_rows = [i for i in range(m) if keep_rows[i]]
        m2 = len(active_rows)
        p2_tab = [[0.0] * (non_art_cols + 1) for _ in range(m2 + 1)]
        p2_basis = [0] * m2

        for r, orig_r in enumerate(active_rows):
            for j in range(non_art_cols):
                p2_tab[r][j] = tab[orig_r][j]
            p2_tab[r][non_art_cols] = tab[orig_r][rhs_col]
            p2_basis[r] = basis[orig_r]

        for j in range(num_vars):
            p2_tab[m2][j] = objective_c[j] if j < len(objective_c) else 0.0
        for r in range(m2):
            cb = p2_tab[m2][p2_basis[r]]
            if abs(cb) > 1e-15:
                for j in range(non_art_cols + 1):
                    p2_tab[m2][j] -= cb * p2_tab[r][j]

        st2, it2 = _run_simplex_iterations(p2_tab, p2_basis, non_art_cols, 600)
        total_iterations += it2
        if st2 == "unbounded":
            return {"status": "unbounded", "x": [0.0] * num_vars, "objective": -math.inf, "iterations": total_iterations}

        sol = [0.0] * num_vars
        for r in range(m2):
            if p2_basis[r] < num_vars:
                val = p2_tab[r][non_art_cols]
                sol[p2_basis[r]] = 0.0 if (val < 0.0 and val > -1e-9) else val
        return {"status": "optimal", "x": sol, "objective": -p2_tab[m2][non_art_cols], "iterations": total_iterations}

    for j in range(num_vars):
        tab[m][j] = objective_c[j] if j < len(objective_c) else 0.0
    for i in range(m):
        cb = tab[m][basis[i]]
        if abs(cb) > 1e-15:
            for j in range(rhs_col + 1):
                tab[m][j] -= cb * tab[i][j]

    st2, it2 = _run_simplex_iterations(tab, basis, non_art_cols, 600)
    total_iterations += it2
    if st2 == "unbounded":
        return {"status": "unbounded", "x": [0.0] * num_vars, "objective": -math.inf, "iterations": total_iterations}

    sol = [0.0] * num_vars
    for i in range(m):
        if basis[i] < num_vars:
            val = tab[i][rhs_col]
            sol[basis[i]] = 0.0 if (val < 0.0 and val > -1e-9) else val
    return {"status": "optimal", "x": sol, "objective": -tab[m][rhs_col], "iterations": total_iterations}


def _get_linear_calc_coeffs(project: Dict[str, Any], calc: Dict[str, Any]) -> Tuple[Dict[str, float], float]:
    coeffs: Dict[str, float] = {}
    if calc["calcType"] in ("weighted_sum", "manual_total"):
        attr_key = calc.get("attributeKey")
        divisor = float(calc.get("divisor") or (100.0 if attr_key else 1.0))
        for ing in project["ingredients"]:
            if not attr_key:
                coeffs[ing["id"]] = 1.0 / divisor
            else:
                coeffs[ing["id"]] = float(ing.get("attributes", {}).get(attr_key) or 0.0) / divisor
        return coeffs, 0.0

    zero_map: Dict[str, Optional[float]] = {ing["id"]: 0.0 for ing in project["ingredients"]}
    base_eval = evaluate_project_calculations(project, zero_map)[calc["id"]]
    constant = float(base_eval["value"] or 0.0)
    for ing in project["ingredients"]:
        probe = dict(zero_map)
        probe[ing["id"]] = 1.0
        probe_eval = evaluate_project_calculations(project, probe)[calc["id"]]
        coeffs[ing["id"]] = float(probe_eval["value"] if probe_eval["value"] is not None else constant) - constant
    return coeffs, constant


def _solve_with_constraints(
    lp_ctx: Dict[str, Any], constraints: List[Dict[str, Any]], mode: Dict[str, Any]
) -> Dict[str, Any]:
    adjustable = lp_ctx["adjustable"]
    lower_bounds = lp_ctx["lowerBounds"]
    upper_bounds = lp_ctx["upperBounds"]
    initial_vals = lp_ctx["initialVals"]
    fixed_values = lp_ctx["fixedValues"]
    calc_map = lp_ctx["calcMap"]
    project = lp_ctx["project"]

    n = len(adjustable)
    for j in range(n):
        if lower_bounds[j] > upper_bounds[j] + FEAS_EPS:
            return {"feasible": False, "values": dict(fixed_values), "objective": math.inf, "iterations": 0}

    kind = mode["kind"]
    if kind == "min_deviation":
        num_vars = 3 * n
    elif kind == "min_abs_calc":
        num_vars = n + 2
    else:
        num_vars = n

    obj_c = [0.0] * num_vars
    rows: List[Dict[str, Any]] = []

    for j in range(n):
        coeffs = [0.0] * num_vars
        coeffs[j] = 1.0
        rows.append({"coeffs": coeffs, "op": "<=", "rhs": upper_bounds[j] - lower_bounds[j]})

    for constraint in constraints:
        calc = calc_map.get(constraint["calcId"])
        if not calc:
            continue
        ing_coeffs, constant = _get_linear_calc_coeffs(project, calc)
        fixed_sum = constant
        for ing_id, val in fixed_values.items():
            fixed_sum += ing_coeffs.get(ing_id, 0.0) * val

        row_coeffs = [0.0] * num_vars
        lower_shift = 0.0
        for j in range(n):
            a = ing_coeffs.get(adjustable[j]["id"], 0.0)
            row_coeffs[j] = a
            lower_shift += a * lower_bounds[j]

        rows.append(
            {
                "coeffs": row_coeffs,
                "op": constraint["op"],
                "rhs": float(constraint["target"]) - fixed_sum - lower_shift,
            }
        )

    if kind == "min_deviation":
        for j in range(n):
            d_plus = n + j
            d_minus = 2 * n + j
            obj_c[d_plus] = 1.0
            obj_c[d_minus] = 1.0
            row_coeffs = [0.0] * num_vars
            row_coeffs[j] = 1.0
            row_coeffs[d_plus] = -1.0
            row_coeffs[d_minus] = 1.0
            rows.append({"coeffs": row_coeffs, "op": "=", "rhs": initial_vals[j] - lower_bounds[j]})
    elif kind == "linear_calc":
        calc = calc_map.get(mode["calcId"])
        if calc:
            ing_coeffs, _ = _get_linear_calc_coeffs(project, calc)
            sign = 1.0 if mode["direction"] == "min" else -1.0
            for j in range(n):
                obj_c[j] = sign * ing_coeffs.get(adjustable[j]["id"], 0.0)
    elif kind == "min_abs_calc":
        calc = calc_map.get(mode["calcId"])
        if calc:
            ing_coeffs, constant = _get_linear_calc_coeffs(project, calc)
            fixed_sum = constant
            for ing_id, val in fixed_values.items():
                fixed_sum += ing_coeffs.get(ing_id, 0.0) * val
            row_coeffs = [0.0] * num_vars
            lower_shift = 0.0
            for j in range(n):
                a = ing_coeffs.get(adjustable[j]["id"], 0.0)
                row_coeffs[j] = a
                lower_shift += a * lower_bounds[j]
            row_coeffs[n] = -1.0
            row_coeffs[n + 1] = 1.0
            obj_c[n] = 1.0
            obj_c[n + 1] = 1.0
            rows.append(
                {
                    "coeffs": row_coeffs,
                    "op": "=",
                    "rhs": float(mode["target"]) - fixed_sum - lower_shift,
                }
            )

    sol = solve_two_phase_simplex(num_vars, obj_c, rows)
    if sol["status"] != "optimal":
        return {"feasible": False, "values": dict(fixed_values), "objective": sol["objective"], "iterations": sol["iterations"]}

    solved = dict(fixed_values)
    for j in range(n):
        solved[adjustable[j]["id"]] = lower_bounds[j] + sol["x"][j]
    return {"feasible": True, "values": solved, "objective": sol["objective"], "iterations": sol["iterations"]}


def _eval_calc_at_values(project: Dict[str, Any], calc: Dict[str, Any], values: Dict[str, float]) -> float:
    coeffs, constant = _get_linear_calc_coeffs(project, calc)
    total = constant
    for ing in project["ingredients"]:
        total += coeffs.get(ing["id"], 0.0) * values.get(ing["id"], 0.0)
    return total


def solve_formulation(request: Dict[str, Any]) -> Dict[str, Any]:
    project = request["project"]
    experiment_id = request["experimentId"]
    ingredient_locks = request.get("ingredientLocks") or {}
    calc_constraints = request.get("calcConstraints") or []
    objective = request.get("objective")
    enforce_zero_rule = request.get("enforceUncountableZeroRule", True)

    experiment = next((e for e in project["experiments"] if e["id"] == experiment_id), project["experiments"][0])
    calc_map = {c["id"]: c for c in project["calculations"]}

    diagnostics: List[Dict[str, Any]] = []
    fixed_values: Dict[str, float] = {}
    adjustable: List[Dict[str, Any]] = []
    lower_bounds: List[float] = []
    upper_bounds: List[float] = []
    initial_vals: List[float] = []
    zero_frozen_ids: List[str] = []
    locked_ids: List[str] = []
    original_amounts: Dict[str, float] = {}

    for ing in project["ingredients"]:
        ing_id = ing["id"]
        raw_val = experiment["ingredients"].get(ing_id)
        numeric_val = float(raw_val) if raw_val is not None else 0.0
        original_amounts[ing_id] = numeric_val
        lock = ingredient_locks.get(ing_id)

        if lock and lock.get("locked"):
            locked_ids.append(ing_id)
            fixed_values[ing_id] = numeric_val
        elif enforce_zero_rule and (raw_val is None or float(raw_val) == 0.0):
            zero_frozen_ids.append(ing_id)
            fixed_values[ing_id] = 0.0
        else:
            adjustable.append(ing)
            lo = lock.get("minWt") if (lock and lock.get("minWt") is not None) else ing["minWt"]
            hi = lock.get("maxWt") if (lock and lock.get("maxWt") is not None) else ing["maxWt"]
            lower_bounds.append(max(0.0, float(lo)))
            upper_bounds.append(float(hi))
            initial_vals.append(numeric_val)

    adjustable_count = len(adjustable)
    equality_lock_count = sum(1 for c in calc_constraints if c["op"] == "=")
    degrees_of_freedom = adjustable_count - equality_lock_count

    baseline_evals = evaluate_project_calculations(project, experiment)

    hard_blocked = False
    referenced_calc_ids: List[str] = []
    seen_refs: Set[str] = set()
    for c in calc_constraints:
        if c["calcId"] not in seen_refs:
            referenced_calc_ids.append(c["calcId"])
            seen_refs.add(c["calcId"])
    if objective and "calcId" in objective and objective["calcId"] not in seen_refs:
        referenced_calc_ids.append(objective["calcId"])
        seen_refs.add(objective["calcId"])

    # KB Issue #4: Non-solver-compatible calculation
    for calc_id in referenced_calc_ids:
        calc = calc_map.get(calc_id)
        eval_res = baseline_evals.get(calc_id)
        if not calc or not calc.get("solverCompatible") or (eval_res and not eval_res.get("solverCompatible")):
            hard_blocked = True
            diagnostics.append(
                {
                    "code": "NON_SOLVER_COMPATIBLE_CALC",
                    "kbReference": "KB Issue 4: Non-Solver-Compatible (Composite/Custom) Calculation",
                    "severity": "error",
                    "message": f"Calculation '{calc['label'] if calc else calc_id}' uses a non-linear/composite formula ({calc['formula'] if calc else 'unknown'}) and cannot be locked in the linear solver.",
                    "affectedIds": [calc_id],
                }
            )

    # KB Issue #5: Missing attribute data
    adj_ids = {a["id"] for a in adjustable}
    for calc_id in referenced_calc_ids:
        calc = calc_map.get(calc_id)
        if not calc or not calc.get("solverCompatible") or not calc.get("attributeKey"):
            continue
        attr_key = calc["attributeKey"]
        missing_ings: List[Dict[str, Any]] = []
        present_vals: List[float] = []
        for ing in project["ingredients"]:
            val = ing.get("attributes", {}).get(attr_key)
            is_relevant = (ing["id"] in adj_ids) or (fixed_values.get(ing["id"], 0.0) > 0.0)
            if val is not None:
                present_vals.append(float(val))
            elif is_relevant:
                missing_ings.append(ing)
        if missing_ings:
            hard_blocked = True
            mean_val = round_n(sum(present_vals) / len(present_vals), 3) if present_vals else 0.0
            diagnostics.append(
                {
                    "code": "MISSING_ATTRIBUTE_DATA",
                    "kbReference": "KB Issue 5: Missing Ingredient Attribute Data",
                    "severity": "error",
                    "message": f"Attribute '{attr_key}' required by '{calc['label']}' is missing on: {', '.join(i['name'] for i in missing_ings)}.",
                    "affectedIds": [i["id"] for i in missing_ings],
                    "fix": {
                        "actionType": "fill_attribute",
                        "label": f"Fill '{attr_key}' on {missing_ings[0]['name']} with {mean_val}",
                        "targetId": missing_ings[0]["id"],
                        "suggestedValue": mean_val,
                    },
                }
            )

    # KB Issue #1: Zero/blank ingredient frozen
    zero_diag_index = -1
    if zero_frozen_ids:
        zero_diag_index = len(diagnostics)
        ing_name_map = {i["id"]: i["name"] for i in project["ingredients"]}
        names = ", ".join(ing_name_map.get(zid, zid) for zid in zero_frozen_ids)
        diagnostics.append(
            {
                "code": "ZERO_OR_BLANK_INGREDIENT",
                "kbReference": "KB Issue 1: Blank or Zero Ingredient Amounts",
                "severity": "warning",
                "message": f"Ingredient(s) {names} start at 0 or blank and are held frozen at 0 under Uncountable's zero-ingredient solver rule. Seed with a small non-zero amount (e.g., 1 wt%) to unlock.",
                "affectedIds": list(zero_frozen_ids),
                "fix": {
                    "actionType": "seed_zero_ingredients",
                    "label": f"Seed {names} to 1.0 wt%",
                    "targetId": zero_frozen_ids[0],
                    "suggestedValue": 1.0,
                },
            }
        )

    # KB Issue #2: Over-constrained degrees of freedom
    is_over_constrained = degrees_of_freedom < 0 or (adjustable_count == 0 and len(calc_constraints) > 0)
    if is_over_constrained:
        unlock_target = (
            locked_ids[0]
            if locked_ids
            else (zero_frozen_ids[0] if zero_frozen_ids else (project["ingredients"][0]["id"] if project["ingredients"] else ""))
        )
        ing_name_map = {i["id"]: i["name"] for i in project["ingredients"]}
        unlock_name = ing_name_map.get(unlock_target, unlock_target)
        diag: Dict[str, Any] = {
            "code": "OVER_CONSTRAINED_DOF",
            "kbReference": "KB Issue 2: Over-Constrained System (Insufficient Degrees of Freedom)",
            "severity": "error",
            "message": f"Only {adjustable_count} adjustable ingredient(s) for {equality_lock_count} equality calculation lock(s) (DOF = {degrees_of_freedom}). Unlock at least {max(1, -degrees_of_freedom)} ingredient(s) or relax an equality lock.",
            "affectedIds": list(locked_ids) if locked_ids else [c["id"] for c in calc_constraints if c["op"] == "="],
        }
        if unlock_target:
            diag["fix"] = {
                "actionType": "unlock_ingredient",
                "label": f"Unlock {unlock_name} to restore DOF",
                "targetId": unlock_target,
            }
        diagnostics.append(diag)

    if hard_blocked:
        return {
            "status": "blocked",
            "solvedIngredients": original_amounts,
            "solvedCalculations": {k: v["value"] for k, v in baseline_evals.items()},
            "adjustableCount": adjustable_count,
            "equalityLockCount": equality_lock_count,
            "degreesOfFreedom": degrees_of_freedom,
            "diagnostics": diagnostics,
            "iisConstraintIds": [],
            "relaxations": [],
            "iterations": 0,
            "totalDeviation": 0.0,
        }

    lp_ctx = {
        "project": project,
        "adjustable": adjustable,
        "lowerBounds": lower_bounds,
        "upperBounds": upper_bounds,
        "initialVals": initial_vals,
        "fixedValues": fixed_values,
        "calcMap": calc_map,
    }

    if objective and "calcId" in objective:
        mode = {"kind": "linear_calc", "calcId": objective["calcId"], "direction": objective["direction"]}
    else:
        mode = {"kind": "min_deviation"}

    primary_sol = _solve_with_constraints(lp_ctx, calc_constraints, mode)

    if primary_sol["feasible"]:
        rounded_solved: Dict[str, float] = {}
        total_deviation = 0.0
        for ing in project["ingredients"]:
            val = primary_sol["values"].get(ing["id"], 0.0)
            clean_val = 0.0 if abs(val) < 1e-9 else round6(val)
            rounded_solved[ing["id"]] = clean_val
            total_deviation += abs(clean_val - original_amounts.get(ing["id"], 0.0))

        solved_eval = evaluate_project_calculations(project, rounded_solved, experiment.get("processParams"))
        return {
            "status": "feasible",
            "solvedIngredients": rounded_solved,
            "solvedCalculations": {k: v["value"] for k, v in solved_eval.items()},
            "adjustableCount": adjustable_count,
            "equalityLockCount": equality_lock_count,
            "degreesOfFreedom": degrees_of_freedom,
            "diagnostics": diagnostics,
            "iisConstraintIds": [],
            "relaxations": [],
            "iterations": primary_sol["iterations"],
            "totalDeviation": round6(total_deviation),
        }

    # Infeasible path
    if zero_diag_index != -1:
        diagnostics[zero_diag_index]["severity"] = "error"

    # KB Issue #3: Hidden locks
    hidden_constraints = [
        c for c in calc_constraints if c.get("hidden") is True or (calc_map.get(c["calcId"], {}).get("hidden") is True)
    ]
    if hidden_constraints:
        visible_only = [
            c
            for c in calc_constraints
            if not (c.get("hidden") is True or (calc_map.get(c["calcId"], {}).get("hidden") is True))
        ]
        without_hidden = _solve_with_constraints(lp_ctx, visible_only, {"kind": "feasibility"})
        hidden_labels = ", ".join(
            f"{calc_map.get(c['calcId'], {}).get('label', c['calcId'])} {c['op']} {c['target']}"
            for c in hidden_constraints
        )
        diagnostics.append(
            {
                "code": "HIDDEN_LOCK_CONFLICT",
                "kbReference": "KB Issue 3: Hidden Calculation Lock Conflict",
                "severity": "error",
                "message": (
                    f"Hidden calculation lock ({hidden_labels}) conflicts with active visible targets. Unlocking hidden constraints restores feasibility."
                    if without_hidden["feasible"]
                    else f"Hidden calculation lock ({hidden_labels}) is active alongside infeasible constraints."
                ),
                "affectedIds": [c["id"] for c in hidden_constraints],
                "fix": {
                    "actionType": "unlock_hidden_locks",
                    "label": f"Unlock hidden constraint(s): {hidden_labels}",
                    "targetId": hidden_constraints[0]["id"],
                },
            }
        )

    # Deletion-filtering exact minimal IIS
    iis_ids = [c["id"] for c in calc_constraints]
    for c in calc_constraints:
        cand_subset = [cid for cid in iis_ids if cid != c["id"]]
        subset_constraints = [item for item in calc_constraints if item["id"] in cand_subset]
        check = _solve_with_constraints(lp_ctx, subset_constraints, {"kind": "feasibility"})
        if not check["feasible"]:
            iis_ids = cand_subset

    # Verified one-click minimum-slack relaxations
    relaxations: List[Dict[str, Any]] = []
    c_by_id = {c["id"]: c for c in calc_constraints}
    cand_relax_ids = [cid for cid in iis_ids if c_by_id.get(cid, {}).get("calcId") != "total_wt"]
    ids_to_relax = cand_relax_ids if cand_relax_ids else iis_ids

    for cid in ids_to_relax:
        target_c = c_by_id.get(cid)
        if not target_c:
            continue
        calc = calc_map.get(target_c["calcId"])
        if not calc:
            continue
        other_constraints = [c for c in calc_constraints if c["id"] != cid]
        relaxed_target: Optional[float] = None

        if target_c["op"] == "<=":
            opt = _solve_with_constraints(
                lp_ctx, other_constraints, {"kind": "linear_calc", "calcId": target_c["calcId"], "direction": "min"}
            )
            if opt["feasible"]:
                min_achievable = _eval_calc_at_values(project, calc, opt["values"])
                relaxed_target = math.ceil((min_achievable + 1e-6) * 1000.0) / 1000.0
        elif target_c["op"] == ">=":
            opt = _solve_with_constraints(
                lp_ctx, other_constraints, {"kind": "linear_calc", "calcId": target_c["calcId"], "direction": "max"}
            )
            if opt["feasible"]:
                max_achievable = _eval_calc_at_values(project, calc, opt["values"])
                relaxed_target = math.floor((max_achievable - 1e-6) * 1000.0) / 1000.0
        elif target_c["op"] == "=":
            opt = _solve_with_constraints(
                lp_ctx,
                other_constraints,
                {"kind": "min_abs_calc", "calcId": target_c["calcId"], "target": target_c["target"]},
            )
            if opt["feasible"]:
                closest = _eval_calc_at_values(project, calc, opt["values"])
                relaxed_target = round_n(closest, 4)

        if relaxed_target is not None:
            relaxed_constraints = [
                ({**c, "target": relaxed_target} if c["id"] == cid else c) for c in calc_constraints
            ]
            verify = _solve_with_constraints(lp_ctx, relaxed_constraints, {"kind": "feasibility"})
            if verify["feasible"]:
                relaxations.append(
                    {
                        "constraintId": cid,
                        "label": f"{calc['label']} ({target_c['op']})",
                        "currentTarget": target_c["target"],
                        "relaxedTarget": relaxed_target,
                        "delta": round_n(relaxed_target - float(target_c["target"]), 4),
                        "unit": calc.get("unit", ""),
                    }
                )

    has_specific_cause = any(
        d["severity"] == "error"
        and d["code"] in ("ZERO_OR_BLANK_INGREDIENT", "OVER_CONSTRAINED_DOF", "HIDDEN_LOCK_CONFLICT")
        for d in diagnostics
    )
    if not has_specific_cause:
        iis_summary = " vs ".join(
            f"{calc_map.get(c_by_id[cid]['calcId'], {}).get('label', c_by_id[cid]['calcId'])} {c_by_id[cid]['op']} {c_by_id[cid]['target']}"
            for cid in iis_ids
            if cid in c_by_id
        )
        poly_diag: Dict[str, Any] = {
            "code": "INFEASIBLE_POLYTOPE",
            "kbReference": "KB Issue 6: Infeasible Polytope (Conflicting Constraint Bounds)",
            "severity": "error",
            "message": f"No feasible formulation exists within ingredient bounds. Conflicting constraint subset (IIS): {iis_summary}.",
            "affectedIds": list(iis_ids),
        }
        if relaxations:
            top_r = relaxations[0]
            poly_diag["fix"] = {
                "actionType": "relax_constraint",
                "label": f"Relax {top_r['label']} from {top_r['currentTarget']} to {top_r['relaxedTarget']} {top_r['unit']}",
                "targetId": top_r["constraintId"],
                "suggestedValue": top_r["relaxedTarget"],
            }
        diagnostics.append(poly_diag)

    return {
        "status": "blocked" if is_over_constrained else "infeasible",
        "solvedIngredients": original_amounts,
        "solvedCalculations": {k: v["value"] for k, v in baseline_evals.items()},
        "adjustableCount": adjustable_count,
        "equalityLockCount": equality_lock_count,
        "degreesOfFreedom": degrees_of_freedom,
        "diagnostics": diagnostics,
        "iisConstraintIds": iis_ids,
        "relaxations": relaxations,
        "iterations": primary_sol["iterations"],
        "totalDeviation": 0.0,
    }


# =============================================================================
# 3. ANYinstrument Deterministic Parser
# =============================================================================

DELIMITERS = [
    (";", "semicolon"),
    (",", "comma"),
    ("\t", "tab"),
    ("|", "pipe"),
]

MISSING_TOKENS = {"", "-", "--", "na", "n/a", "nan", "null", "nd", "none"}

FIELD_SYNONYMS: Dict[str, List[str]] = {
    "mfi": ["mfi", "melt", "flow", "meltflow", "index", "190c", "mi"],
    "dart_impact": ["dart", "impact", "f50", "drop", "grams"],
    "haze": ["haze", "clarity", "turbidity", "optical"],
    "melt_temp": ["melt", "temp", "temperature", "extruder", "die"],
    "dropping_point": ["dropping", "drop", "point", "dp"],
    "worked_pen": ["worked", "pen", "penetration", "cone"],
    "oxidation_h": ["oxidation", "rpvot", "oitt", "stability"],
    "cook_temp": ["cook", "temp", "temperature", "kettle"],
    "voc_g_l": ["voc", "volatile", "organic"],
    "contrast_ratio": ["contrast", "opacity", "hiding", "ratio"],
    "scrub_cycles": ["scrub", "abrasion", "cycles", "d2486"],
    "grind_rpm": ["grind", "rpm", "cowles", "speed", "dispersion"],
}

IDENTIFIER_HINTS = {"exp", "experiment", "sample", "batch", "code", "run", "formulation", "id", "name"}
CURVE_X_HINTS = {"freq", "frequency", "shear", "rate", "time", "strain", "wavelength", "angle", "rpm"}


def _split_delimited_line(line: str, delimiter: str) -> List[str]:
    result: List[str] = []
    current: List[str] = []
    in_quotes = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == '"':
            if in_quotes and i + 1 < n and line[i + 1] == '"':
                current.append('"')
                i += 2
                continue
            in_quotes = not in_quotes
        elif ch == delimiter and not in_quotes:
            result.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
        i += 1
    result.append("".join(current).strip())
    return result


def _is_explicit_comment(line: str) -> bool:
    t = line.strip()
    return len(t) == 0 or t.startswith("#") or t.startswith("//") or t.startswith("---")


def _tokenize_header(header: str) -> List[str]:
    without_parens = re.sub(r"\([^)]*\)", " ", header)
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", without_parens)
    return [tok for tok in re.split(r"[^a-z0-9]+", spaced.lower()) if tok]


def _extract_header_unit(header: str) -> Optional[str]:
    m = re.search(r"\(([^)]+)\)", header)
    if m:
        return m.group(1).strip()
    low = header.lower()
    if low.endswith("_grams") or low.endswith("_g"):
        return "g"
    if low.endswith("_pct") or low.endswith("_percent"):
        return "%"
    if low.endswith("_hz"):
        return "Hz"
    if low.endswith("_c") or low.endswith("_degc"):
        return "°C"
    return None


def _parse_cell(raw_cell: str, prefer_euro: bool) -> Dict[str, Any]:
    trimmed = raw_cell.strip()
    if trimmed.lower() in MISSING_TOKENS:
        return {
            "isNull": True,
            "numericValue": None,
            "censoredFlag": None,
            "unit": None,
            "isEuroDecimal": False,
            "raw": trimmed,
        }

    working = trimmed
    censored_op: Optional[str] = None
    cm = re.match(r"^([<>]=?)\s*(.+)$", working)
    if cm:
        censored_op = cm.group(1)
        working = cm.group(2).strip()

    nm = re.match(
        r"^([+-]?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?)(?:\s*([a-zA-Z%°µμ][a-zA-Z0-9/%°µμ*._^-]*(?:\s*/\s*[a-zA-Z0-9._^-]+)?))?$",
        working,
    )
    if not nm:
        return {
            "isNull": False,
            "numericValue": None,
            "censoredFlag": None,
            "unit": None,
            "isEuroDecimal": False,
            "raw": trimmed,
        }

    num_str = nm.group(1)
    unit = nm.group(2).strip() if nm.group(2) else None
    has_comma = "," in num_str
    has_dot = "." in num_str

    is_euro = False
    norm_num = num_str
    if has_comma and not has_dot:
        after_comma = num_str.split(",")[1]
        if prefer_euro or len(after_comma) != 3:
            is_euro = True
            norm_num = num_str.replace(",", ".")
        else:
            norm_num = num_str.replace(",", "")

    try:
        val = float(norm_num)
    except ValueError:
        return {
            "isNull": False,
            "numericValue": None,
            "censoredFlag": None,
            "unit": unit,
            "isEuroDecimal": is_euro,
            "raw": trimmed,
        }

    return {
        "isNull": False,
        "numericValue": val,
        "censoredFlag": f"{censored_op}{norm_num}" if censored_op else None,
        "unit": unit,
        "isEuroDecimal": is_euro,
        "raw": trimmed,
    }


def _score_delimiter(lines: List[str], delim: str) -> Tuple[float, int, int]:
    non_comment = [i for i, l in enumerate(lines) if not _is_explicit_comment(l)]
    if not non_comment:
        return -100.0, 0, 1

    counts = [len(_split_delimited_line(lines[idx], delim)) for idx in non_comment]
    first_multi = next((pos for pos, c in enumerate(counts) if c >= 2), -1)
    if first_multi == -1:
        return -100.0, non_comment[0], 1

    body_counts = counts[first_multi:]
    freq: Dict[int, int] = {}
    for c in body_counts:
        if c >= 2:
            freq[c] = freq.get(c, 0) + 1

    mode_cols = 2
    max_freq = 0
    for cols, f in freq.items():
        if f > max_freq or (f == max_freq and cols > mode_cols):
            max_freq = f
            mode_cols = cols

    consistency = max_freq / max(1, len(body_counts))
    header_idx = non_comment[first_multi]
    score = consistency * 10.0 + min(mode_cols, 12) * 0.4
    if counts[first_multi] == mode_cols:
        score += 4.0
    if counts[0] == 1 and first_multi > 0:
        score -= 9.0
    if delim == ",":
        hl = lines[non_comment[0]]
        if ";" in hl or "\t" in hl or "|" in hl:
            score -= 8.0
    return score, header_idx, mode_cols


def _map_header(
    header: str, detected_type: str, project: Optional[Dict[str, Any]]
) -> Tuple[Optional[str], Optional[str], float]:
    if detected_type == "identifier":
        return "experiment_name", "Experiment Name", 0.98
    if detected_type in ("curve_x", "curve_y") or not project:
        return None, None, 0.0

    header_tokens = _tokenize_header(header)
    header_lower = re.sub(r"\([^)]*\)", "", header).strip().lower()

    candidates: List[Tuple[str, str, Set[str]]] = []
    for out in project.get("outputs", []):
        toks = set(_tokenize_header(out["id"])) | set(_tokenize_header(out["label"])) | set(FIELD_SYNONYMS.get(out["id"], []))
        candidates.append((out["id"], out["label"], toks))
    for param in project.get("processParams", []):
        toks = set(_tokenize_header(param["id"])) | set(_tokenize_header(param["name"])) | set(FIELD_SYNONYMS.get(param["id"], []))
        candidates.append((param["id"], param["name"], toks))

    best_id: Optional[str] = None
    best_label: Optional[str] = None
    best_score = 0.0

    for cid, clabel, ctoks in candidates:
        if header_lower == cid.lower() or header_lower == clabel.lower():
            return cid, clabel, 1.0
        overlap = 0.0
        for tok in header_tokens:
            if tok in ctoks:
                overlap += 1.0
            else:
                for ctok in ctoks:
                    if len(ctok) >= 3 and (ctok in tok or tok in ctok):
                        overlap += 0.7
                        break
        if overlap == 0.0:
            continue
        base_len = len(_tokenize_header(clabel))
        score = min(0.96, overlap / max(1.0, min(len(header_tokens), base_len) + 0.35))
        if score > best_score:
            best_score = score
            best_id = cid
            best_label = clabel

    if best_score >= 0.35 and best_id:
        return best_id, best_label, round_n(best_score, 2)
    return None, None, 0.0


def parse_instrument_export(raw_text: str, project: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    norm_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    all_lines = norm_text.split("\n")
    while all_lines and all_lines[-1].strip() == "":
        all_lines.pop()

    warnings: List[Dict[str, str]] = []
    if not all_lines:
        return {
            "delimiter": ",",
            "delimiterName": "comma",
            "decimalSeparator": ".",
            "preambleLines": [],
            "headerRowIndex": 0,
            "singleChannelAvoided": False,
            "columns": [],
            "rows": [],
            "curves": [],
            "warnings": [{"code": "EMPTY_INPUT", "severity": "error", "message": "Empty instrument export text."}],
            "parserSpec": {
                "version": "1.0",
                "delimiter": ",",
                "decimalSeparator": ".",
                "preambleLinesSkipped": 0,
                "hasCurveData": False,
                "columnMappings": {},
            },
            "sdkSnippet": "# Empty instrument export",
        }

    winning_delim = (",", "comma")
    winning_score = -math.inf
    header_row_index = 0
    for ch, name in DELIMITERS:
        sc, h_idx, _ = _score_delimiter(all_lines, ch)
        if sc > winning_score:
            winning_score = sc
            winning_delim = (ch, name)
            header_row_index = h_idx

    delim_char, delim_name = winning_delim
    preamble_lines = [all_lines[i].strip() for i in range(header_row_index) if all_lines[i].strip()]
    header_line = all_lines[header_row_index]
    headers = _split_delimited_line(header_line, delim_char)
    single_channel_avoided = delim_char != "," and len(_split_delimited_line(header_line, ",")) <= 1

    if single_channel_avoided:
        warnings.append(
            {
                "code": "SINGLE_CHANNEL_AVOIDED",
                "severity": "info",
                "message": f"Detected {delim_name} delimiter ({len(headers)} channels); avoided naive comma-CSV 'single channel error' on header row.",
            }
        )

    raw_data_rows: List[Tuple[int, List[str]]] = []
    for i in range(header_row_index + 1, len(all_lines)):
        line = all_lines[i]
        if _is_explicit_comment(line):
            continue
        cells = _split_delimited_line(line, delim_char)
        if all(c == "" for c in cells):
            continue
        while len(cells) < len(headers):
            cells.append("")
        raw_data_rows.append((i + 1, cells))

    euro_hits = 0
    dot_hits = 0
    euro_re = re.compile(r"^[<>]?=?\s*[+-]?\d+,\d+(?:\s*[a-zA-Z%°µμ/0-9*._^-]+)?$")
    dot_re = re.compile(r"^[<>]?=?\s*[+-]?\d+\.\d+(?:\s*[a-zA-Z%°µμ/0-9*._^-]+)?$")
    for _, cells in raw_data_rows:
        for cell in cells:
            t = cell.strip()
            if euro_re.match(t):
                euro_hits += 1
            if dot_re.match(t):
                dot_hits += 1

    decimal_sep = "," if (euro_hits > dot_hits or (delim_char == ";" and euro_hits > 0)) else "."
    if decimal_sep == ",":
        warnings.append(
            {
                "code": "EURO_DECIMAL_NORMALIZED",
                "severity": "info",
                "message": f"Normalized {euro_hits} European comma-decimal reading(s) to standard '.' floats.",
            }
        )

    parsed_grid = [
        [_parse_cell(c, decimal_sep == ",") for c in cells[: len(headers)]] for _, cells in raw_data_rows
    ]

    # Identify identifier column
    id_col_index = -1
    for col_idx in range(len(headers)):
        toks = _tokenize_header(headers[col_idx])
        num_cnt = sum(1 for r in parsed_grid if r[col_idx]["numericValue"] is not None)
        non_null = sum(1 for r in parsed_grid if not r[col_idx]["isNull"])
        if any(t in IDENTIFIER_HINTS for t in toks) and num_cnt < non_null:
            id_col_index = col_idx
            break
    if id_col_index == -1:
        for col_idx in range(len(headers)):
            num_cnt = sum(1 for r in parsed_grid if r[col_idx]["numericValue"] is not None)
            non_null = sum(1 for r in parsed_grid if not r[col_idx]["isNull"])
            if non_null > 0 and num_cnt == 0:
                id_col_index = col_idx
                break
    if id_col_index == -1:
        id_col_index = 0

    # Curve detection
    exp_row_indices: Dict[str, List[int]] = {}
    for r_idx, (_, cells) in enumerate(raw_data_rows):
        exp_name = cells[id_col_index].strip() or f"Row-{r_idx + 1}"
        exp_row_indices.setdefault(exp_name, []).append(r_idx)

    has_repeated = any(len(idxs) >= 2 for idxs in exp_row_indices.values())
    curve_x_col = -1
    curve_y_cols: Set[int] = set()

    if has_repeated:
        for col_idx in range(len(headers)):
            if col_idx == id_col_index:
                continue
            toks = _tokenize_header(headers[col_idx])
            if not any(t in CURVE_X_HINTS for t in toks):
                continue
            varies_all = True
            for idxs in exp_row_indices.values():
                if len(idxs) < 2:
                    continue
                vals = [parsed_grid[r][col_idx]["numericValue"] for r in idxs if parsed_grid[r][col_idx]["numericValue"] is not None]
                if len(set(vals)) < 2:
                    varies_all = False
                    break
            if varies_all:
                curve_x_col = col_idx
                break

        if curve_x_col != -1:
            for col_idx in range(len(headers)):
                if col_idx in (id_col_index, curve_x_col):
                    continue
                varies = False
                for idxs in exp_row_indices.values():
                    if len(idxs) < 2:
                        continue
                    vals = [parsed_grid[r][col_idx]["numericValue"] for r in idxs if parsed_grid[r][col_idx]["numericValue"] is not None]
                    if len(set(vals)) >= 2:
                        varies = True
                        break
                if varies:
                    curve_y_cols.add(col_idx)

    has_curve_data = curve_x_col != -1 and len(curve_y_cols) > 0

    columns: List[Dict[str, Any]] = []
    for col_idx, raw_header in enumerate(headers):
        num_cnt = 0
        non_null = 0
        censored_cnt = 0
        euro_cnt = 0
        null_cnt = 0
        detected_unit = _extract_header_unit(raw_header)
        samples: List[str] = []

        for r in range(len(parsed_grid)):
            cell = parsed_grid[r][col_idx]
            if len(samples) < 4 and cell["raw"] != "":
                samples.append(cell["raw"])
            if cell["isNull"]:
                null_cnt += 1
            else:
                non_null += 1
                if cell["numericValue"] is not None:
                    num_cnt += 1
                if cell["censoredFlag"]:
                    censored_cnt += 1
                if cell["isEuroDecimal"]:
                    euro_cnt += 1
                if not detected_unit and cell["unit"]:
                    detected_unit = cell["unit"]

        if col_idx == id_col_index:
            dtype = "identifier"
        elif col_idx == curve_x_col:
            dtype = "curve_x"
        elif col_idx in curve_y_cols:
            dtype = "curve_y"
        elif non_null > 0 and num_cnt >= math.ceil(non_null * 0.5):
            dtype = "numeric"
        else:
            dtype = "text"

        fid, flabel, conf = _map_header(raw_header, dtype, project)
        columns.append(
            {
                "rawHeader": raw_header,
                "index": col_idx,
                "detectedType": dtype,
                "mappedFieldId": fid,
                "mappedFieldLabel": flabel,
                "confidence": conf,
                "detectedUnit": detected_unit,
                "censoredCount": censored_cnt,
                "euroDecimalCount": euro_cnt,
                "nullCount": null_cnt,
                "sampleValues": samples,
            }
        )

    exp_lookup: Dict[str, str] = {}
    if project:
        for exp in project.get("experiments", []):
            exp_lookup[exp["name"].strip().lower()] = exp["id"]
            exp_lookup[exp["id"].strip().lower()] = exp["id"]

    rows: List[Dict[str, Any]] = []
    curves: List[Dict[str, Any]] = []

    if has_curve_data:
        x_label = headers[curve_x_col]
        for exp_name, idxs in exp_row_indices.items():
            for y_col in sorted(curve_y_cols):
                pts = []
                for r in idxs:
                    xv = parsed_grid[r][curve_x_col]["numericValue"]
                    yv = parsed_grid[r][y_col]["numericValue"]
                    if xv is not None and yv is not None:
                        pts.append({"x": xv, "y": yv})
                curves.append(
                    {
                        "experimentName": exp_name,
                        "xLabel": x_label,
                        "yLabel": headers[y_col],
                        "points": pts,
                    }
                )
            first_idx = idxs[0]
            values: Dict[str, Optional[float]] = {}
            censored_flags: Dict[str, str] = {}
            for col in columns:
                if col["detectedType"] != "numeric":
                    continue
                fkey = col["mappedFieldId"] or col["rawHeader"]
                cell = parsed_grid[first_idx][col["index"]]
                values[fkey] = cell["numericValue"]
                if cell["censoredFlag"]:
                    censored_flags[fkey] = cell["censoredFlag"]
            rows.append(
                {
                    "rowNumber": raw_data_rows[first_idx][0],
                    "experimentName": exp_name,
                    "matchedExperimentId": exp_lookup.get(exp_name.lower()),
                    "values": values,
                    "censoredFlags": censored_flags,
                    "warnings": [],
                }
            )
        warnings.append(
            {
                "code": "CURVE_DATA_DETECTED",
                "severity": "info",
                "message": f"Extracted {len(curves)} curve series across {len(exp_row_indices)} experiment(s) ({x_label} vs {', '.join(headers[i] for i in sorted(curve_y_cols))}).",
            }
        )
    else:
        seen_names: Set[str] = set()
        for r_idx, (line_num, cells) in enumerate(raw_data_rows):
            exp_name = cells[id_col_index].strip() or f"Row-{r_idx + 1}"
            exp_key = exp_name.lower()
            values = {}
            censored_flags = {}
            row_warnings: List[str] = []

            if exp_key in seen_names:
                msg = f"Duplicate experiment row detected for '{exp_name}' (line {line_num})."
                row_warnings.append(msg)
                warnings.append({"code": "DUPLICATE_EXPERIMENT_ROW", "severity": "warning", "message": msg})
            seen_names.add(exp_key)

            for col in columns:
                if col["detectedType"] != "numeric":
                    continue
                fkey = col["mappedFieldId"] or col["rawHeader"]
                cell = parsed_grid[r_idx][col["index"]]
                values[fkey] = cell["numericValue"]
                if cell["isNull"]:
                    msg = f"Missing/NaN value for '{col['rawHeader']}' on '{exp_name}' (line {line_num})."
                    row_warnings.append(msg)
                    warnings.append({"code": "MISSING_VALUE", "severity": "warning", "message": msg})
                if cell["censoredFlag"]:
                    censored_flags[fkey] = cell["censoredFlag"]
                    row_warnings.append(f"Censored reading '{cell['censoredFlag']}' preserved on '{col['rawHeader']}'.")

            rows.append(
                {
                    "rowNumber": line_num,
                    "experimentName": exp_name,
                    "matchedExperimentId": exp_lookup.get(exp_key),
                    "values": values,
                    "censoredFlags": censored_flags,
                    "warnings": row_warnings,
                }
            )

    column_mappings = {
        col["rawHeader"]: {
            "targetField": col["mappedFieldId"],
            "type": col["detectedType"],
            "unit": col["detectedUnit"],
        }
        for col in columns
    }

    parser_spec = {
        "version": "1.0",
        "delimiter": delim_char,
        "decimalSeparator": decimal_sep,
        "preambleLinesSkipped": len(preamble_lines),
        "hasCurveData": has_curve_data,
        "columnMappings": column_mappings,
    }

    project_slug = project["id"] if project else "formulation-project"
    sdk_snippet = "\n".join(
        [
            "from pathlib import Path",
            "from uncountable_sdk import UncountableClient  # UncountablePythonSDK v0.0.217",
            "",
            "# Note: explicitly expand ~ because SDK v0.0.217 invoke_uploader passes raw path strings",
            f'export_path = Path("~/lab_exports/{project_slug}_export.csv").expanduser().resolve()',
            "",
            "client = UncountableClient.from_env()",
            "response = client.invoke_uploader(",
            f'    project_ref="{project_slug}",',
            "    file_path=str(export_path),",
            f"    delimiter={json.dumps(delim_char)},",
            f"    decimal_separator={json.dumps(decimal_sep)},",
            f"    skip_preamble_lines={len(preamble_lines)},",
            f"    curve_mode={'True' if has_curve_data else 'False'},",
            ")",
        ]
    )

    return {
        "delimiter": delim_char,
        "delimiterName": delim_name,
        "decimalSeparator": decimal_sep,
        "preambleLines": preamble_lines,
        "headerRowIndex": header_row_index,
        "singleChannelAvoided": single_channel_avoided,
        "columns": columns,
        "rows": rows,
        "curves": curves,
        "warnings": warnings,
        "parserSpec": parser_spec,
        "sdkSnippet": sdk_snippet,
    }


# =============================================================================
# 4. Gaussian Process Regressor & Bayesian Optimizer
# =============================================================================

HALTON_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]


def normal_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def normal_cdf(z: float) -> float:
    if z < -8.0:
        return 0.0
    if z > 8.0:
        return 1.0
    sign = -1.0 if z < 0.0 else 1.0
    x = abs(z) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * x)
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    erf = 1.0 - (((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t) * math.exp(-x * x)
    return 0.5 * (1.0 + sign * erf)


def compute_spec_feasibility_prob(spec: Optional[Dict[str, Any]], mean: float, std: float) -> float:
    if not spec:
        return 1.0
    s = max(std, 1e-9)
    op = spec["operator"]
    if op == ">=":
        return 1.0 - normal_cdf((spec.get("min", -math.inf) - mean) / s)
    if op == "<=":
        return normal_cdf((spec.get("max", math.inf) - mean) / s)
    p = normal_cdf((spec.get("max", math.inf) - mean) / s) - normal_cdf((spec.get("min", -math.inf) - mean) / s)
    return max(0.0, min(1.0, p))


def compute_regression_and_spc(points: Sequence[Dict[str, float]]) -> Dict[str, float]:
    n = len(points)
    if n == 0:
        return {"slope": 0.0, "intercept": 0.0, "rSquared": 0.0, "meanY": 0.0, "stdY": 0.0, "ucl3Sigma": 0.0, "lcl3Sigma": 0.0}
    mean_x = sum(p["x"] for p in points) / n
    mean_y = sum(p["y"] for p in points) / n
    if n == 1:
        return {"slope": 0.0, "intercept": mean_y, "rSquared": 0.0, "meanY": mean_y, "stdY": 0.0, "ucl3Sigma": mean_y, "lcl3Sigma": mean_y}

    ss_x = sum((p["x"] - mean_x) ** 2 for p in points)
    ss_y = sum((p["y"] - mean_y) ** 2 for p in points)
    sp_xy = sum((p["x"] - mean_x) * (p["y"] - mean_y) for p in points)
    slope = sp_xy / ss_x if ss_x > 1e-12 else 0.0
    intercept = mean_y - slope * mean_x
    ss_res = sum((p["y"] - (slope * p["x"] + intercept)) ** 2 for p in points)
    r_sq = max(0.0, min(1.0, 1.0 - ss_res / ss_y)) if ss_y > 1e-12 else 0.0
    std_y = math.sqrt(ss_y / (n - 1))
    return {
        "slope": slope,
        "intercept": intercept,
        "rSquared": r_sq,
        "meanY": mean_y,
        "stdY": std_y,
        "ucl3Sigma": mean_y + 3.0 * std_y,
        "lcl3Sigma": mean_y - 3.0 * std_y,
    }


def _rbf_kernel(a: List[float], b: List[float], length_scale: float) -> float:
    sq_dist = sum((ai - bi) * (ai - bi) for ai, bi in zip(a, b))
    return math.exp(-sq_dist / (2.0 * length_scale * length_scale))


def _cholesky(A: List[List[float]]) -> List[List[float]]:
    n = len(A)
    for jitter in (0.0, 1e-8, 1e-6, 1e-4):
        L = [[0.0] * n for _ in range(n)]
        ok = True
        for i in range(n):
            for j in range(i + 1):
                s = A[i][j] + (jitter if i == j else 0.0)
                for k in range(j):
                    s -= L[i][k] * L[j][k]
                if i == j:
                    if s <= 1e-12:
                        ok = False
                        break
                    L[i][j] = math.sqrt(s)
                else:
                    L[i][j] = s / L[j][j]
            if not ok:
                break
        if ok:
            return L
    raise RuntimeError("Cholesky decomposition failed")


def _solve_lower(L: List[List[float]], b: List[float]) -> List[float]:
    n = len(L)
    x = [0.0] * n
    for i in range(n):
        s = b[i]
        for k in range(i):
            s -= L[i][k] * x[k]
        x[i] = s / L[i][i]
    return x


def _solve_upper_from_lower(L: List[List[float]], b: List[float]) -> List[float]:
    n = len(L)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = b[i]
        for k in range(i + 1, n):
            s -= L[k][i] * x[k]
        x[i] = s / L[i][i]
    return x


def _build_single_gp(
    output_id: str,
    label: str,
    x_train_norm: List[List[float]],
    x_mean: List[float],
    x_std: List[float],
    y_raw: List[float],
    y_mean: float,
    y_std: float,
    y_norm: List[float],
    length_scale: float,
    noise_sigma: float,
) -> Dict[str, Any]:
    n = len(x_train_norm)
    K = [[0.0] * n for _ in range(n)]
    noise_var = noise_sigma * noise_sigma
    for i in range(n):
        for j in range(i + 1):
            kv = _rbf_kernel(x_train_norm[i], x_train_norm[j], length_scale) + (noise_var if i == j else 0.0)
            K[i][j] = kv
            K[j][i] = kv

    L = _cholesky(K)
    u = _solve_lower(L, y_norm)
    alpha = _solve_upper_from_lower(L, u)

    sse = 0.0
    sst = 0.0
    for i in range(n):
        ei = [0.0] * n
        ei[i] = 1.0
        li = _solve_lower(L, ei)
        k_inv_col = _solve_upper_from_lower(L, li)
        diag_inv = max(k_inv_col[i], 1e-12)
        loo_pred = y_mean + y_std * (y_norm[i] - alpha[i] / diag_inv)
        err = y_raw[i] - loo_pred
        sse += err * err
        dy = y_raw[i] - y_mean
        sst += dy * dy

    loo_rmse = math.sqrt(sse / max(1, n))
    loo_r2 = (1.0 - sse / sst) if sst > 1e-12 else 0.0

    return {
        "outputId": output_id,
        "label": label,
        "xTrainNorm": x_train_norm,
        "xMean": x_mean,
        "xStd": x_std,
        "yMean": y_mean,
        "yStd": y_std,
        "lengthScale": length_scale,
        "noiseSigma": noise_sigma,
        "cholL": L,
        "alpha": alpha,
        "looRmse": loo_rmse,
        "looR2": loo_r2,
        "trainingCount": n,
    }


def fit_gaussian_process_model(
    output_id: str,
    label: str,
    X: List[List[float]],
    y: List[float],
    fixed_length_scale: Optional[float] = None,
    fixed_noise_sigma: Optional[float] = None,
) -> Dict[str, Any]:
    n = len(X)
    d = len(X[0]) if n > 0 else 0
    x_mean = [0.0] * d
    x_std = [1.0] * d

    for j in range(d):
        s = sum(X[i][j] for i in range(n))
        x_mean[j] = s / max(1, n)
        sq = sum((X[i][j] - x_mean[j]) ** 2 for i in range(n))
        std = math.sqrt(sq / max(1, n))
        x_std[j] = std if std > 1e-6 else 1.0

    x_train_norm = [[(row[j] - x_mean[j]) / x_std[j] for j in range(d)] for row in X]
    y_mean = sum(y) / max(1, n)
    y_var = sum((v - y_mean) ** 2 for v in y) / max(1, n)
    y_std = math.sqrt(y_var) if math.sqrt(y_var) > 1e-6 else 1.0
    y_norm = [(v - y_mean) / y_std for v in y]
    noise_sigma = fixed_noise_sigma if fixed_noise_sigma is not None else 0.025

    if fixed_length_scale is not None:
        return _build_single_gp(
            output_id, label, x_train_norm, x_mean, x_std, y, y_mean, y_std, y_norm, fixed_length_scale, noise_sigma
        )

    best_model: Optional[Dict[str, Any]] = None
    for ls in (1.2, 1.8, 2.6, 3.8, 5.2):
        model = _build_single_gp(
            output_id, label, x_train_norm, x_mean, x_std, y, y_mean, y_std, y_norm, ls, noise_sigma
        )
        if best_model is None or model["looRmse"] < best_model["looRmse"] - 1e-9:
            best_model = model
    assert best_model is not None
    return best_model


def predict_gaussian_process(model: Dict[str, Any], x_raw: List[float]) -> Dict[str, float]:
    z = [(v - model["xMean"][j]) / model["xStd"][j] for j, v in enumerate(x_raw)]
    x_train = model["xTrainNorm"]
    n = len(x_train)
    k_star = [_rbf_kernel(z, x_train[i], model["lengthScale"]) for i in range(n)]
    mean_norm = sum(k_star[i] * model["alpha"][i] for i in range(n))
    v = _solve_lower(model["cholL"], k_star)
    v_dot_v = sum(vi * vi for vi in v)
    var_norm = max(1e-10, 1.0 - v_dot_v)
    return {
        "mean": model["yMean"] + model["yStd"] * mean_norm,
        "std": model["yStd"] * math.sqrt(var_norm),
    }


def _halton_value(index: int, base: int) -> float:
    f = 1.0
    r = 0.0
    i = index
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def _project_box_simplex(
    raw: List[float], lower: List[float], upper: List[float], target_sum: float = 100.0
) -> List[float]:
    n = len(raw)
    x = [max(lower[i], min(upper[i], raw[i])) for i in range(n)]
    for _ in range(30):
        deficit = target_sum - sum(x)
        if abs(deficit) < 1e-9:
            break
        free = [
            i
            for i in range(n)
            if (deficit > 0 and x[i] < upper[i] - 1e-9) or (deficit < 0 and x[i] > lower[i] + 1e-9)
        ]
        if not free:
            break
        delta = deficit / len(free)
        for idx in free:
            x[idx] = max(lower[idx], min(upper[idx], x[idx] + delta))

    rounded = [round_n(v, 2) for v in x]
    rounded_sum = round_n(sum(rounded), 2)
    residual = round_n(target_sum - rounded_sum, 2)
    if abs(residual) > 1e-9:
        adjust_idx = -1
        best_room = -1.0
        for i in range(n):
            cand = round_n(rounded[i] + residual, 2)
            if cand >= lower[i] - 1e-9 and cand <= upper[i] + 1e-9:
                room = min(cand - lower[i], upper[i] - cand)
                if room > best_room:
                    best_room = room
                    adjust_idx = i
        if adjust_idx != -1:
            rounded[adjust_idx] = round_n(rounded[adjust_idx] + residual, 2)
    return rounded


def _l1_dist(a: Dict[str, float], b: Dict[str, float], keys: List[str]) -> float:
    return sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def _compute_ei(output_def: Dict[str, Any], mean: float, std: float, best_obs: float) -> float:
    s = max(std, 1e-9)
    if output_def.get("higherIsBetter") is True:
        imp = mean - best_obs
        z = imp / s
        return max(0.0, imp * normal_cdf(z) + s * normal_pdf(z))
    if output_def.get("higherIsBetter") is False:
        imp = best_obs - mean
        z = imp / s
        return max(0.0, imp * normal_cdf(z) + s * normal_pdf(z))
    target = output_def.get("targetCenter", best_obs)
    imp = abs(best_obs - target) - abs(mean - target)
    z = imp / s
    return max(0.0, imp * normal_cdf(z) + s * normal_pdf(z))


def _extract_feature_vec(
    project: Dict[str, Any], ingredients: Dict[str, Any], process_params: Dict[str, Any]
) -> List[float]:
    vec = [float(ingredients.get(ing["id"]) or 0.0) for ing in project["ingredients"]]
    for pp in project["processParams"]:
        vec.append(float(process_params.get(pp["id"], pp["defaultValue"])))
    return vec


def simulate_lab_measurements(
    project: Dict[str, Any], ingredients: Dict[str, float], process_params: Dict[str, float]
) -> Dict[str, float]:
    pid = project["id"]
    if pid == "pcr30-film":
        lldpe = float(ingredients.get("lldpe_c6", 0.0))
        pcr = float(ingredients.get("pcr_pe", 0.0))
        ldpe = float(ingredients.get("ldpe", 0.0))
        slip = float(ingredients.get("slip_mb", 0.0))
        ao = float(ingredients.get("ao_mb", 0.0))
        melt_temp = float(process_params.get("melt_temp", 215.0))
        pcr_ex = max(0.0, pcr - 36.0)
        dart = (
            40.0
            + 3.05 * lldpe
            + 0.72 * pcr
            + 1.45 * ldpe
            + 11.0 * ao
            - 4.2 * slip
            - 0.055 * (melt_temp - 210.0) ** 2
            - 0.045 * pcr_ex ** 2
        )
        mfi = 0.42 + 0.0042 * lldpe + 0.0085 * pcr + 0.0135 * ldpe - 0.02 * ao + 0.009 * (melt_temp - 210.0)
        haze = 4.2 + 0.04 * lldpe + 0.165 * pcr + 0.06 * ldpe + 0.45 * slip + 0.02 * abs(melt_temp - 212.0)
        return {"dart_impact": round_n(dart, 2), "mfi": round_n(mfi, 3), "haze": round_n(haze, 2)}

    if pid == "ht-grease":
        g3 = float(ingredients.get("group3_oil", 0.0))
        pao = float(ingredients.get("pao6", 0.0))
        ester = float(ingredients.get("synth_ester", 0.0))
        soap = float(ingredients.get("li_12hsa", 0.0))
        acid = float(ingredients.get("complexing_acid", 0.0))
        ao = float(ingredients.get("ao_pack", 0.0))
        cook = float(process_params.get("cook_temp", 210.0))
        dp = 212.0 + 2.4 * soap + 9.2 * acid + 0.25 * pao + 0.4 * ester - 0.08 * (cook - 212.0) ** 2
        pen = 378.0 - 6.4 * soap - 4.2 * acid + 0.12 * g3 - 0.08 * pao - 0.15 * (cook - 210.0)
        ox = 155.0 + 3.4 * pao + 5.8 * ester + 72.0 * ao - 0.12 * (cook - 210.0) ** 2
        return {"dropping_point": round_n(dp, 2), "worked_pen": round_n(pen, 2), "oxidation_h": round_n(ox, 2)}

    if pid == "low-voc-coating":
        acrylic = float(ingredients.get("acrylic_emulsion", 0.0))
        tio2 = float(ingredients.get("tio2_rutile", 0.0))
        caco3 = float(ingredients.get("caco3_extender", 0.0))
        coal = float(ingredients.get("coalescent", 0.0))
        disp = float(ingredients.get("dispersant", 0.0))
        rpm = float(process_params.get("grind_rpm", 1800.0))
        shortfall = max(0.0, 20.0 - tio2)
        cr = 86.2 + 0.42 * tio2 + 0.08 * caco3 + 0.35 * disp + 0.0012 * (rpm - 1500.0) - 0.02 * shortfall ** 2
        scrub = 420.0 + 22.5 * acrylic + 115.0 * coal - 10.5 * caco3 + 38.0 * disp + 0.04 * (rpm - 1600.0)
        return {"contrast_ratio": round_n(cr, 2), "scrub_cycles": round_n(scrub, 2)}

    results: Dict[str, float] = {}
    feat = _extract_feature_vec(project, ingredients, process_params)
    for out in project["outputs"]:
        X, y = [], []
        for exp in project["experiments"]:
            v = exp["outputs"].get(out["id"])
            if v is not None:
                X.append(_extract_feature_vec(project, exp["ingredients"], exp["processParams"]))
                y.append(float(v))
        if len(X) >= 2:
            gp = fit_gaussian_process_model(out["id"], out["label"], X, y)
            results[out["id"]] = round_n(predict_gaussian_process(gp, feat)["mean"], 3)
        else:
            results[out["id"]] = y[0] if y else 0.0
    return results


def run_bayesian_suggest(
    project: Dict[str, Any], options: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    opts = options or {}
    primary_out = next(
        (o for o in project["outputs"] if o["id"] == opts.get("primaryOutputId")),
        project["outputs"][0],
    )
    primary_out_id = primary_out["id"]
    seed = int(opts.get("seed", 42))
    total_candidates = int(opts.get("numCandidates", 240))

    trained_models: Dict[str, Dict[str, Any]] = {}
    metrics: List[Dict[str, Any]] = []
    for out in project["outputs"]:
        X, y = [], []
        for exp in project["experiments"]:
            val = exp["outputs"].get(out["id"])
            if val is not None:
                X.append(_extract_feature_vec(project, exp["ingredients"], exp["processParams"]))
                y.append(float(val))
        if len(X) >= 2:
            model = fit_gaussian_process_model(
                out["id"], out["label"], X, y, opts.get("lengthScale"), opts.get("noiseSigma")
            )
            trained_models[out["id"]] = model
            metrics.append(
                {
                    "outputId": out["id"],
                    "label": out["label"],
                    "trainingCount": model["trainingCount"],
                    "looRmse": round_n(model["looRmse"], 4),
                    "looR2": round_n(model["looR2"], 4),
                    "lengthScale": model["lengthScale"],
                    "noiseSigma": model["noiseSigma"],
                }
            )

    spec_by_key = {s["key"]: s for s in project["specs"]}

    def is_better(a: float, b: float) -> bool:
        if primary_out.get("higherIsBetter") is True:
            return a > b
        if primary_out.get("higherIsBetter") is False:
            return a < b
        center = float(primary_out.get("targetCenter", 0.0))
        return abs(a - center) < abs(b - center)

    best_obs_val: Optional[float] = None
    best_obs_id: Optional[str] = None
    best_all_val: Optional[float] = None
    best_all_id: Optional[str] = None

    for exp in project["experiments"]:
        val = exp["outputs"].get(primary_out_id)
        if val is None:
            continue
        fval = float(val)
        if best_obs_val is None or is_better(fval, best_obs_val):
            best_obs_val = fval
            best_obs_id = exp["id"]

        calc_res = evaluate_project_calculations(project, exp)
        all_pass = True
        for spec in project["specs"]:
            actual = calc_res[spec["key"]]["value"] if spec["source"] == "calculation" else exp["outputs"].get(spec["key"])
            if evaluate_spec_status(spec, actual) != "pass":
                all_pass = False
                break
        if all_pass and (best_all_val is None or is_better(fval, best_all_val)):
            best_all_val = fval
            best_all_id = exp["id"]

    ei_ref_best = best_all_val if best_all_val is not None else (best_obs_val if best_obs_val is not None else 0.0)
    reported_best_val = best_all_val if best_all_val is not None else best_obs_val
    reported_best_id = best_all_id if best_all_id is not None else best_obs_id

    ing_ids = [i["id"] for i in project["ingredients"]]
    lower = [float(i["minWt"]) for i in project["ingredients"]]
    upper = [float(i["maxWt"]) for i in project["ingredients"]]
    num_ing = len(ing_ids)
    num_proc = len(project["processParams"])

    candidate_points: List[Tuple[Dict[str, float], Dict[str, float]]] = []
    global_count = max(40, total_candidates - 40)
    for k in range(global_count):
        idx = seed + k + 1
        raw_ing = [lower[j] + _halton_value(idx, HALTON_PRIMES[j % len(HALTON_PRIMES)]) * (upper[j] - lower[j]) for j in range(num_ing)]
        simplex_ing = _project_box_simplex(raw_ing, lower, upper, 100.0)
        ing_map = {ing_ids[j]: simplex_ing[j] for j in range(num_ing)}
        proc_map: Dict[str, float] = {}
        for p in range(num_proc):
            pp = project["processParams"][p]
            h = _halton_value(idx, HALTON_PRIMES[(num_ing + p) % len(HALTON_PRIMES)])
            proc_map[pp["id"]] = round_n(float(pp["min"]) + h * (float(pp["max"]) - float(pp["min"])), 1)
        candidate_points.append((ing_map, proc_map))

    # Local Halton perturbations around top 2 observed experiments
    from functools import cmp_to_key

    valid_exps = [e for e in project["experiments"] if e["outputs"].get(primary_out_id) is not None]
    ranked_exps = sorted(
        valid_exps,
        key=cmp_to_key(lambda a, b: -1 if is_better(float(a["outputs"][primary_out_id]), float(b["outputs"][primary_out_id])) else 1),
    )[:2]

    for e_idx, anchor in enumerate(ranked_exps):
        for k in range(20):
            idx = seed + 500 + e_idx * 50 + k + 1
            raw_ing = []
            for j in range(num_ing):
                h = _halton_value(idx, HALTON_PRIMES[j % len(HALTON_PRIMES)])
                span = min(8.0, (upper[j] - lower[j]) * 0.25)
                base = float(anchor["ingredients"].get(ing_ids[j]) if anchor["ingredients"].get(ing_ids[j]) is not None else lower[j])
                raw_ing.append(base + (h - 0.5) * 2.0 * span)
            simplex_ing = _project_box_simplex(raw_ing, lower, upper, 100.0)
            ing_map = {ing_ids[j]: simplex_ing[j] for j in range(num_ing)}
            proc_map = {}
            for p in range(num_proc):
                pp = project["processParams"][p]
                h = _halton_value(idx, HALTON_PRIMES[(num_ing + p) % len(HALTON_PRIMES)])
                base_p = float(anchor["processParams"].get(pp["id"], pp["defaultValue"]))
                span_p = (float(pp["max"]) - float(pp["min"])) * 0.2
                val = max(float(pp["min"]), min(float(pp["max"]), base_p + (h - 0.5) * 2.0 * span_p))
                proc_map[pp["id"]] = round_n(val, 1)
            candidate_points.append((ing_map, proc_map))

    train_ings = [{iid: float(e["ingredients"].get(iid) or 0.0) for iid in ing_ids} for e in project["experiments"]]
    scored: List[Dict[str, Any]] = []

    for ing_map, proc_map in candidate_points:
        calc_res = evaluate_project_calculations(project, ing_map, proc_map)
        calculations = {k: (round_n(v["value"], 4) if v["value"] is not None else None) for k, v in calc_res.items()}

        meets_calc = True
        for spec in project["specs"]:
            if spec["source"] != "calculation":
                continue
            if evaluate_spec_status(spec, calculations.get(spec["key"])) != "pass":
                meets_calc = False
                break

        feat = _extract_feature_vec(project, ing_map, proc_map)
        predictions: Dict[str, Dict[str, Any]] = {}
        joint_prob = 1.0 if meets_calc else 0.05
        rel_unc_sum = 0.0
        rel_unc_cnt = 0

        for out in project["outputs"]:
            model = trained_models.get(out["id"])
            if not model:
                continue
            pred = predict_gaussian_process(model, feat)
            spec = spec_by_key.get(out["id"])
            prob = compute_spec_feasibility_prob(spec, pred["mean"], pred["std"])
            predictions[out["id"]] = {
                "outputId": out["id"],
                "mean": round_n(pred["mean"], 4),
                "std": round_n(pred["std"], 4),
                "specProb": round_n(prob, 4),
            }
            if spec:
                joint_prob *= prob
            rel_unc_sum += pred["std"] / max(model["yStd"], 1e-6)
            rel_unc_cnt += 1

        p_pred = predictions.get(primary_out_id)
        ei = _compute_ei(primary_out, p_pred["mean"], p_pred["std"], ei_ref_best) if p_pred else 0.0
        min_dist = min((_l1_dist(ing_map, t_ing, ing_ids) for t_ing in train_ings), default=math.inf)

        scored.append(
            {
                "ingredients": ing_map,
                "processParams": proc_map,
                "calculations": calculations,
                "predictions": predictions,
                "jointFeasibilityProb": round_n(joint_prob, 4),
                "expectedImprovement": round_n(ei, 4),
                "relUncertainty": rel_unc_sum / rel_unc_cnt if rel_unc_cnt > 0 else 0.0,
                "minTrainDist": min_dist,
                "meetsCalcSpecs": meets_calc,
            }
        )

    max_ei = max([1e-6] + [c["expectedImprovement"] for c in scored])
    max_unc = max([1e-6] + [c["relUncertainty"] for c in scored])

    exploit_rank = sorted(
        [
            (
                (1.5 if c["meetsCalcSpecs"] else 0.0)
                + c["jointFeasibilityProb"] * (0.65 + 0.35 * (c["expectedImprovement"] / max_ei))
                + 0.15 * (c["expectedImprovement"] / max_ei),
                idx,
                c,
            )
            for idx, c in enumerate(scored)
        ],
        key=lambda t: (-t[0], t[1]),
    )

    selected: List[Tuple[Dict[str, Any], str, float]] = []
    for score, _, cand in exploit_rank:
        if len(selected) >= 2:
            break
        if cand["minTrainDist"] < 0.8:
            continue
        if any(_l1_dist(s[0]["ingredients"], cand["ingredients"], ing_ids) < 3.5 for s in selected):
            continue
        selected.append((cand, "exploitation", score))

    for score, _, cand in exploit_rank:
        if len(selected) >= 2:
            break
        if not any(_l1_dist(s[0]["ingredients"], cand["ingredients"], ing_ids) < 0.5 for s in selected):
            selected.append((cand, "exploitation", score))

    explore_rank = sorted(
        [
            (
                (0.6 if c["meetsCalcSpecs"] else 0.0)
                + (c["relUncertainty"] / max_unc) * (0.45 + 0.55 * c["jointFeasibilityProb"])
                + min(1.0, c["minTrainDist"] / 25.0) * 0.25,
                idx,
                c,
            )
            for idx, c in enumerate(scored)
        ],
        key=lambda t: (-t[0], t[1]),
    )

    for score, _, cand in explore_rank:
        if len(selected) >= 4:
            break
        if any(_l1_dist(s[0]["ingredients"], cand["ingredients"], ing_ids) < 7.0 for s in selected):
            continue
        selected.append((cand, "exploration", score))

    for score, _, cand in explore_rank:
        if len(selected) >= 4:
            break
        if not any(_l1_dist(s[0]["ingredients"], cand["ingredients"], ing_ids) < 1.0 for s in selected):
            selected.append((cand, "exploration", score))

    suggestions: List[Dict[str, Any]] = []
    for idx, (cand, strategy, score) in enumerate(selected):
        label = f"S-{idx + 1}"
        p_pred = cand["predictions"].get(primary_out_id)
        prob_pct = js_round_int(cand["jointFeasibilityProb"] * 100.0)
        mean_str = f"{p_pred['mean']:.1f}" if p_pred else "—"
        std_str = f"{p_pred['std']:.1f}" if p_pred else "—"
        std2_str = f"{p_pred['std']:.2f}" if p_pred else "—"
        if strategy == "exploitation":
            rationale = f"High-confidence exploitation candidate: {prob_pct}% joint spec feasibility with predicted {primary_out['label']} {mean_str} ± {std_str} {primary_out['unit']} (EI {cand['expectedImprovement']:.3f})."
        else:
            rationale = f"High-uncertainty exploration candidate (L1 distance {cand['minTrainDist']:.1f} wt% from prior runs): reduces GP variance (σ={std2_str} {primary_out['unit']}) while retaining {prob_pct}% spec feasibility."

        suggestions.append(
            {
                "id": f"sug-{project['id']}-{idx + 1}",
                "label": label,
                "strategy": strategy,
                "ingredients": cand["ingredients"],
                "processParams": cand["processParams"],
                "calculations": cand["calculations"],
                "predictions": cand["predictions"],
                "jointFeasibilityProb": cand["jointFeasibilityProb"],
                "expectedImprovement": cand["expectedImprovement"],
                "acquisitionScore": round_n(score, 4),
                "meetsCalcSpecs": cand["meetsCalcSpecs"],
                "rationale": rationale,
            }
        )

    return {
        "projectId": project["id"],
        "primaryOutputId": primary_out_id,
        "models": metrics,
        "suggestions": suggestions,
        "bestObservedValue": reported_best_val,
        "bestObservedExpId": reported_best_id,
    }


# =============================================================================
# 5. Structured Query Planner & SDK v0.0.217 Budget Validator
# =============================================================================

MAX_FILTER_VALUES = 50
MAX_TOTAL_FILTER_VALUES = 100
MAX_FILTER_WIDTH = 10
CURSOR_FILTER_VALUE_COUNT = 1
CURSOR_FILTER_WIDTH = 1
MAX_SPLIT_REQUESTS = 100


def compute_column_width(col: Dict[str, Any]) -> int:
    kind = col["kind"]
    if kind == "direct":
        return 1
    if kind == "transitive":
        return compute_column_width(col["via"]) + compute_column_width(col["target"]) + 1
    return compute_column_width(col["source"])


def validate_sdk_query_budget(filters: List[Dict[str, Any]]) -> Dict[str, Any]:
    scalar_count = 0
    includes_sizes: List[int] = []
    filter_width = 0
    errors: List[str] = []
    warnings: List[str] = []

    for f in filters:
        filter_width += compute_column_width(f["column"])
        op = f["operator"]
        val = f["value"]
        if op == "includes":
            includes_sizes.append(len(val) if isinstance(val, list) else 1)
        elif op == "datetime_range":
            scalar_count += len(val) if isinstance(val, list) else 2
        else:
            scalar_count += 1

    total_value_count = scalar_count + sum(includes_sizes)
    total_with_cursor = total_value_count + CURSOR_FILTER_VALUE_COUNT
    width_with_cursor = filter_width + CURSOR_FILTER_WIDTH

    exceeds_per_filter = any(sz > MAX_FILTER_VALUES for sz in includes_sizes)
    exceeds_total = total_with_cursor > MAX_TOTAL_FILTER_VALUES
    exceeds_width = width_with_cursor > MAX_FILTER_WIDTH

    if exceeds_width:
        errors.append(
            f"Filter width {filter_width} (+{CURSOR_FILTER_WIDTH} cursor = {width_with_cursor}) exceeds SDK _MAX_FILTER_WIDTH ({MAX_FILTER_WIDTH})."
        )
    if exceeds_per_filter:
        worst = max(includes_sizes)
        errors.append(
            f"An 'includes' filter contains {worst} values, exceeding _MAX_FILTER_VALUES ({MAX_FILTER_VALUES}) for single fetch_page()."
        )
    if exceeds_total:
        errors.append(
            f"Total filter values {total_value_count} (+{CURSOR_FILTER_VALUE_COUNT} cursor = {total_with_cursor}) exceeds _MAX_TOTAL_FILTER_VALUES ({MAX_TOTAL_FILTER_VALUES}) for single fetch_page()."
        )

    fetch_page_allowed = not exceeds_per_filter and not exceeds_total and not exceeds_width

    split_request_count = 1
    chunk_size: Optional[int] = None
    all_allowed = not exceeds_width

    if not includes_sizes:
        if exceeds_total:
            all_allowed = False
    else:
        remaining = MAX_TOTAL_FILTER_VALUES - (scalar_count + CURSOR_FILTER_VALUE_COUNT)
        if remaining < len(includes_sizes):
            all_allowed = False
            errors.append(
                f"Scalar filter values ({scalar_count}) + cursor ({CURSOR_FILTER_VALUE_COUNT}) leave insufficient budget ({remaining}) to split {len(includes_sizes)} includes filter(s)."
            )
        else:
            cap_per = min(MAX_FILTER_VALUES, remaining // len(includes_sizes))
            if exceeds_per_filter or exceeds_total:
                chunk_size = cap_per
                product = 1
                for sz in includes_sizes:
                    product *= max(1, math.ceil(sz / cap_per))
                split_request_count = product
                if split_request_count > MAX_SPLIT_REQUESTS:
                    all_allowed = False
                    errors.append(
                        f"Cartesian split of includes filters requires {split_request_count} requests, exceeding _MAX_SPLIT_REQUESTS ({MAX_SPLIT_REQUESTS}) guard."
                    )
                elif all_allowed:
                    warnings.append(
                        f"fetch_page() rejected; QueryBuilder.all() will automatically split into {split_request_count} sequential requests (chunk size <= {cap_per})."
                    )

    if filter_width == MAX_FILTER_WIDTH - 1 and not exceeds_width:
        warnings.append(
            f"Filter width {filter_width} (+1 cursor = {width_with_cursor}) is right at the _MAX_FILTER_WIDTH ({MAX_FILTER_WIDTH}) ceiling."
        )

    return {
        "maxFilterValues": MAX_FILTER_VALUES,
        "maxTotalFilterValues": MAX_TOTAL_FILTER_VALUES,
        "maxFilterWidth": MAX_FILTER_WIDTH,
        "maxSplitRequests": MAX_SPLIT_REQUESTS,
        "scalarValueCount": scalar_count,
        "includesSizes": includes_sizes,
        "totalValueCount": total_value_count,
        "totalValueCountWithCursor": total_with_cursor,
        "filterWidth": filter_width,
        "filterWidthWithCursor": width_with_cursor,
        "exceedsPerFilterCap": exceeds_per_filter,
        "exceedsTotalValueCap": exceeds_total,
        "exceedsWidthCap": exceeds_width,
        "fetchPageAllowed": fetch_page_allowed,
        "allAllowed": all_allowed,
        "splitRequestCount": split_request_count,
        "chunkSize": chunk_size,
        "errors": errors,
        "warnings": warnings,
    }


METRIC_PATTERNS = [
    ("pcr_pct", "calculation", "Bio/recycled content", r"(?:pcr|recycled\s*content|pcr_pct)"),
    ("cost_per_kg", "calculation", "Raw material cost", r"(?:cost_per_kg|raw\s*material\s*cost|cost)"),
    ("density", "calculation", "Composite density", r"(?:density)"),
    ("dart_impact", "output", "Dart impact", r"(?:dart_impact|dart\s*impact|dart)"),
    ("mfi", "output", "Melt flow index", r"(?:melt\s*flow\s*index|melt\s*flow|mfi)"),
    ("haze", "output", "Haze", r"(?:haze)"),
    ("dropping_point", "output", "Dropping point", r"(?:dropping_point|dropping\s*point)"),
    ("worked_pen", "output", "Worked penetration", r"(?:worked_pen|worked\s*penetration|penetration)"),
    ("oxidation_h", "output", "Oxidation stability", r"(?:oxidation_h|oxidation|rpvot)"),
    ("voc_g_l", "calculation", "Calculated VOC", r"(?:voc_g_l|voc)"),
    ("contrast_ratio", "output", "Contrast ratio", r"(?:contrast_ratio|contrast\s*ratio|opacity)"),
    ("scrub_cycles", "output", "Scrub resistance", r"(?:scrub_cycles|scrub)"),
]


def _map_sym_op(sym: str) -> str:
    s = sym.strip().lower()
    if s in (">=", "at least", "min"):
        return "gte"
    if s in ("<=", "at most", "max", "under", "below"):
        return "lte"
    if s in (">", "above", "over", "greater than"):
        return "gt"
    if s in ("<", "less than"):
        return "lt"
    return "eq"


def parse_natural_language_query(nl: str, project: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    filters: List[Dict[str, Any]] = []
    text = nl.strip()
    if not text:
        return filters

    allowed_refs: Set[str] = set()
    if project:
        for c in project.get("calculations", []):
            allowed_refs.add(c["id"])
        for o in project.get("outputs", []):
            allowed_refs.add(o["id"])
        for p in project.get("processParams", []):
            allowed_refs.add(p["id"])

    idx = 1
    for ref_name, entity_type, label, frag in METRIC_PATTERNS:
        if project and ref_name not in allowed_refs:
            continue
        rm = re.search(
            rf"\b{frag}\b\s*(?:between\s+|range\s+|is\s+)?\$?(-?\d+(?:\.\d+)?)\s*(?:to|and|-)\s*\$?(-?\d+(?:\.\d+)?)",
            text,
            re.IGNORECASE,
        )
        if rm:
            lo, hi = float(rm.group(1)), float(rm.group(2))
            filters.append(
                {
                    "id": f"f-{idx}",
                    "label": f"{label} >= {lo}",
                    "column": {"kind": "direct", "entityType": entity_type, "refName": ref_name},
                    "operator": "gte",
                    "value": lo,
                }
            )
            idx += 1
            filters.append(
                {
                    "id": f"f-{idx}",
                    "label": f"{label} <= {hi}",
                    "column": {"kind": "direct", "entityType": entity_type, "refName": ref_name},
                    "operator": "lte",
                    "value": hi,
                }
            )
            idx += 1
            continue

        cm = re.search(
            rf"\b{frag}\b\s*(>=|<=|>|<|==|=|at\s+least|at\s+most|under|below|above|over|greater\s+than|less\s+than)\s*\$?(-?\d+(?:\.\d+)?)",
            text,
            re.IGNORECASE,
        )
        if cm:
            op = _map_sym_op(cm.group(1))
            val = float(cm.group(2))
            filters.append(
                {
                    "id": f"f-{idx}",
                    "label": f"{label} {op} {val}",
                    "column": {"kind": "direct", "entityType": entity_type, "refName": ref_name},
                    "operator": op,
                    "value": val,
                }
            )
            idx += 1

    sm_in = re.search(r"\bstage\s+in\s*\(([^)]+)\)", text, re.IGNORECASE)
    if sm_in:
        vals = [s.strip().strip("'\"") for s in sm_in.group(1).split(",") if s.strip().strip("'\"")]
        if vals:
            filters.append(
                {
                    "id": f"f-{idx}",
                    "label": f"Stage in ({', '.join(vals)})",
                    "column": {"kind": "direct", "entityType": "experiment", "refName": "stage"},
                    "operator": "includes",
                    "value": vals,
                }
            )
            idx += 1
    else:
        sm_eq = re.search(r"\bstage\s*(?:=|is)\s*['\"]?(Baseline|DOE|Suggested|Imported|Validated)['\"]?", text, re.IGNORECASE)
        if sm_eq:
            filters.append(
                {
                    "id": f"f-{idx}",
                    "label": f"Stage = {sm_eq.group(1)}",
                    "column": {"kind": "direct", "entityType": "experiment", "refName": "stage"},
                    "operator": "eq",
                    "value": sm_eq.group(1),
                }
            )
            idx += 1

    dm_range = re.search(r"\bfrom\s+(\d{4}(?:-\d{2}-\d{2})?)\s+to\s+(\d{4}(?:-\d{2}-\d{2})?)", text, re.IGNORECASE)
    if dm_range:
        start = f"{dm_range.group(1)}-01-01" if len(dm_range.group(1)) == 4 else dm_range.group(1)
        end = f"{dm_range.group(2)}-12-31" if len(dm_range.group(2)) == 4 else dm_range.group(2)
        filters.append(
            {
                "id": f"f-{idx}",
                "label": f"Created {start}..{end}",
                "column": {"kind": "direct", "entityType": "experiment", "refName": "created_at"},
                "operator": "datetime_range",
                "value": [start, end],
            }
        )
        idx += 1
    else:
        dm_since = re.search(r"\b(?:since|after)\s+(\d{4}(?:-\d{2}-\d{2})?)", text, re.IGNORECASE)
        if dm_since:
            start = f"{dm_since.group(1)}-01-01" if len(dm_since.group(1)) == 4 else dm_since.group(1)
            filters.append(
                {
                    "id": f"f-{idx}",
                    "label": f"Created >= {start}",
                    "column": {"kind": "direct", "entityType": "experiment", "refName": "created_at"},
                    "operator": "gte",
                    "value": start,
                }
            )
            idx += 1

    sup_m = re.search(
        r"\bsupplier\s*(?:=|is|:)?\s*['\"]?([A-Za-z0-9][A-Za-z0-9 _-]{1,24}?)['\"]?(?:\s+(?:and|with|where|,|$))",
        f"{text} ",
        re.IGNORECASE,
    )
    if sup_m:
        supplier = sup_m.group(1).strip()
        filters.append(
            {
                "id": f"f-{idx}",
                "label": f"Ingredient Lot -> Supplier = {supplier}",
                "column": {
                    "kind": "transitive",
                    "via": {"kind": "direct", "entityType": "experiment", "refName": "ingredient_lot_id"},
                    "target": {"kind": "direct", "entityType": "ingredient_lot", "refName": "supplier"},
                },
                "operator": "eq",
                "value": supplier,
            }
        )
        idx += 1

    return filters


def _col_sql_expr(col: Dict[str, Any]) -> str:
    kind = col["kind"]
    if kind == "direct":
        et = col["entityType"]
        ref = col["refName"]
        if et == "experiment":
            return f"e.{ref}"
        if et == "calculation":
            return f"(e.calculations->>'{ref}')::numeric"
        if et == "output":
            return f"(e.outputs->>'{ref}')::numeric"
        return f"e.{ref}"
    if kind == "transitive":
        t_ref = col["target"]["refName"] if col["target"]["kind"] == "direct" else "ref_val"
        return f"l.{t_ref}"
    return _col_sql_expr(col["source"])


def _col_py_expr(col: Dict[str, Any]) -> str:
    kind = col["kind"]
    if kind == "direct":
        return f'Column.direct("{col["entityType"]}", "{col["refName"]}")'
    if kind == "transitive":
        return f"Column.transitive(via={_col_py_expr(col['via'])}, target={_col_py_expr(col['target'])})"
    return f"Column.id_resolving({_col_py_expr(col['source'])})"


def _compile_sql(project_id: str, filters: List[Dict[str, Any]]) -> Tuple[str, List[Any], List[str]]:
    params: List[Any] = [project_id]
    where = ["e.project_id = $1"]
    plan = ["Index Scan on idx_experiments_project_created_at (project_id, created_at DESC)"]
    needs_lot = False
    uses_calc = False
    uses_out = False

    for f in filters:
        col = f["column"]
        if col["kind"] == "transitive":
            needs_lot = True
        if col["kind"] == "direct" and col["entityType"] == "calculation":
            uses_calc = True
        if col["kind"] == "direct" and col["entityType"] == "output":
            uses_out = True
        col_sql = _col_sql_expr(col)
        op = f["operator"]
        val = f["value"]
        if op == "includes":
            vals = [str(v) for v in val] if isinstance(val, list) else [str(val)]
            params.append(vals)
            where.append(f"{col_sql} = ANY(${len(params)})")
        elif op == "datetime_range":
            pair = val if isinstance(val, list) else [str(val), str(val)]
            params.append(str(pair[0]))
            p1 = len(params)
            params.append(str(pair[1]))
            p2 = len(params)
            where.append(f"{col_sql} BETWEEN ${p1} AND ${p2}")
        else:
            sql_op = {"eq": "=", "gte": ">=", "lte": "<=", "gt": ">", "lt": "<"}[op]
            params.append(val)
            where.append(f"{col_sql} {sql_op} ${len(params)}")

    if uses_calc:
        plan.append("GIN Expression Index on idx_experiments_calcs_gin (calculations)")
    if uses_out:
        plan.append("Bitmap Index Scan on idx_experiment_outputs_key_num (project_id, output_key, numeric_value)")
    if needs_lot:
        plan.append("Nested Loop Semi Join on idx_ingredient_lots_supplier (lot_id, supplier)")
    plan.append("Keyset Cursor Pagination on (created_at DESC, id ASC) [+1 width, +1 value budget]")

    join_clause = (
        "\n  JOIN experiment_ingredients ei ON ei.experiment_id = e.id\n  JOIN ingredient_lots l ON l.id = ei.ingredient_lot_id"
        if needs_lot
        else ""
    )
    sql = "\n".join(
        [
            "SELECT DISTINCT e.id, e.name, e.stage, e.created_at",
            f"FROM experiments e{join_clause}",
            f"WHERE {chr(10).join(['  AND ' + w if i > 0 else w for i, w in enumerate(where)])}",
            "ORDER BY e.created_at DESC, e.id ASC",
            "LIMIT 100;",
        ]
    )
    return sql, params, plan


def _exp_matches_filter(
    project: Dict[str, Any], exp: Dict[str, Any], calcs: Dict[str, Optional[float]], flt: Dict[str, Any]
) -> bool:
    col = flt["column"]
    if col["kind"] == "transitive":
        target_sup = str(flt["value"]).lower()
        for ing in project["ingredients"]:
            if float(exp["ingredients"].get(ing["id"]) or 0.0) > 0.0 and target_sup in ing["supplier"].lower():
                return True
        return False

    base_col = col["source"] if col["kind"] == "id_resolving" else col
    if base_col["kind"] != "direct":
        return True

    et = base_col["entityType"]
    ref = base_col["refName"]
    actual: Any = None
    if et == "calculation":
        actual = calcs.get(ref)
    elif et == "output":
        actual = exp["outputs"].get(ref)
    elif ref == "stage":
        actual = exp["stage"]
    elif ref == "created_at":
        actual = exp["createdAt"]
    elif ref == "name":
        actual = exp["name"]
    elif ref == "id":
        actual = exp["id"]
    elif ref == "created_by":
        actual = exp["createdBy"]

    if actual is None:
        return False

    op = flt["operator"]
    val = flt["value"]
    if op == "includes":
        allowed = [str(v).lower() for v in (val if isinstance(val, list) else [val])]
        return str(actual).lower() in allowed
    if op == "datetime_range":
        pair = val if isinstance(val, list) else [str(val), str(val)]
        return str(pair[0]) <= str(actual) <= str(pair[1])
    if isinstance(actual, (int, float)) and isinstance(val, (int, float)):
        a, b = float(actual), float(val)
        if op == "eq":
            return abs(a - b) < 1e-9
        if op == "gte":
            return a >= b - 1e-9
        if op == "lte":
            return a <= b + 1e-9
        if op == "gt":
            return a > b + 1e-9
        if op == "lt":
            return a < b - 1e-9
        return False

    a_str, v_str = str(actual).lower(), str(val).lower()
    if op == "eq":
        return a_str == v_str
    if op == "gte":
        return a_str >= v_str
    if op == "lte":
        return a_str <= v_str
    if op == "gt":
        return a_str > v_str
    if op == "lt":
        return a_str < v_str
    return False


def rank_objective_search(
    project: Dict[str, Any], experiments_or_filters: Optional[List[Dict[str, Any]]] = None
) -> List[Dict[str, Any]]:
    target_exps = project["experiments"]
    if experiments_or_filters:
        if "ingredients" in experiments_or_filters[0]:
            target_exps = experiments_or_filters
        else:
            filters = experiments_or_filters
            filtered = []
            for exp in project["experiments"]:
                ce = evaluate_project_calculations(project, exp)
                cvals = {k: v["value"] for k, v in ce.items()}
                if all(_exp_matches_filter(project, exp, cvals, f) for f in filters):
                    filtered.append(exp)
            target_exps = filtered

    scored_rows: List[Tuple[Dict[str, Any], float]] = []
    for exp in target_exps:
        ce = evaluate_project_calculations(project, exp)
        total_miss = 0.0
        total_margin = 0.0
        missed_cnt = 0
        untested_cnt = 0
        checks: List[Dict[str, Any]] = []

        for spec in project["specs"]:
            actual = ce[spec["key"]]["value"] if spec["source"] == "calculation" else exp["outputs"].get(spec["key"])
            status = evaluate_spec_status(spec, actual)
            norm_miss = 0.0

            if status == "untested":
                untested_cnt += 1
            elif status == "miss" and actual is not None:
                missed_cnt += 1
                if spec["operator"] == ">=":
                    min_v = float(spec.get("min", 0.0))
                    norm_miss = (min_v - float(actual)) / max(abs(min_v), 1.0)
                elif spec["operator"] == "<=":
                    max_v = float(spec.get("max", 0.0))
                    norm_miss = (float(actual) - max_v) / max(abs(max_v), 1.0)
                else:
                    min_v = float(spec.get("min", 0.0))
                    max_v = float(spec.get("max", 0.0))
                    span = max(max_v - min_v, 1.0)
                    norm_miss = (min_v - float(actual)) / span if float(actual) < min_v else (float(actual) - max_v) / span
                total_miss += norm_miss
            elif status == "pass" and actual is not None:
                if spec["operator"] == ">=":
                    min_v = float(spec.get("min", 0.0))
                    total_margin += (float(actual) - min_v) / max(abs(min_v), 1.0)
                elif spec["operator"] == "<=":
                    max_v = float(spec.get("max", 0.0))
                    total_margin += (max_v - float(actual)) / max(abs(max_v), 1.0)
                else:
                    min_v = float(spec.get("min", 0.0))
                    max_v = float(spec.get("max", 0.0))
                    span = max(max_v - min_v, 1.0)
                    total_margin += min(float(actual) - min_v, max_v - float(actual)) / span

            checks.append(
                {
                    "specId": spec["id"],
                    "label": spec["label"],
                    "actual": round_n(float(actual), 4) if actual is not None else None,
                    "targetText": format_spec_target(spec),
                    "status": status,
                    "normalizedMiss": round_n(norm_miss, 4),
                }
            )

        row = {
            "experimentId": exp["id"],
            "experimentName": exp["name"],
            "stage": exp["stage"],
            "createdAt": exp["createdAt"],
            "specChecks": checks,
            "totalMissScore": round_n(total_miss, 4),
            "missedCount": missed_cnt,
            "untestedCount": untested_cnt,
        }
        scored_rows.append((row, total_margin))

    scored_rows.sort(
        key=lambda item: (
            item[0]["missedCount"],
            item[0]["untestedCount"],
            item[0]["totalMissScore"],
            -round_n(item[1], 6),
            item[0]["experimentName"],
        )
    )
    return [item[0] for item in scored_rows]


def plan_structured_query(
    project: Dict[str, Any],
    natural_language: str,
    custom_filters: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    filters = custom_filters if (custom_filters and len(custom_filters) > 0) else parse_natural_language_query(natural_language, project)
    sdk_budget = validate_sdk_query_budget(filters)
    sql, params, index_plan = _compile_sql(project["id"], filters)

    py_lines = [
        "from uncountable_sdk import QueryBuilder, Column  # UncountablePythonSDK v0.0.217",
        "",
        f'qb = QueryBuilder(entity="experiment", project_ref={json.dumps(project["id"])})',
    ]
    for f in filters:
        py_lines.append(f'qb = qb.filter({_col_py_expr(f["column"])}, op={json.dumps(f["operator"])}, value={json.dumps(f["value"])})')
    if sdk_budget["fetchPageAllowed"]:
        py_lines.append("page = qb.fetch_page(limit=100)  # Budget OK: single cursor page allowed")
    elif sdk_budget["allAllowed"]:
        py_lines.append(
            f"rows = list(qb.all())  # Auto-splits into {sdk_budget['splitRequestCount']} requests (chunk <= {sdk_budget['chunkSize'] or MAX_FILTER_VALUES})"
        )
    else:
        py_lines.append("# BLOCKED: Reduce filter width/values to fit SDK v0.0.217 query limits before calling fetch_page() or all()")

    matching = []
    for exp in project["experiments"]:
        ce = evaluate_project_calculations(project, exp)
        cvals = {k: v["value"] for k, v in ce.items()}
        if all(_exp_matches_filter(project, exp, cvals, f) for f in filters):
            matching.append(exp)

    matched_ranked = rank_objective_search(project, matching)
    return {
        "naturalLanguage": natural_language,
        "filters": filters,
        "sdkBudget": sdk_budget,
        "compiledSql": sql,
        "sqlParams": params,
        "estimatedIndexPlan": index_plan,
        "sdkPythonCode": "\n".join(py_lines),
        "matchedExperiments": matched_ranked,
    }


# =============================================================================
# 6. Deterministic 56-Case Eval Harness (Bit-Exact Parity with TypeScript)
# =============================================================================


def _build_pattern_filters(pattern: str) -> List[Dict[str, Any]]:
    def make_direct(idx: int) -> Dict[str, Any]:
        return {
            "id": f"p-{idx}",
            "label": f"Filter {idx}",
            "column": {"kind": "direct", "entityType": "experiment", "refName": f"col_{idx}"},
            "operator": "eq",
            "value": f"v{idx}",
        }

    def make_ids(n: int) -> List[str]:
        return [f"ID-{i + 1}" for i in range(n)]

    if pattern == "width_10":
        return [make_direct(i + 1) for i in range(10)]
    if pattern == "width_9":
        return [make_direct(i + 1) for i in range(9)]
    if pattern == "total_100_two_includes":
        return [
            {
                "id": "inc-1",
                "label": "Batch A",
                "column": {"kind": "direct", "entityType": "experiment", "refName": "id"},
                "operator": "includes",
                "value": make_ids(50),
            },
            {
                "id": "inc-2",
                "label": "Batch B",
                "column": {"kind": "direct", "entityType": "experiment", "refName": "name"},
                "operator": "includes",
                "value": make_ids(50),
            },
        ]
    if pattern == "single_includes_125":
        return [
            {
                "id": "inc-125",
                "label": "Batch 125",
                "column": {"kind": "direct", "entityType": "experiment", "refName": "id"},
                "operator": "includes",
                "value": make_ids(125),
            }
        ]
    if pattern == "cartesian_2x600":
        return [
            {
                "id": "inc-a",
                "label": "IDs A",
                "column": {"kind": "direct", "entityType": "experiment", "refName": "id"},
                "operator": "includes",
                "value": make_ids(600),
            },
            {
                "id": "inc-b",
                "label": "IDs B",
                "column": {"kind": "direct", "entityType": "experiment", "refName": "lot_id"},
                "operator": "includes",
                "value": make_ids(600),
            },
        ]
    return []


def _clone_with_overrides(base_proj: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    proj = copy.deepcopy(base_proj)
    if spec.get("ingredientOverrides") and spec.get("experimentId"):
        exp = next((e for e in proj["experiments"] if e["id"] == spec["experimentId"]), None)
        if exp:
            for k, v in spec["ingredientOverrides"].items():
                exp["ingredients"][k] = v
    if spec.get("attributeOverrides"):
        for ing_id, attrs in spec["attributeOverrides"].items():
            ing = next((i for i in proj["ingredients"] if i["id"] == ing_id), None)
            if ing:
                for ak, av in attrs.items():
                    ing["attributes"][ak] = av
    if spec.get("extraCalcs"):
        proj["calculations"].extend(copy.deepcopy(spec["extraCalcs"]))
    if spec.get("excludeExperimentIds"):
        ex_set = set(spec["excludeExperimentIds"])
        proj["experiments"] = [e for e in proj["experiments"] if e["id"] not in ex_set]
    return proj


def _run_formula_case(spec: Dict[str, Any], projects_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    proj = _clone_with_overrides(projects_by_id[spec.get("projectId", "pcr30-film")], spec)
    exp = next((e for e in proj["experiments"] if e["id"] == spec.get("experimentId")), proj["experiments"][0])
    kind = spec["kind"]
    expected = spec["expected"]

    if kind == "expression":
        out = evaluate_formula_expression(
            spec["formula"],
            {
                "ingredients": proj["ingredients"],
                "amounts": exp["ingredients"],
                "processParams": exp["processParams"],
                "outputs": exp["outputs"],
            },
        )
        exp_val = float(expected["value"])
        val_ok = out["value"] is not None and abs(out["value"] - exp_val) <= 1e-4
        passed = val_ok and (out["solverCompatible"] == expected["solverCompatible"]) and ((out["error"] is not None) == expected["hasError"])
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": f"val={expected['value']}, compat={expected['solverCompatible']}",
            "actualSummary": f"val={round6(out['value']) if out['value'] is not None else None}, compat={out['solverCompatible']}",
            "canonicalResult": {
                "value": round6(out["value"]) if out["value"] is not None else None,
                "solverCompatible": out["solverCompatible"],
                "hasError": out["error"] is not None,
            },
        }

    if kind == "project_custom_calc":
        proj["calculations"].append(
            {
                "id": "custom_probe",
                "label": "Custom Probe",
                "unit": "",
                "calcType": "custom",
                "formula": spec["formula"],
                "solverCompatible": True,
            }
        )
        res = evaluate_project_calculations(proj, exp)["custom_probe"]
        exp_val = float(expected["value"])
        passed = (
            res["value"] is not None
            and abs(res["value"] - exp_val) <= 1e-4
            and res["solverCompatible"] == expected["solverCompatible"]
            and res["error"] is None
        )
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": f"val={expected['value']}, compat={expected['solverCompatible']}",
            "actualSummary": f"val={round6(res['value']) if res['value'] is not None else None}, compat={res['solverCompatible']}",
            "canonicalResult": {
                "value": round6(res["value"]) if res["value"] is not None else None,
                "solverCompatible": res["solverCompatible"],
                "hasError": res["error"] is not None,
            },
        }

    if kind in ("project_calc", "project_calc_with_overrides"):
        res = evaluate_project_calculations(proj, exp)[spec["calcId"]]
        exp_val = float(expected["value"])
        val_ok = res["value"] is not None and abs(res["value"] - exp_val) <= 1e-4
        deps_ok = ("dependencies" not in expected) or (res["dependencies"] == expected["dependencies"])
        passed = val_ok and (res["solverCompatible"] == expected["solverCompatible"]) and (res["error"] is None) and deps_ok
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": f"val={expected['value']}, compat={expected['solverCompatible']}",
            "actualSummary": f"val={round6(res['value']) if res['value'] is not None else None}, deps=[{','.join(res['dependencies'])}]",
            "canonicalResult": {
                "value": round6(res["value"]) if res["value"] is not None else None,
                "dependencies": res["dependencies"],
                "solverCompatible": res["solverCompatible"],
                "hasError": res["error"] is not None,
            },
        }

    if kind == "cycle_detection":
        all_res = evaluate_project_calculations(proj, exp)
        affected = [
            cid
            for cid in expected["affectedIds"]
            if all_res.get(cid, {}).get("error") is not None and "circular" in all_res[cid]["error"].lower()
        ]
        passed = len(affected) == len(expected["affectedIds"])
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": f"cycleDetected=true on {','.join(expected['affectedIds'])}",
            "actualSummary": f"detected={','.join(affected)}",
            "canonicalResult": {"cycleDetected": passed, "affectedIds": sorted(affected)},
        }

    all_res = evaluate_project_calculations(proj, exp)
    actual_map = {k: bool(all_res.get(k, {}).get("solverCompatible", False)) for k in expected}
    passed = all(actual_map[k] == expected[k] for k in expected)
    return {
        "id": spec["id"],
        "domain": spec["domain"],
        "name": spec["name"],
        "passed": passed,
        "expectedSummary": canonical_json(expected),
        "actualSummary": canonical_json(actual_map),
        "canonicalResult": actual_map,
    }


def _run_solver_case(spec: Dict[str, Any], projects_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    proj = _clone_with_overrides(projects_by_id[spec.get("projectId", "pcr30-film")], spec)
    exp_id = spec.get("experimentId", proj["experiments"][0]["id"])
    res = solve_formulation(
        {
            "project": proj,
            "experimentId": exp_id,
            "ingredientLocks": spec.get("ingredientLocks") or {},
            "calcConstraints": spec.get("calcConstraints") or [],
            "objective": spec.get("objective"),
            "enforceUncountableZeroRule": spec.get("enforceUncountableZeroRule", True),
        }
    )
    expected = spec["expected"]

    if spec["kind"] == "solve_and_relax":
        first_relax = res["relaxations"][0] if res["relaxations"] else None
        relaxed_status = "none"
        if first_relax:
            relaxed_constraints = [
                ({**c, "target": first_relax["relaxedTarget"]} if c["id"] == first_relax["constraintId"] else c)
                for c in (spec.get("calcConstraints") or [])
            ]
            second = solve_formulation(
                {
                    "project": proj,
                    "experimentId": exp_id,
                    "ingredientLocks": spec.get("ingredientLocks") or {},
                    "calcConstraints": relaxed_constraints,
                    "objective": spec.get("objective"),
                    "enforceUncountableZeroRule": spec.get("enforceUncountableZeroRule", True),
                }
            )
            relaxed_status = second["status"]
        passed = (
            res["status"] == expected["initialStatus"]
            and relaxed_status == expected["relaxedStatus"]
            and len(res["relaxations"]) >= expected["minRelaxations"]
        )
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": f"initial={expected['initialStatus']}, relaxed={expected['relaxedStatus']}",
            "actualSummary": f"initial={res['status']}, relaxed={relaxed_status}, options={len(res['relaxations'])}",
            "canonicalResult": {
                "initialStatus": res["status"],
                "relaxedStatus": relaxed_status,
                "relaxationCount": len(res["relaxations"]),
                "firstRelaxTarget": round6(first_relax["relaxedTarget"]) if first_relax else None,
            },
        }

    passed = res["status"] == expected["status"]
    for k, v in (expected.get("calcs") or {}).items():
        actual = res["solvedCalculations"].get(k)
        if actual is None or abs(actual - float(v)) > 1e-3:
            passed = False
    for k, v in (expected.get("minCalcs") or {}).items():
        actual = res["solvedCalculations"].get(k)
        if actual is None or actual < float(v) - 1e-4:
            passed = False
    for k, v in (expected.get("maxCalcs") or {}).items():
        actual = res["solvedCalculations"].get(k)
        if actual is None or actual > float(v) + 1e-4:
            passed = False
    if "totalDeviation" in expected and abs(res["totalDeviation"] - float(expected["totalDeviation"])) > 1e-3:
        passed = False
    if "degreesOfFreedom" in expected and res["degreesOfFreedom"] != expected["degreesOfFreedom"]:
        passed = False
    diag_codes = sorted(d["code"] for d in res["diagnostics"])
    if "diagnosticCode" in expected and expected["diagnosticCode"] not in diag_codes:
        passed = False
    for req_id in expected.get("iisContains") or []:
        if req_id not in res["iisConstraintIds"]:
            passed = False

    canonical_calcs = {
        k: (round6(res["solvedCalculations"][k]) if res["solvedCalculations"][k] is not None else None)
        for k in sorted(res["solvedCalculations"].keys())
    }
    return {
        "id": spec["id"],
        "domain": spec["domain"],
        "name": spec["name"],
        "passed": passed,
        "expectedSummary": canonical_json(expected),
        "actualSummary": f"status={res['status']}, dof={res['degreesOfFreedom']}, diags=[{','.join(diag_codes)}]",
        "canonicalResult": {
            "status": res["status"],
            "degreesOfFreedom": res["degreesOfFreedom"],
            "diagnosticCodes": diag_codes,
            "iisConstraintIds": sorted(res["iisConstraintIds"]),
            "totalDeviation": round6(res["totalDeviation"]),
            "solvedCalculations": canonical_calcs,
        },
    }


def _run_uploader_case(
    spec: Dict[str, Any], projects_by_id: Dict[str, Dict[str, Any]], samples_by_id: Dict[str, str]
) -> Dict[str, Any]:
    proj = projects_by_id.get(spec.get("projectId", "pcr30-film"))
    parsed = parse_instrument_export(samples_by_id.get(spec["sampleId"], ""), proj)
    kind = spec["kind"]
    expected = spec["expected"]

    if kind == "parse_check":
        passed = True
        if "delimiter" in expected and parsed["delimiter"] != expected["delimiter"]:
            passed = False
        if "singleChannelAvoided" in expected and parsed["singleChannelAvoided"] != expected["singleChannelAvoided"]:
            passed = False
        if "rowCount" in expected and len(parsed["rows"]) != expected["rowCount"]:
            passed = False
        if "columnCount" in expected and len(parsed["columns"]) != expected["columnCount"]:
            passed = False
        if "preambleCount" in expected and len(parsed["preambleLines"]) != expected["preambleCount"]:
            passed = False
        if "headerRowIndex" in expected and parsed["headerRowIndex"] != expected["headerRowIndex"]:
            passed = False
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": canonical_json(expected),
            "actualSummary": f"delim={json.dumps(parsed['delimiter'])}, rows={len(parsed['rows'])}, preamble={len(parsed['preambleLines'])}",
            "canonicalResult": {
                "delimiter": parsed["delimiter"],
                "singleChannelAvoided": parsed["singleChannelAvoided"],
                "preambleCount": len(parsed["preambleLines"]),
                "headerRowIndex": parsed["headerRowIndex"],
                "columnCount": len(parsed["columns"]),
                "rowCount": len(parsed["rows"]),
            },
        }

    if kind == "row_value_check":
        row = next((r for r in parsed["rows"] if r["experimentName"] == spec["targetExperiment"]), None)
        passed = row is not None
        if "decimalSeparator" in expected and parsed["decimalSeparator"] != expected["decimalSeparator"]:
            passed = False
        actual_vals: Dict[str, Optional[float]] = {}
        if row and "values" in expected:
            for k, v in expected["values"].items():
                av = row["values"].get(k)
                actual_vals[k] = round6(av) if av is not None else None
                if av is None or abs(av - float(v)) > 1e-4:
                    passed = False
        actual_units: Dict[str, Optional[str]] = {}
        if "units" in expected:
            for hdr, exp_unit in expected["units"].items():
                col = next((c for c in parsed["columns"] if c["rawHeader"] == hdr), None)
                actual_units[hdr] = col["detectedUnit"] if col else None
                if not col or col["detectedUnit"] != exp_unit:
                    passed = False
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": canonical_json(expected),
            "actualSummary": f"dec={parsed['decimalSeparator']}, vals={canonical_json(actual_vals)}",
            "canonicalResult": {
                "decimalSeparator": parsed["decimalSeparator"],
                "values": actual_vals,
                "units": actual_units,
            },
        }

    if kind == "censored_check":
        row = next((r for r in parsed["rows"] if r["experimentName"] == spec["targetExperiment"]), None)
        val = row["values"].get(spec["fieldId"]) if row else None
        flag = row["censoredFlags"].get(spec["fieldId"]) if row else None
        passed = val is not None and abs(val - float(expected["numericValue"])) < 1e-6 and flag == expected["censoredFlag"]
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": canonical_json(expected),
            "actualSummary": f"val={val}, flag={flag}",
            "canonicalResult": {"numericValue": round6(val) if val is not None else None, "censoredFlag": flag},
        }

    if kind == "mapping_check":
        actual_map: Dict[str, Optional[str]] = {}
        passed = True
        for hdr, exp_field in expected.items():
            col = next((c for c in parsed["columns"] if c["rawHeader"] == hdr), None)
            actual_map[hdr] = col["mappedFieldId"] if col else None
            if actual_map[hdr] != exp_field:
                passed = False
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": canonical_json(expected),
            "actualSummary": canonical_json(actual_map),
            "canonicalResult": actual_map,
        }

    if kind == "curve_schema_check":
        x_col = next((c for c in parsed["columns"] if c["detectedType"] == "curve_x"), None)
        y_col = next((c for c in parsed["columns"] if c["detectedType"] == "curve_y"), None)
        passed = (
            parsed["delimiter"] == expected["delimiter"]
            and parsed["singleChannelAvoided"] == expected["singleChannelAvoided"]
            and parsed["parserSpec"]["hasCurveData"] == expected["hasCurveData"]
            and (x_col["rawHeader"] if x_col else None) == expected["curveXHeader"]
            and (y_col["rawHeader"] if y_col else None) == expected["curveYHeader"]
        )
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": canonical_json(expected),
            "actualSummary": f"delim={json.dumps(parsed['delimiter'])}, curveX={x_col['rawHeader'] if x_col else None}, curveY={y_col['rawHeader'] if y_col else None}",
            "canonicalResult": {
                "delimiter": parsed["delimiter"],
                "singleChannelAvoided": parsed["singleChannelAvoided"],
                "hasCurveData": parsed["parserSpec"]["hasCurveData"],
                "curveXHeader": x_col["rawHeader"] if x_col else None,
                "curveYHeader": y_col["rawHeader"] if y_col else None,
            },
        }

    if kind == "curve_series_check":
        pts_counts = [len(c["points"]) for c in parsed["curves"]]
        passed = (
            len(parsed["curves"]) == expected["curveCount"]
            and all(n == expected["pointsPerCurve"] for n in pts_counts)
            and len(parsed["rows"]) == expected["scalarRowCount"]
        )
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": canonical_json(expected),
            "actualSummary": f"curves={len(parsed['curves'])}, pts={pts_counts}, scalarRows={len(parsed['rows'])}",
            "canonicalResult": {
                "curveCount": len(parsed["curves"]),
                "pointsPerCurve": pts_counts,
                "scalarRowCount": len(parsed["rows"]),
            },
        }

    codes = sorted(set(w["code"] for w in parsed["warnings"]))
    passed = parsed["delimiter"] == expected["delimiter"] and all(c in codes for c in expected["warningCodes"])
    return {
        "id": spec["id"],
        "domain": spec["domain"],
        "name": spec["name"],
        "passed": passed,
        "expectedSummary": canonical_json(expected),
        "actualSummary": f"delim={parsed['delimiter']}, warnings=[{','.join(codes)}]",
        "canonicalResult": {"delimiter": parsed["delimiter"], "warningCodes": codes},
    }


def _run_ml_gp_case(spec: Dict[str, Any], projects_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    kind = spec["kind"]
    expected = spec["expected"]

    if kind == "spec_prob":
        prob = compute_spec_feasibility_prob(spec["spec"], float(spec["mean"]), float(spec["std"]))
        passed = abs(prob - float(expected["prob"])) <= float(expected["tol"])
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": f"prob={expected['prob']} +/- {expected['tol']}",
            "actualSummary": f"prob={round6(prob)}",
            "canonicalResult": {"prob": round6(prob)},
        }

    if kind in ("gp_interpolation", "gp_uncertainty_growth", "gp_loo_metrics"):
        proj = projects_by_id[spec.get("projectId", "pcr30-film")]
        out_def = next(o for o in proj["outputs"] if o["id"] == spec["outputId"])
        X, y = [], []
        for exp in proj["experiments"]:
            v = exp["outputs"].get(out_def["id"])
            if v is not None:
                X.append(_extract_feature_vec(proj, exp["ingredients"], exp["processParams"]))
                y.append(float(v))
        model = fit_gaussian_process_model(out_def["id"], out_def["label"], X, y)

        if kind == "gp_interpolation":
            target_exp = next(e for e in proj["experiments"] if e["id"] == spec["experimentId"])
            pred = predict_gaussian_process(model, _extract_feature_vec(proj, target_exp["ingredients"], target_exp["processParams"]))
            actual = float(target_exp["outputs"][out_def["id"]])
            abs_err = abs(pred["mean"] - actual)
            passed = abs_err <= float(expected["maxAbsError"])
            return {
                "id": spec["id"],
                "domain": spec["domain"],
                "name": spec["name"],
                "passed": passed,
                "expectedSummary": f"absErr <= {expected['maxAbsError']}",
                "actualSummary": f"pred={round6(pred['mean'])}, actual={actual}, absErr={round6(abs_err)}",
                "canonicalResult": {
                    "predictedMean": round6(pred["mean"]),
                    "predictedStd": round6(pred["std"]),
                    "absError": round6(abs_err),
                },
            }

        if kind == "gp_uncertainty_growth":
            train_exp = next(e for e in proj["experiments"] if e["id"] == spec["experimentId"])
            train_pred = predict_gaussian_process(model, _extract_feature_vec(proj, train_exp["ingredients"], train_exp["processParams"]))
            fp = spec["farPoint"]
            far_pred = predict_gaussian_process(model, _extract_feature_vec(proj, fp["ingredients"], fp["processParams"]))
            ratio = far_pred["std"] / max(train_pred["std"], 1e-9)
            passed = ratio >= float(expected["minStdRatio"]) and far_pred["std"] > train_pred["std"]
            return {
                "id": spec["id"],
                "domain": spec["domain"],
                "name": spec["name"],
                "passed": passed,
                "expectedSummary": f"stdRatio >= {expected['minStdRatio']}",
                "actualSummary": f"trainStd={round6(train_pred['std'])}, farStd={round6(far_pred['std'])}, ratio={round6(ratio)}",
                "canonicalResult": {
                    "trainStd": round6(train_pred["std"]),
                    "farStd": round6(far_pred["std"]),
                    "stdRatio": round6(ratio),
                },
            }

        passed = model["looR2"] >= float(expected["minLooR2"]) and model["looRmse"] <= float(expected["maxLooRmse"])
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": f"looR2 >= {expected['minLooR2']}, looRmse <= {expected['maxLooRmse']}",
            "actualSummary": f"looR2={round6(model['looR2'])}, looRmse={round6(model['looRmse'])}",
            "canonicalResult": {
                "looR2": round6(model["looR2"]),
                "looRmse": round6(model["looRmse"]),
                "lengthScale": round6(model["lengthScale"]),
            },
        }

    if kind == "suggest_simplex":
        proj = projects_by_id[spec.get("projectId", "pcr30-film")]
        res = run_bayesian_suggest(proj, {"seed": 42})
        sums = [round6(sum(s["ingredients"].values())) for s in res["suggestions"]]
        bounds_ok = all(
            all(ing["minWt"] - 1e-6 <= s["ingredients"][ing["id"]] <= ing["maxWt"] + 1e-6 for ing in proj["ingredients"])
            for s in res["suggestions"]
        )
        tol = float(expected["tol"])
        passed = (
            len(res["suggestions"]) == expected["candidateCount"]
            and all(abs(sm - float(expected["sumTarget"])) <= tol for sm in sums)
            and bounds_ok
        )
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": "4 candidates summing to 100 within bounds",
            "actualSummary": f"count={len(res['suggestions'])}, sums={sums}, boundsOk={bounds_ok}",
            "canonicalResult": {"candidateCount": len(res["suggestions"]), "sums": sums, "boundsOk": bounds_ok},
        }

    if kind == "suggest_split":
        proj = projects_by_id[spec.get("projectId", "pcr30-film")]
        res = run_bayesian_suggest(proj, {"seed": 42})
        exploit = [s for s in res["suggestions"] if s["strategy"] == "exploitation"]
        explore = [s for s in res["suggestions"] if s["strategy"] == "exploration"]
        avg_exploit = sum(s["predictions"][res["primaryOutputId"]]["std"] for s in exploit) / max(1, len(exploit))
        avg_explore = sum(s["predictions"][res["primaryOutputId"]]["std"] for s in explore) / max(1, len(explore))
        passed = (
            len(exploit) == expected["exploitationCount"]
            and len(explore) == expected["explorationCount"]
            and avg_explore > avg_exploit
        )
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": "2 exploit + 2 explore, exploreStd > exploitStd",
            "actualSummary": f"exploitStd={round6(avg_exploit)}, exploreStd={round6(avg_explore)}",
            "canonicalResult": {
                "exploitationCount": len(exploit),
                "explorationCount": len(explore),
                "avgExploitStd": round6(avg_exploit),
                "avgExploreStd": round6(avg_explore),
            },
        }

    if kind == "multi_project_suggest":
        summaries: Dict[str, Dict[str, Any]] = {}
        passed = True
        for pid in spec.get("projectIds", []):
            proj = projects_by_id[pid]
            res = run_bayesian_suggest(proj, {"seed": 42})
            pm = next((m for m in res["models"] if m["outputId"] == res["primaryOutputId"]), None)
            r2 = round6(pm["looR2"]) if pm else 0.0
            summaries[pid] = {"count": len(res["suggestions"]), "primaryR2": r2}
            if len(res["suggestions"]) != expected["suggestionsPerProject"] or r2 < float(expected["minR2"]):
                passed = False
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": canonical_json(expected),
            "actualSummary": canonical_json(summaries),
            "canonicalResult": summaries,
        }

    proj = _clone_with_overrides(projects_by_id[spec.get("projectId", "pcr30-film")], spec)
    baseline = next(e for e in proj["experiments"] if e["id"] == "exp-pcr30-v1")
    suggest_res = run_bayesian_suggest(proj, {"seed": 42})
    top_cand = suggest_res["suggestions"][0]
    lab_out = simulate_lab_measurements(proj, top_cand["ingredients"], top_cand["processParams"])
    calcs = evaluate_project_calculations(proj, top_cand["ingredients"], top_cand["processParams"])

    passes_all = True
    for s in proj["specs"]:
        actual = calcs[s["key"]]["value"] if s["source"] == "calculation" else lab_out.get(s["key"])
        if evaluate_spec_status(s, actual) != "pass":
            passes_all = False
            break
    beats_baseline = (lab_out.get("dart_impact", 0.0)) > float(baseline["outputs"]["dart_impact"])
    passed = passes_all and beats_baseline
    return {
        "id": spec["id"],
        "domain": spec["domain"],
        "name": spec["name"],
        "passed": passed,
        "expectedSummary": "beatsBaselineDart=true, passesAllSpecs=true",
        "actualSummary": f"dart={lab_out.get('dart_impact')} vs {baseline['outputs']['dart_impact']}, allPass={passes_all}",
        "canonicalResult": {
            "candidateLabel": top_cand["label"],
            "simulatedDart": round6(lab_out.get("dart_impact", 0.0)),
            "simulatedMfi": round6(lab_out.get("mfi", 0.0)),
            "beatsBaselineDart": beats_baseline,
            "passesAllSpecs": passes_all,
        },
    }


def _run_query_sdk_case(spec: Dict[str, Any], projects_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    kind = spec["kind"]
    expected = spec["expected"]

    if kind == "column_width":
        w = compute_column_width(spec["column"])
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": w == expected["width"],
            "expectedSummary": f"width={expected['width']}",
            "actualSummary": f"width={w}",
            "canonicalResult": {"width": w},
        }

    if kind == "sdk_budget":
        filters = _build_pattern_filters(spec["specPattern"])
        budget = validate_sdk_query_budget(filters)
        passed = all(budget.get(k) == v for k, v in expected.items())
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": canonical_json(expected),
            "actualSummary": f"width={budget['filterWidth']}(+1), vals={budget['totalValueCount']}, page={budget['fetchPageAllowed']}, all={budget['allAllowed']}, splits={budget['splitRequestCount']}",
            "canonicalResult": {
                "filterWidth": budget["filterWidth"],
                "filterWidthWithCursor": budget["filterWidthWithCursor"],
                "totalValueCount": budget["totalValueCount"],
                "totalValueCountWithCursor": budget["totalValueCountWithCursor"],
                "exceedsPerFilterCap": budget["exceedsPerFilterCap"],
                "exceedsTotalValueCap": budget["exceedsTotalValueCap"],
                "exceedsWidthCap": budget["exceedsWidthCap"],
                "fetchPageAllowed": budget["fetchPageAllowed"],
                "allAllowed": budget["allAllowed"],
                "splitRequestCount": budget["splitRequestCount"],
                "chunkSize": budget["chunkSize"],
            },
        }

    if kind == "nl_parse":
        proj = projects_by_id[spec.get("projectId", "pcr30-film")]
        filters = parse_natural_language_query(spec["query"], proj)
        budget = validate_sdk_query_budget(filters)
        has_trans = any(f["column"]["kind"] == "transitive" for f in filters)
        passed = (
            len(filters) == expected["filterCount"]
            and budget["filterWidth"] == expected["filterWidth"]
            and has_trans == expected["hasTransitive"]
        )
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": canonical_json(expected),
            "actualSummary": f"filters={len(filters)}, width={budget['filterWidth']}, transitive={has_trans}",
            "canonicalResult": {
                "filterCount": len(filters),
                "filterWidth": budget["filterWidth"],
                "hasTransitive": has_trans,
                "operators": [f["operator"] for f in filters],
            },
        }

    if kind == "sql_plan":
        proj = projects_by_id[spec.get("projectId", "pcr30-film")]
        plan = plan_structured_query(proj, spec["query"])
        has_lot = "JOIN ingredient_lots" in plan["compiledSql"]
        has_ph = "$1" in plan["compiledSql"] and f"${len(plan['sqlParams'])}" in plan["compiledSql"] and "'Dow'" not in plan["compiledSql"]
        passed = (
            len(plan["sqlParams"]) == expected["paramCount"]
            and has_lot == expected["hasLotJoin"]
            and has_ph == expected["hasPlaceholders"]
        )
        return {
            "id": spec["id"],
            "domain": spec["domain"],
            "name": spec["name"],
            "passed": passed,
            "expectedSummary": canonical_json(expected),
            "actualSummary": f"params={len(plan['sqlParams'])}, lotJoin={has_lot}, parameterized={has_ph}",
            "canonicalResult": {
                "paramCount": len(plan["sqlParams"]),
                "hasLotJoin": has_lot,
                "hasPlaceholders": has_ph,
                "matchedCount": len(plan["matchedExperiments"]),
            },
        }

    proj = projects_by_id[spec.get("projectId", "pcr30-film")]
    ranked = rank_objective_search(proj)
    top = ranked[0] if ranked else None
    passed = (
        top is not None
        and top["experimentName"] == expected["topExperimentName"]
        and top["missedCount"] == expected["topMissedCount"]
        and abs(top["totalMissScore"] - float(expected["topMissScore"])) < 1e-6
    )
    return {
        "id": spec["id"],
        "domain": spec["domain"],
        "name": spec["name"],
        "passed": passed,
        "expectedSummary": canonical_json(expected),
        "actualSummary": f"top={top['experimentName'] if top else None}, missed={top['missedCount'] if top else None}, score={top['totalMissScore'] if top else None}",
        "canonicalResult": {
            "topExperimentName": top["experimentName"] if top else None,
            "topMissedCount": top["missedCount"] if top else None,
            "topMissScore": round6(top["totalMissScore"]) if top else None,
            "rankedOrderTop3": [r["experimentName"] for r in ranked[:3]],
        },
    }


def run_deterministic_eval_harness() -> Dict[str, Any]:
    projects = get_initial_projects()
    projects_by_id = {p["id"]: p for p in projects}
    samples = get_instrument_samples()
    samples_by_id = {s["id"]: s["rawText"] for s in samples}

    with (SHARED_DIR / "eval_cases.json").open("r", encoding="utf-8") as f:
        eval_cases = json.load(f)

    cases: List[Dict[str, Any]] = []
    by_domain: Dict[str, Dict[str, int]] = {}

    for spec in eval_cases:
        domain = spec["domain"]
        if domain == "formula":
            outcome = _run_formula_case(spec, projects_by_id)
        elif domain == "solver":
            outcome = _run_solver_case(spec, projects_by_id)
        elif domain == "uploader":
            outcome = _run_uploader_case(spec, projects_by_id, samples_by_id)
        elif domain == "ml_gp":
            outcome = _run_ml_gp_case(spec, projects_by_id)
        else:
            outcome = _run_query_sdk_case(spec, projects_by_id)

        cases.append(outcome)
        bucket = by_domain.setdefault(domain, {"total": 0, "passed": 0})
        bucket["total"] += 1
        if outcome["passed"]:
            bucket["passed"] += 1

    passed = sum(1 for c in cases if c["passed"])
    total = len(cases)
    parity_payload = [
        {"id": c["id"], "domain": c["domain"], "passed": c["passed"], "result": c["canonicalResult"]}
        for c in cases
    ]
    digest = hashlib.sha256(canonical_json(parity_payload).encode("utf-8")).hexdigest()

    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "byDomain": by_domain,
        "parityDigestSha256": digest,
        "cases": cases,
    }


if __name__ == "__main__":
    if "--eval" in sys.argv:
        report = run_deterministic_eval_harness()
        print(f"FormulationBench Python Eval Harness: {report['passed']}/{report['total']} passed")
        for dom, stats in report["byDomain"].items():
            print(f"  - {dom}: {stats['passed']}/{stats['total']}")
        failures = [c for c in report["cases"] if not c["passed"]]
        if failures:
            print("\nFailed cases:", file=sys.stderr)
            for fl in failures:
                print(f"  [{fl['id']}] {fl['name']}", file=sys.stderr)
                print(f"    expected: {fl['expectedSummary']}", file=sys.stderr)
                print(f"    actual:   {fl['actualSummary']}", file=sys.stderr)
        print(f"PARITY_SHA256={report['parityDigestSha256']}")
        sys.exit(0 if report["failed"] == 0 else 1)
    else:
        print("Usage: python python/formulation_engine.py --eval")
