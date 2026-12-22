import type {
  CalculationDef,
  ExperimentRecord,
  FormulaEvalResult,
  IngredientDef,
  ProjectDataset,
} from './types';

export interface FormulaContext {
  ingredients?: IngredientDef[];
  amounts?: Record<string, number | null>;
  processParams?: Record<string, number>;
  outputs?: Record<string, number | null>;
  calcValues?: Record<string, number | null>;
  variables?: Record<string, number | null>;
  knownCalcIds?: Set<string>;
  calcSolverCompat?: Record<string, boolean>;
}

export interface ExpressionEvalOutcome {
  value: number | null;
  error: string | null;
  dependencies: string[];
  solverCompatible: boolean;
  incompatibilityReason: string | null;
}

type TokenType = 'NUMBER' | 'STRING' | 'IDENT' | 'OP' | 'LPAREN' | 'RPAREN' | 'COMMA' | 'EOF';

interface Token {
  type: TokenType;
  value: string;
  pos: number;
}

type AstNode =
  | { kind: 'number'; value: number }
  | { kind: 'string'; value: string }
  | { kind: 'ident'; name: string }
  | { kind: 'unary'; op: string; arg: AstNode }
  | { kind: 'binary'; op: string; left: AstNode; right: AstNode }
  | { kind: 'call'; name: string; args: AstNode[] };

class FormulaError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'FormulaError';
  }
}

function tokenize(input: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;
  const n = input.length;

  while (i < n) {
    const ch = input[i];
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }
    if (ch === '(') {
      tokens.push({ type: 'LPAREN', value: '(', pos: i });
      i += 1;
      continue;
    }
    if (ch === ')') {
      tokens.push({ type: 'RPAREN', value: ')', pos: i });
      i += 1;
      continue;
    }
    if (ch === ',') {
      tokens.push({ type: 'COMMA', value: ',', pos: i });
      i += 1;
      continue;
    }
    if (ch === '"' || ch === "'") {
      const quote = ch;
      const start = i;
      i += 1;
      let str = '';
      while (i < n && input[i] !== quote) {
        if (input[i] === '\\' && i + 1 < n) {
          i += 1;
          str += input[i];
        } else {
          str += input[i];
        }
        i += 1;
      }
      if (i >= n) {
        throw new FormulaError(`Unterminated string literal at position ${start}`);
      }
      i += 1;
      tokens.push({ type: 'STRING', value: str, pos: start });
      continue;
    }

    const two = input.slice(i, i + 2);
    if (two === '>=' || two === '<=' || two === '==' || two === '!=' || two === '<>') {
      tokens.push({ type: 'OP', value: two, pos: i });
      i += 2;
      continue;
    }
    if ('+-*/><=!'.includes(ch)) {
      tokens.push({ type: 'OP', value: ch, pos: i });
      i += 1;
      continue;
    }

    if (/[0-9]/.test(ch) || (ch === '.' && i + 1 < n && /[0-9]/.test(input[i + 1]))) {
      const start = i;
      while (i < n && /[0-9.]/.test(input[i])) {
        i += 1;
      }
      if (i < n && (input[i] === 'e' || input[i] === 'E')) {
        i += 1;
        if (i < n && (input[i] === '+' || input[i] === '-')) {
          i += 1;
        }
        while (i < n && /[0-9]/.test(input[i])) {
          i += 1;
        }
      }
      tokens.push({ type: 'NUMBER', value: input.slice(start, i), pos: start });
      continue;
    }

    if (/[A-Za-z_]/.test(ch)) {
      const start = i;
      while (i < n && /[A-Za-z0-9_]/.test(input[i])) {
        i += 1;
      }
      const word = input.slice(start, i);
      const upper = word.toUpperCase();
      if (upper === 'AND' || upper === 'OR') {
        tokens.push({ type: 'OP', value: upper, pos: start });
      } else {
        tokens.push({ type: 'IDENT', value: word, pos: start });
      }
      continue;
    }

    throw new FormulaError(`Unexpected character '${ch}' at position ${i}`);
  }

  tokens.push({ type: 'EOF', value: '', pos: n });
  return tokens;
}

class Parser {
  private tokens: Token[];
  private pos = 0;

  constructor(tokens: Token[]) {
    this.tokens = tokens;
  }

  private peek(): Token {
    return this.tokens[this.pos];
  }

  private consume(): Token {
    const tok = this.tokens[this.pos];
    this.pos += 1;
    return tok;
  }

  parse(): AstNode {
    const node = this.parseOr();
    if (this.peek().type !== 'EOF') {
      throw new FormulaError(`Unexpected token '${this.peek().value}' at position ${this.peek().pos}`);
    }
    return node;
  }

  private parseOr(): AstNode {
    let left = this.parseAnd();
    while (this.peek().type === 'OP' && this.peek().value === 'OR') {
      const op = this.consume().value;
      const right = this.parseAnd();
      left = { kind: 'binary', op, left, right };
    }
    return left;
  }

  private parseAnd(): AstNode {
    let left = this.parseComparison();
    while (this.peek().type === 'OP' && this.peek().value === 'AND') {
      const op = this.consume().value;
      const right = this.parseComparison();
      left = { kind: 'binary', op, left, right };
    }
    return left;
  }

  private parseComparison(): AstNode {
    let left = this.parseAdd();
    const cmpOps = new Set(['>=', '<=', '>', '<', '==', '=', '!=', '<>']);
    while (this.peek().type === 'OP' && cmpOps.has(this.peek().value)) {
      const op = this.consume().value;
      const right = this.parseAdd();
      left = { kind: 'binary', op, left, right };
    }
    return left;
  }

  private parseAdd(): AstNode {
    let left = this.parseMul();
    while (this.peek().type === 'OP' && (this.peek().value === '+' || this.peek().value === '-')) {
      const op = this.consume().value;
      const right = this.parseMul();
      left = { kind: 'binary', op, left, right };
    }
    return left;
  }

  private parseMul(): AstNode {
    let left = this.parseUnary();
    while (this.peek().type === 'OP' && (this.peek().value === '*' || this.peek().value === '/')) {
      const op = this.consume().value;
      const right = this.parseUnary();
      left = { kind: 'binary', op, left, right };
    }
    return left;
  }

  private parseUnary(): AstNode {
    if (
      this.peek().type === 'OP' &&
      (this.peek().value === '+' || this.peek().value === '-' || this.peek().value === '!')
    ) {
      const op = this.consume().value;
      return { kind: 'unary', op, arg: this.parseUnary() };
    }
    return this.parsePrimary();
  }

  private parsePrimary(): AstNode {
    const tok = this.peek();
    if (tok.type === 'NUMBER') {
      this.consume();
      const val = Number(tok.value);
      if (Number.isNaN(val)) {
        throw new FormulaError(`Invalid numeric literal '${tok.value}'`);
      }
      return { kind: 'number', value: val };
    }
    if (tok.type === 'STRING') {
      this.consume();
      return { kind: 'string', value: tok.value };
    }
    if (tok.type === 'IDENT') {
      this.consume();
      if (this.peek().type === 'LPAREN') {
        this.consume();
        const args: AstNode[] = [];
        if (this.peek().type !== 'RPAREN') {
          args.push(this.parseOr());
          while (this.peek().type === 'COMMA') {
            this.consume();
            args.push(this.parseOr());
          }
        }
        if (this.peek().type !== 'RPAREN') {
          throw new FormulaError(`Expected ')' after arguments to ${tok.value}`);
        }
        this.consume();
        return { kind: 'call', name: tok.value.toUpperCase(), args };
      }
      return { kind: 'ident', name: tok.value };
    }
    if (tok.type === 'LPAREN') {
      this.consume();
      const expr = this.parseOr();
      if (this.peek().type !== 'RPAREN') {
        throw new FormulaError(`Expected ')' at position ${this.peek().pos}`);
      }
      this.consume();
      return expr;
    }
    throw new FormulaError(`Unexpected token '${tok.value || 'EOF'}' at position ${tok.pos}`);
  }
}

export function parseFormulaAst(formula: string): AstNode {
  const trimmed = formula.trim();
  if (!trimmed) {
    throw new FormulaError('Empty formula');
  }
  const tokens = tokenize(trimmed);
  return new Parser(tokens).parse();
}

function collectDependencies(node: AstNode, deps: Set<string>, knownCalcIds?: Set<string>): void {
  switch (node.kind) {
    case 'number':
    case 'string':
      return;
    case 'ident': {
      if (node.name !== 'wt') {
        if (!knownCalcIds || knownCalcIds.has(node.name)) {
          deps.add(node.name);
        }
      }
      return;
    }
    case 'unary':
      collectDependencies(node.arg, deps, knownCalcIds);
      return;
    case 'binary':
      collectDependencies(node.left, deps, knownCalcIds);
      collectDependencies(node.right, deps, knownCalcIds);
      return;
    case 'call': {
      if (node.name === 'WEIGHTED_SUM' || node.name === 'WEIGHTED_AVG') {
        return;
      }
      if (node.name === 'SUMIFS') {
        return;
      }
      if (node.name === 'SUM' && node.args.length === 1 && node.args[0].kind === 'ident' && node.args[0].name === 'wt') {
        return;
      }
      for (const arg of node.args) {
        collectDependencies(arg, deps, knownCalcIds);
      }
      return;
    }
  }
}

interface LinearityInfo {
  isConstant: boolean;
  isLinear: boolean;
  reason: string | null;
}

function analyzeLinearity(
  node: AstNode,
  calcSolverCompat?: Record<string, boolean>,
): LinearityInfo {
  switch (node.kind) {
    case 'number':
    case 'string':
      return { isConstant: true, isLinear: true, reason: null };
    case 'ident': {
      if (calcSolverCompat && Object.prototype.hasOwnProperty.call(calcSolverCompat, node.name)) {
        if (!calcSolverCompat[node.name]) {
          return {
            isConstant: false,
            isLinear: false,
            reason: `References non-solver-compatible calculation '${node.name}'.`,
          };
        }
      }
      return { isConstant: false, isLinear: true, reason: null };
    }
    case 'unary': {
      if (node.op === '!') {
        return {
          isConstant: false,
          isLinear: false,
          reason: "Logical negation '!' is non-linear and incompatible with the LP solver.",
        };
      }
      return analyzeLinearity(node.arg, calcSolverCompat);
    }
    case 'binary': {
      const left = analyzeLinearity(node.left, calcSolverCompat);
      const right = analyzeLinearity(node.right, calcSolverCompat);
      if (!left.isLinear) return left;
      if (!right.isLinear) return right;

      if (node.op === '+' || node.op === '-') {
        return {
          isConstant: left.isConstant && right.isConstant,
          isLinear: true,
          reason: null,
        };
      }
      if (node.op === '*') {
        if (left.isConstant || right.isConstant) {
          return {
            isConstant: left.isConstant && right.isConstant,
            isLinear: true,
            reason: null,
          };
        }
        return {
          isConstant: false,
          isLinear: false,
          reason: 'Product of two variable expressions is quadratic/non-linear.',
        };
      }
      if (node.op === '/') {
        if (right.isConstant) {
          return {
            isConstant: left.isConstant,
            isLinear: true,
            reason: null,
          };
        }
        return {
          isConstant: false,
          isLinear: false,
          reason: 'Division by a variable or calculation is non-linear and incompatible with the LP solver.',
        };
      }
      return {
        isConstant: false,
        isLinear: false,
        reason: `Comparison/logical operator '${node.op}' is non-linear and incompatible with the LP solver.`,
      };
    }
    case 'call': {
      if (node.name === 'SUM' || node.name === 'SUMIFS' || node.name === 'WEIGHTED_SUM') {
        if (node.name === 'SUM') {
          for (const arg of node.args) {
            if (!(arg.kind === 'ident' && arg.name === 'wt')) {
              const info = analyzeLinearity(arg, calcSolverCompat);
              if (!info.isLinear) return info;
            }
          }
        }
        return { isConstant: false, isLinear: true, reason: null };
      }
      if (node.name === 'WEIGHTED_AVG') {
        return {
          isConstant: false,
          isLinear: false,
          reason: 'WEIGHTED_AVG divides by total weight (ratio expression); use WEIGHTED_SUM / 100 with Total = 100 for linear solver compatibility.',
        };
      }
      return {
        isConstant: false,
        isLinear: false,
        reason: `Function '${node.name}' is non-linear/conditional and incompatible with the linear constraint solver.`,
      };
    }
  }
}

function getIngredientField(ing: IngredientDef, field: string): string | number | null {
  if (field === 'role') return ing.role;
  if (field === 'step') return ing.step;
  if (field === 'supplier') return ing.supplier;
  if (field === 'id') return ing.id;
  if (field === 'name') return ing.name;
  if (field === 'lotNumber') return ing.lotNumber;
  if (Object.prototype.hasOwnProperty.call(ing.attributes, field)) {
    return ing.attributes[field];
  }
  return null;
}

function matchesCriterion(fieldVal: string | number | null, criterion: string | number): boolean {
  if (fieldVal === null || fieldVal === undefined) {
    return false;
  }
  if (typeof criterion === 'number') {
    const numVal = typeof fieldVal === 'number' ? fieldVal : Number(fieldVal);
    return !Number.isNaN(numVal) && Math.abs(numVal - criterion) < 1e-9;
  }
  const trimmed = criterion.trim();
  const cmpMatch = /^(>=|<=|!=|<>|==|=|>|<)\s*(-?\d+(?:\.\d+)?)$/.exec(trimmed);
  if (cmpMatch) {
    const op = cmpMatch[1];
    const target = Number(cmpMatch[2]);
    const numVal = typeof fieldVal === 'number' ? fieldVal : Number(fieldVal);
    if (Number.isNaN(numVal)) return false;
    switch (op) {
      case '>=':
        return numVal >= target - 1e-9;
      case '<=':
        return numVal <= target + 1e-9;
      case '>':
        return numVal > target + 1e-9;
      case '<':
        return numVal < target - 1e-9;
      case '==':
      case '=':
        return Math.abs(numVal - target) < 1e-9;
      case '!=':
      case '<>':
        return Math.abs(numVal - target) >= 1e-9;
      default:
        return false;
    }
  }
  return String(fieldVal).trim().toLowerCase() === trimmed.toLowerCase();
}

function evalNodeValue(node: AstNode, ctx: FormulaContext): number | string {
  switch (node.kind) {
    case 'number':
      return node.value;
    case 'string':
      return node.value;
    case 'ident': {
      const name = node.name;
      if (ctx.calcValues && Object.prototype.hasOwnProperty.call(ctx.calcValues, name)) {
        const v = ctx.calcValues[name];
        if (v === null || v === undefined) {
          throw new FormulaError(`Referenced calculation '${name}' has no valid value`);
        }
        return v;
      }
      if (ctx.amounts && Object.prototype.hasOwnProperty.call(ctx.amounts, name)) {
        return ctx.amounts[name] ?? 0;
      }
      if (ctx.processParams && Object.prototype.hasOwnProperty.call(ctx.processParams, name)) {
        return ctx.processParams[name];
      }
      if (ctx.outputs && Object.prototype.hasOwnProperty.call(ctx.outputs, name)) {
        const v = ctx.outputs[name];
        if (v === null || v === undefined) {
          throw new FormulaError(`Output '${name}' is untested`);
        }
        return v;
      }
      if (ctx.variables && Object.prototype.hasOwnProperty.call(ctx.variables, name)) {
        const v = ctx.variables[name];
        if (v === null || v === undefined) {
          throw new FormulaError(`Variable '${name}' is null`);
        }
        return v;
      }
      throw new FormulaError(`Unknown identifier '${name}'`);
    }
    case 'unary': {
      const v = Number(evalNodeValue(node.arg, ctx));
      if (node.op === '+') return +v;
      if (node.op === '-') return -v;
      if (node.op === '!') return v === 0 ? 1 : 0;
      throw new FormulaError(`Unsupported unary operator '${node.op}'`);
    }
    case 'binary': {
      if (node.op === 'AND') {
        const l = Number(evalNodeValue(node.left, ctx));
        if (l === 0) return 0;
        return Number(evalNodeValue(node.right, ctx)) !== 0 ? 1 : 0;
      }
      if (node.op === 'OR') {
        const l = Number(evalNodeValue(node.left, ctx));
        if (l !== 0) return 1;
        return Number(evalNodeValue(node.right, ctx)) !== 0 ? 1 : 0;
      }
      const l = evalNodeValue(node.left, ctx);
      const r = evalNodeValue(node.right, ctx);
      const ln = Number(l);
      const rn = Number(r);
      switch (node.op) {
        case '+':
          return ln + rn;
        case '-':
          return ln - rn;
        case '*':
          return ln * rn;
        case '/':
          if (Math.abs(rn) < 1e-12) {
            throw new FormulaError('Division by zero');
          }
          return ln / rn;
        case '>=':
          return ln >= rn - 1e-12 ? 1 : 0;
        case '<=':
          return ln <= rn + 1e-12 ? 1 : 0;
        case '>':
          return ln > rn + 1e-12 ? 1 : 0;
        case '<':
          return ln < rn - 1e-12 ? 1 : 0;
        case '==':
        case '=':
          if (typeof l === 'string' && typeof r === 'string') {
            return l.toLowerCase() === r.toLowerCase() ? 1 : 0;
          }
          return Math.abs(ln - rn) < 1e-12 ? 1 : 0;
        case '!=':
        case '<>':
          if (typeof l === 'string' && typeof r === 'string') {
            return l.toLowerCase() !== r.toLowerCase() ? 1 : 0;
          }
          return Math.abs(ln - rn) >= 1e-12 ? 1 : 0;
        default:
          throw new FormulaError(`Unsupported binary operator '${node.op}'`);
      }
    }
    case 'call':
      return evalFunctionCall(node.name, node.args, ctx);
  }
}

function evalFunctionCall(name: string, args: AstNode[], ctx: FormulaContext): number {
  const ingredients = ctx.ingredients ?? [];
  const amounts = ctx.amounts ?? {};

  switch (name) {
    case 'SUM': {
      if (args.length === 1 && args[0].kind === 'ident' && args[0].name === 'wt') {
        let total = 0;
        if (ingredients.length > 0) {
          for (const ing of ingredients) {
            const amt = amounts[ing.id];
            if (amt !== null && amt !== undefined) {
              total += amt;
            }
          }
        } else {
          for (const val of Object.values(amounts)) {
            if (val !== null && val !== undefined) {
              total += val;
            }
          }
        }
        return total;
      }
      let total = 0;
      for (const arg of args) {
        total += Number(evalNodeValue(arg, ctx));
      }
      return total;
    }

    case 'SUMIFS': {
      if (args.length < 3 || (args.length - 1) % 2 !== 0) {
        throw new FormulaError('SUMIFS requires (sum_range, range1, criteria1, ...)');
      }
      const sumTarget = args[0].kind === 'ident' ? args[0].name : String(evalNodeValue(args[0], ctx));
      const pairs: Array<{ field: string; crit: string | number }> = [];
      for (let i = 1; i < args.length; i += 2) {
        const rangeNode = args[i];
        const field = rangeNode.kind === 'ident' ? rangeNode.name : String(evalNodeValue(rangeNode, ctx));
        const crit = evalNodeValue(args[i + 1], ctx);
        pairs.push({ field, crit });
      }
      let total = 0;
      for (const ing of ingredients) {
        const amt = amounts[ing.id];
        if (amt === null || amt === undefined) continue;
        let allMatch = true;
        for (const pair of pairs) {
          const fieldVal = getIngredientField(ing, pair.field);
          if (!matchesCriterion(fieldVal, pair.crit)) {
            allMatch = false;
            break;
          }
        }
        if (allMatch) {
          if (sumTarget === 'wt') {
            total += amt;
          } else {
            const attrVal = ing.attributes[sumTarget];
            if (attrVal !== null && attrVal !== undefined) {
              total += amt * attrVal;
            }
          }
        }
      }
      return total;
    }

    case 'WEIGHTED_SUM': {
      if (args.length !== 2) {
        throw new FormulaError('WEIGHTED_SUM requires (wt, attribute_key)');
      }
      const attrNode = args[1];
      const attrKey = attrNode.kind === 'ident' ? attrNode.name : String(evalNodeValue(attrNode, ctx));
      let total = 0;
      for (const ing of ingredients) {
        const amt = amounts[ing.id];
        if (amt === null || amt === undefined || amt === 0) continue;
        const attrVal = ing.attributes[attrKey];
        if (attrVal === null || attrVal === undefined) {
          throw new FormulaError(`Missing attribute '${attrKey}' for ingredient '${ing.name}'`);
        }
        total += amt * attrVal;
      }
      return total;
    }

    case 'WEIGHTED_AVG': {
      if (args.length !== 2) {
        throw new FormulaError('WEIGHTED_AVG requires (wt, attribute_key)');
      }
      const attrNode = args[1];
      const attrKey = attrNode.kind === 'ident' ? attrNode.name : String(evalNodeValue(attrNode, ctx));
      let weightedSum = 0;
      let totalWt = 0;
      for (const ing of ingredients) {
        const amt = amounts[ing.id];
        if (amt === null || amt === undefined || amt === 0) continue;
        const attrVal = ing.attributes[attrKey];
        if (attrVal === null || attrVal === undefined) {
          throw new FormulaError(`Missing attribute '${attrKey}' for ingredient '${ing.name}'`);
        }
        weightedSum += amt * attrVal;
        totalWt += amt;
      }
      if (Math.abs(totalWt) < 1e-12) return 0;
      return weightedSum / totalWt;
    }

    case 'IF': {
      if (args.length !== 3) {
        throw new FormulaError('IF requires (condition, value_if_true, value_if_false)');
      }
      const cond = Number(evalNodeValue(args[0], ctx));
      return Number(evalNodeValue(cond !== 0 ? args[1] : args[2], ctx));
    }

    case 'MIN': {
      if (args.length === 0) throw new FormulaError('MIN requires at least 1 argument');
      const vals = args.map((a) => Number(evalNodeValue(a, ctx)));
      return Math.min(...vals);
    }

    case 'MAX': {
      if (args.length === 0) throw new FormulaError('MAX requires at least 1 argument');
      const vals = args.map((a) => Number(evalNodeValue(a, ctx)));
      return Math.max(...vals);
    }

    case 'AVG': {
      if (args.length === 0) throw new FormulaError('AVG requires at least 1 argument');
      const vals = args.map((a) => Number(evalNodeValue(a, ctx)));
      return vals.reduce((a, b) => a + b, 0) / vals.length;
    }

    case 'ABS': {
      if (args.length !== 1) throw new FormulaError('ABS requires 1 argument');
      return Math.abs(Number(evalNodeValue(args[0], ctx)));
    }

    case 'ROUND': {
      if (args.length < 1 || args.length > 2) throw new FormulaError('ROUND requires (value, [digits])');
      const val = Number(evalNodeValue(args[0], ctx));
      const digits = args.length === 2 ? Math.trunc(Number(evalNodeValue(args[1], ctx))) : 0;
      const factor = Math.pow(10, digits);
      return Math.round((val + Number.EPSILON) * factor) / factor;
    }

    case 'SQRT': {
      if (args.length !== 1) throw new FormulaError('SQRT requires 1 argument');
      const val = Number(evalNodeValue(args[0], ctx));
      if (val < 0) throw new FormulaError('SQRT of negative number');
      return Math.sqrt(val);
    }

    case 'POW': {
      if (args.length !== 2) throw new FormulaError('POW requires (base, exponent)');
      const base = Number(evalNodeValue(args[0], ctx));
      const exp = Number(evalNodeValue(args[1], ctx));
      return Math.pow(base, exp);
    }

    default:
      throw new FormulaError(`Unknown function '${name}'`);
  }
}

export function evaluateFormulaExpression(
  formula: string,
  context: FormulaContext = {},
): ExpressionEvalOutcome {
  try {
    const ast = parseFormulaAst(formula);
    const deps = new Set<string>();
    collectDependencies(ast, deps, context.knownCalcIds);
    const lin = analyzeLinearity(ast, context.calcSolverCompat);
    const raw = evalNodeValue(ast, context);
    const value = typeof raw === 'number' ? raw : Number(raw);
    if (Number.isNaN(value) || !Number.isFinite(value)) {
      return {
        value: null,
        error: 'Formula evaluated to non-finite value',
        dependencies: Array.from(deps).sort(),
        solverCompatible: lin.isLinear,
        incompatibilityReason: lin.reason,
      };
    }
    return {
      value,
      error: null,
      dependencies: Array.from(deps).sort(),
      solverCompatible: lin.isLinear,
      incompatibilityReason: lin.reason,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    let deps: string[] = [];
    let solverCompatible = false;
    let incompatibilityReason: string | null = msg;
    try {
      const ast = parseFormulaAst(formula);
      const depSet = new Set<string>();
      collectDependencies(ast, depSet, context.knownCalcIds);
      deps = Array.from(depSet).sort();
      const lin = analyzeLinearity(ast, context.calcSolverCompat);
      solverCompatible = lin.isLinear;
      incompatibilityReason = lin.reason;
    } catch {
      // parse error itself
    }
    return {
      value: null,
      error: msg,
      dependencies: deps,
      solverCompatible,
      incompatibilityReason,
    };
  }
}

function formatCalcDisplay(value: number | null, unit: string): string {
  if (value === null || Number.isNaN(value)) return '—';
  const rounded = Math.abs(value) < 1e-12 ? 0 : value;
  const formatted =
    unit === 'g/cm³' || unit === 'g/cm3'
      ? rounded.toFixed(4)
      : unit === '$/kg' || unit === '$/kg-PCR'
        ? rounded.toFixed(3)
        : rounded.toFixed(2);
  return unit ? `${formatted} ${unit}` : formatted;
}

function isExperimentRecord(
  source: ExperimentRecord | Record<string, number | null>,
): source is ExperimentRecord {
  return (
    typeof source === 'object' &&
    source !== null &&
    'ingredients' in source &&
    typeof (source as ExperimentRecord).ingredients === 'object' &&
    (source as ExperimentRecord).ingredients !== null
  );
}

export function evaluateProjectCalculations(
  project: ProjectDataset,
  source: ExperimentRecord | Record<string, number | null>,
  processParams?: Record<string, number>,
): Record<string, FormulaEvalResult> {
  const amounts = isExperimentRecord(source) ? source.ingredients : source;
  const proc = isExperimentRecord(source) ? source.processParams : (processParams ?? {});
  const outputs = isExperimentRecord(source) ? source.outputs : undefined;

  const calcMap = new Map<string, CalculationDef>();
  const knownCalcIds = new Set<string>();
  for (const calc of project.calculations) {
    calcMap.set(calc.id, calc);
    knownCalcIds.add(calc.id);
  }

  const astMap = new Map<string, AstNode | null>();
  const parseErrors = new Map<string, string>();
  const depMap = new Map<string, string[]>();

  for (const calc of project.calculations) {
    try {
      const ast = parseFormulaAst(calc.formula);
      astMap.set(calc.id, ast);
      const deps = new Set<string>();
      collectDependencies(ast, deps, knownCalcIds);
      depMap.set(calc.id, Array.from(deps).sort());
    } catch (err) {
      astMap.set(calc.id, null);
      parseErrors.set(calc.id, err instanceof Error ? err.message : String(err));
      depMap.set(calc.id, []);
    }
  }

  // Topological sort with cycle detection (3-color DFS)
  const color = new Map<string, 0 | 1 | 2>();
  const cycleErrors = new Map<string, string>();
  const evalOrder: string[] = [];
  const stack: string[] = [];

  for (const calc of project.calculations) {
    color.set(calc.id, 0);
  }

  function dfs(id: string): boolean {
    color.set(id, 1);
    stack.push(id);
    let hasCycle = false;
    const deps = depMap.get(id) ?? [];
    for (const dep of deps) {
      if (!calcMap.has(dep)) continue;
      const c = color.get(dep) ?? 0;
      if (c === 1) {
        const cycleStart = stack.indexOf(dep);
        const cyclePath = [...stack.slice(cycleStart), dep].join(' -> ');
        const msg = `Circular dependency detected: ${cyclePath}`;
        for (let k = cycleStart; k < stack.length; k += 1) {
          cycleErrors.set(stack[k], msg);
        }
        hasCycle = true;
      } else if (c === 0) {
        if (dfs(dep)) {
          if (!cycleErrors.has(id)) {
            cycleErrors.set(id, cycleErrors.get(dep) ?? `Circular dependency involving '${dep}'`);
          }
          hasCycle = true;
        }
      } else if (cycleErrors.has(dep)) {
        if (!cycleErrors.has(id)) {
          cycleErrors.set(id, cycleErrors.get(dep) ?? `Depends on circular calculation '${dep}'`);
        }
        hasCycle = true;
      }
    }
    stack.pop();
    color.set(id, 2);
    evalOrder.push(id);
    return hasCycle;
  }

  for (const calc of project.calculations) {
    if (color.get(calc.id) === 0) {
      dfs(calc.id);
    }
  }

  const results: Record<string, FormulaEvalResult> = {};
  const calcValues: Record<string, number | null> = {};
  const calcSolverCompat: Record<string, boolean> = {};

  for (const id of evalOrder) {
    const calc = calcMap.get(id)!;
    const deps = depMap.get(id) ?? [];

    if (cycleErrors.has(id)) {
      const errMsg = cycleErrors.get(id)!;
      calcValues[id] = null;
      calcSolverCompat[id] = false;
      results[id] = {
        calcId: id,
        value: null,
        display: 'ERR',
        error: errMsg,
        dependencies: deps,
        solverCompatible: false,
        incompatibilityReason: errMsg,
      };
      continue;
    }

    if (parseErrors.has(id)) {
      const errMsg = parseErrors.get(id)!;
      calcValues[id] = null;
      calcSolverCompat[id] = false;
      results[id] = {
        calcId: id,
        value: null,
        display: 'ERR',
        error: errMsg,
        dependencies: deps,
        solverCompatible: false,
        incompatibilityReason: errMsg,
      };
      continue;
    }

    const outcome = evaluateFormulaExpression(calc.formula, {
      ingredients: project.ingredients,
      amounts,
      processParams: proc,
      outputs,
      calcValues,
      knownCalcIds,
      calcSolverCompat,
    });

    const isCompatible =
      calc.calcType !== 'composite' &&
      calc.solverCompatible &&
      outcome.solverCompatible;

    let incompatibilityReason = outcome.incompatibilityReason;
    if (!isCompatible && !incompatibilityReason) {
      incompatibilityReason = `Calculation '${calc.label}' (${calc.calcType}) is not linear/solver-compatible.`;
    }

    calcValues[id] = outcome.value;
    calcSolverCompat[id] = isCompatible;

    results[id] = {
      calcId: id,
      value: outcome.value,
      display: outcome.error ? 'ERR' : formatCalcDisplay(outcome.value, calc.unit),
      error: outcome.error,
      dependencies: deps,
      solverCompatible: isCompatible,
      incompatibilityReason: isCompatible ? null : incompatibilityReason,
    };
  }

  return results;
}
