import type {
  ChannelDataType,
  CurveSeries,
  DeterministicParserSpec,
  InstrumentParseResult,
  InstrumentParseWarning,
  ParsedColumnProfile,
  ParsedInstrumentRow,
  ProjectDataset,
} from './types';

interface DelimiterCandidate {
  char: string;
  name: string;
}

const DELIMITERS: DelimiterCandidate[] = [
  { char: ';', name: 'semicolon' },
  { char: ',', name: 'comma' },
  { char: '\t', name: 'tab' },
  { char: '|', name: 'pipe' },
];

const MISSING_TOKENS = new Set(['', '-', '--', 'na', 'n/a', 'nan', 'null', 'nd', 'none']);

const FIELD_SYNONYMS: Record<string, string[]> = {
  mfi: ['mfi', 'melt', 'flow', 'meltflow', 'index', '190c', 'mi'],
  dart_impact: ['dart', 'impact', 'f50', 'drop', 'grams'],
  haze: ['haze', 'clarity', 'turbidity', 'optical'],
  melt_temp: ['melt', 'temp', 'temperature', 'extruder', 'die'],
  dropping_point: ['dropping', 'drop', 'point', 'dp'],
  worked_pen: ['worked', 'pen', 'penetration', 'cone'],
  oxidation_h: ['oxidation', 'rpvot', 'oitt', 'stability'],
  cook_temp: ['cook', 'temp', 'temperature', 'kettle'],
  voc_g_l: ['voc', 'volatile', 'organic'],
  contrast_ratio: ['contrast', 'opacity', 'hiding', 'ratio'],
  scrub_cycles: ['scrub', 'abrasion', 'cycles', 'd2486'],
  grind_rpm: ['grind', 'rpm', 'cowles', 'speed', 'dispersion'],
};

const IDENTIFIER_HINTS = ['exp', 'experiment', 'sample', 'batch', 'code', 'run', 'formulation', 'id', 'name'];
const CURVE_X_HINTS = ['freq', 'frequency', 'shear', 'rate', 'time', 'strain', 'wavelength', 'angle', 'rpm'];

function splitDelimitedLine(line: string, delimiter: string): string[] {
  const result: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && i + 1 < line.length && line[i + 1] === '"') {
        current += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === delimiter && !inQuotes) {
      result.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  result.push(current.trim());
  return result;
}

function isExplicitCommentOrMeta(line: string): boolean {
  const trimmed = line.trim();
  return (
    trimmed.length === 0 ||
    trimmed.startsWith('#') ||
    trimmed.startsWith('//') ||
    trimmed.startsWith('---')
  );
}

function tokenizeHeader(header: string): string[] {
  // Split camelCase and delimiters, strip units in parens
  const withoutParens = header.replace(/\([^)]*\)/g, ' ');
  const spaced = withoutParens.replace(/([a-z])([A-Z])/g, '$1 $2');
  return spaced
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((t) => t.length > 0);
}

function extractHeaderUnit(header: string): string | null {
  const parenMatch = /\(([^)]+)\)/.exec(header);
  if (parenMatch) {
    return parenMatch[1].trim();
  }
  const lower = header.toLowerCase();
  if (lower.endsWith('_grams') || lower.endsWith('_g')) return 'g';
  if (lower.endsWith('_pct') || lower.endsWith('_percent')) return '%';
  if (lower.endsWith('_hz')) return 'Hz';
  if (lower.endsWith('_c') || lower.endsWith('_degc')) return '°C';
  return null;
}

interface ParsedCell {
  isNull: boolean;
  numericValue: number | null;
  censoredFlag: string | null;
  unit: string | null;
  isEuroDecimal: boolean;
  raw: string;
}

function parseCell(rawCell: string, preferEuroDecimal: boolean): ParsedCell {
  const trimmed = rawCell.trim();
  if (MISSING_TOKENS.has(trimmed.toLowerCase())) {
    return {
      isNull: true,
      numericValue: null,
      censoredFlag: null,
      unit: null,
      isEuroDecimal: false,
      raw: trimmed,
    };
  }

  let working = trimmed;
  let censoredOp: string | null = null;
  const censorMatch = /^([<>]=?)\s*(.+)$/.exec(working);
  if (censorMatch) {
    censoredOp = censorMatch[1];
    working = censorMatch[2].trim();
  }

  const numUnitMatch =
    /^([+-]?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?)(?:\s*([a-zA-Z%°µμ][a-zA-Z0-9/%°µμ*._^-]*(?:\s*\/\s*[a-zA-Z0-9._^-]+)?))?$/.exec(
      working,
    );
  if (!numUnitMatch) {
    return {
      isNull: false,
      numericValue: null,
      censoredFlag: null,
      unit: null,
      isEuroDecimal: false,
      raw: trimmed,
    };
  }

  const numStr = numUnitMatch[1];
  const unit = numUnitMatch[2] ? numUnitMatch[2].trim() : null;
  const hasComma = numStr.includes(',');
  const hasDot = numStr.includes('.');

  let isEuroDecimal = false;
  let normalizedNumStr = numStr;
  if (hasComma && !hasDot) {
    const afterComma = numStr.split(',')[1] ?? '';
    if (preferEuroDecimal || afterComma.length !== 3) {
      isEuroDecimal = true;
      normalizedNumStr = numStr.replace(',', '.');
    } else {
      normalizedNumStr = numStr.replace(',', '');
    }
  }

  const val = Number(normalizedNumStr);
  if (Number.isNaN(val)) {
    return {
      isNull: false,
      numericValue: null,
      censoredFlag: null,
      unit,
      isEuroDecimal,
      raw: trimmed,
    };
  }

  const censoredFlag = censoredOp ? `${censoredOp}${normalizedNumStr}` : null;
  return {
    isNull: false,
    numericValue: val,
    censoredFlag,
    unit,
    isEuroDecimal,
    raw: trimmed,
  };
}

function scoreDelimiter(lines: string[], delim: string): {
  score: number;
  headerIndex: number;
  modeCols: number;
} {
  const nonCommentIndices: number[] = [];
  for (let i = 0; i < lines.length; i += 1) {
    if (!isExplicitCommentOrMeta(lines[i])) {
      nonCommentIndices.push(i);
    }
  }
  if (nonCommentIndices.length === 0) {
    return { score: -100, headerIndex: 0, modeCols: 1 };
  }

  const counts = nonCommentIndices.map((idx) => splitDelimitedLine(lines[idx], delim).length);
  const firstMultiPos = counts.findIndex((c) => c >= 2);
  if (firstMultiPos === -1) {
    return { score: -100, headerIndex: nonCommentIndices[0], modeCols: 1 };
  }

  const bodyCounts = counts.slice(firstMultiPos);
  const freq = new Map<number, number>();
  for (const c of bodyCounts) {
    if (c >= 2) {
      freq.set(c, (freq.get(c) ?? 0) + 1);
    }
  }

  let modeCols = 2;
  let maxFreq = 0;
  for (const [cols, f] of freq.entries()) {
    if (f > maxFreq || (f === maxFreq && cols > modeCols)) {
      maxFreq = f;
      modeCols = cols;
    }
  }

  const consistency = maxFreq / Math.max(1, bodyCounts.length);
  const headerIdx = nonCommentIndices[firstMultiPos];
  const headerColCount = counts[firstMultiPos];
  const firstLineColCount = counts[0];

  let score = consistency * 10 + Math.min(modeCols, 12) * 0.4;
  if (headerColCount === modeCols) {
    score += 4;
  }
  // Penalize comma delimiter if first non-comment line only has 1 column while containing semicolons/tabs/pipes
  if (firstLineColCount === 1 && firstMultiPos > 0) {
    score -= 9;
  }
  if (delim === ',') {
    const headerLine = lines[nonCommentIndices[0]];
    if (headerLine.includes(';') || headerLine.includes('\t') || headerLine.includes('|')) {
      score -= 8;
    }
  }

  return { score, headerIndex: headerIdx, modeCols };
}

function mapHeaderToProjectField(
  header: string,
  detectedType: ChannelDataType,
  project?: ProjectDataset,
): { fieldId: string | null; fieldLabel: string | null; confidence: number } {
  if (detectedType === 'identifier') {
    return { fieldId: 'experiment_name', fieldLabel: 'Experiment Name', confidence: 0.98 };
  }
  if (detectedType === 'curve_x' || detectedType === 'curve_y' || !project) {
    return { fieldId: null, fieldLabel: null, confidence: 0 };
  }

  const headerTokens = tokenizeHeader(header);
  const headerLower = header.toLowerCase().replace(/\([^)]*\)/g, '').trim();

  const candidates: Array<{ id: string; label: string; tokens: Set<string> }> = [];
  for (const out of project.outputs) {
    const toks = new Set<string>([
      ...tokenizeHeader(out.id),
      ...tokenizeHeader(out.label),
      ...(FIELD_SYNONYMS[out.id] ?? []),
    ]);
    candidates.push({ id: out.id, label: out.label, tokens: toks });
  }
  for (const param of project.processParams) {
    const toks = new Set<string>([
      ...tokenizeHeader(param.id),
      ...tokenizeHeader(param.name),
      ...(FIELD_SYNONYMS[param.id] ?? []),
    ]);
    candidates.push({ id: param.id, label: param.name, tokens: toks });
  }

  let bestId: string | null = null;
  let bestLabel: string | null = null;
  let bestScore = 0;

  for (const cand of candidates) {
    if (headerLower === cand.id.toLowerCase() || headerLower === cand.label.toLowerCase()) {
      return { fieldId: cand.id, fieldLabel: cand.label, confidence: 1.0 };
    }
    let overlap = 0;
    for (const tok of headerTokens) {
      if (cand.tokens.has(tok)) {
        overlap += 1;
      } else {
        // Substring check for compound tokens like "meltflow"
        for (const ctok of cand.tokens) {
          if (ctok.length >= 3 && (tok.includes(ctok) || ctok.includes(tok))) {
            overlap += 0.7;
            break;
          }
        }
      }
    }
    if (overlap === 0) continue;
    const baseTokens = tokenizeHeader(cand.label).length;
    const score = Math.min(0.96, overlap / Math.max(1, Math.min(headerTokens.length, baseTokens) + 0.35));
    if (score > bestScore) {
      bestScore = score;
      bestId = cand.id;
      bestLabel = cand.label;
    }
  }

  if (bestScore >= 0.35 && bestId) {
    return {
      fieldId: bestId,
      fieldLabel: bestLabel,
      confidence: Math.round(bestScore * 100) / 100,
    };
  }
  return { fieldId: null, fieldLabel: null, confidence: 0 };
}

export function parseInstrumentExport(
  rawText: string,
  project?: ProjectDataset,
): InstrumentParseResult {
  const normalizedText = rawText.replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const allLines = normalizedText.split('\n');
  while (allLines.length > 0 && allLines[allLines.length - 1].trim() === '') {
    allLines.pop();
  }

  const warnings: InstrumentParseWarning[] = [];

  if (allLines.length === 0) {
    const emptySpec: DeterministicParserSpec = {
      version: '1.0',
      delimiter: ',',
      decimalSeparator: '.',
      preambleLinesSkipped: 0,
      hasCurveData: false,
      columnMappings: {},
    };
    return {
      delimiter: ',',
      delimiterName: 'comma',
      decimalSeparator: '.',
      preambleLines: [],
      headerRowIndex: 0,
      singleChannelAvoided: false,
      columns: [],
      rows: [],
      curves: [],
      warnings: [{ code: 'EMPTY_INPUT', severity: 'error', message: 'Empty instrument export text.' }],
      parserSpec: emptySpec,
      sdkSnippet: '# Empty instrument export',
    };
  }

  // 1. Score all candidate delimiters
  let winningDelim = DELIMITERS[1]; // default comma
  let winningScore = -Infinity;
  let headerRowIndex = 0;

  for (const cand of DELIMITERS) {
    const res = scoreDelimiter(allLines, cand.char);
    if (res.score > winningScore) {
      winningScore = res.score;
      winningDelim = cand;
      headerRowIndex = res.headerIndex;
    }
  }

  const preambleLines: string[] = [];
  for (let i = 0; i < headerRowIndex; i += 1) {
    const trimmed = allLines[i].trim();
    if (trimmed.length > 0) {
      preambleLines.push(trimmed);
    }
  }

  const headerLine = allLines[headerRowIndex] ?? '';
  const headers = splitDelimitedLine(headerLine, winningDelim.char);
  const naiveCommaHeaderCols = splitDelimitedLine(headerLine, ',').length;
  const singleChannelAvoided = winningDelim.char !== ',' && naiveCommaHeaderCols <= 1;

  if (singleChannelAvoided) {
    warnings.push({
      code: 'SINGLE_CHANNEL_AVOIDED',
      severity: 'info',
      message: `Detected ${winningDelim.name} delimiter (${headers.length} channels); avoided naive comma-CSV 'single channel error' on header row.`,
    });
  }

  // 2. Parse raw data rows
  const rawDataRows: Array<{ lineNum: number; cells: string[] }> = [];
  for (let i = headerRowIndex + 1; i < allLines.length; i += 1) {
    const line = allLines[i];
    if (isExplicitCommentOrMeta(line)) continue;
    const cells = splitDelimitedLine(line, winningDelim.char);
    if (cells.every((c) => c === '')) continue;
    while (cells.length < headers.length) {
      cells.push('');
    }
    rawDataRows.push({ lineNum: i + 1, cells });
  }

  // 3. Detect decimal separator globally
  let euroHits = 0;
  let dotHits = 0;
  const euroRegex = /^[<>]?=?\s*[+-]?\d+,\d+(?:\s*[a-zA-Z%°µμ/0-9*._^-]+)?$/;
  const dotRegex = /^[<>]?=?\s*[+-]?\d+\.\d+(?:\s*[a-zA-Z%°µμ/0-9*._^-]+)?$/;

  for (const row of rawDataRows) {
    for (const cell of row.cells) {
      const t = cell.trim();
      if (euroRegex.test(t)) euroHits += 1;
      if (dotRegex.test(t)) dotHits += 1;
    }
  }
  const decimalSeparator: '.' | ',' =
    euroHits > dotHits || (winningDelim.char === ';' && euroHits > 0) ? ',' : '.';

  if (decimalSeparator === ',') {
    warnings.push({
      code: 'EURO_DECIMAL_NORMALIZED',
      severity: 'info',
      message: `Normalized ${euroHits} European comma-decimal reading(s) to standard '.' floats.`,
    });
  }

  // 4. Parse all cells per column
  const parsedGrid: ParsedCell[][] = rawDataRows.map((r) =>
    r.cells.slice(0, headers.length).map((c) => parseCell(c, decimalSeparator === ',')),
  );

  // Identify the experiment identifier column
  let idColIndex = -1;
  for (let colIdx = 0; colIdx < headers.length; colIdx += 1) {
    const tokens = tokenizeHeader(headers[colIdx]);
    const numericCount = parsedGrid.filter((r) => r[colIdx].numericValue !== null).length;
    const nonNullCount = parsedGrid.filter((r) => !r[colIdx].isNull).length;
    const hasIdHint = tokens.some((t) => IDENTIFIER_HINTS.includes(t));
    if (hasIdHint && numericCount < nonNullCount) {
      idColIndex = colIdx;
      break;
    }
  }
  if (idColIndex === -1) {
    // Fallback: first non-numeric column
    for (let colIdx = 0; colIdx < headers.length; colIdx += 1) {
      const numericCount = parsedGrid.filter((r) => r[colIdx].numericValue !== null).length;
      const nonNullCount = parsedGrid.filter((r) => !r[colIdx].isNull).length;
      if (nonNullCount > 0 && numericCount === 0) {
        idColIndex = colIdx;
        break;
      }
    }
  }
  if (idColIndex === -1) idColIndex = 0;

  // 5. Check for Curve vs Duplicate rows
  const expRowIndices = new Map<string, number[]>();
  for (let r = 0; r < rawDataRows.length; r += 1) {
    const expName = (rawDataRows[r].cells[idColIndex] ?? '').trim() || `Row-${r + 1}`;
    const list = expRowIndices.get(expName) ?? [];
    list.push(r);
    expRowIndices.set(expName, list);
  }

  const hasRepeatedExps = Array.from(expRowIndices.values()).some((idxs) => idxs.length >= 2);
  let curveXColIndex = -1;
  const curveYColIndices = new Set<number>();

  if (hasRepeatedExps) {
    // Look for a Curve X axis column (frequency, shear rate, time, etc.) with distinct values per repeated experiment
    for (let colIdx = 0; colIdx < headers.length; colIdx += 1) {
      if (colIdx === idColIndex) continue;
      const tokens = tokenizeHeader(headers[colIdx]);
      const isXHint = tokens.some((t) => CURVE_X_HINTS.includes(t));
      if (!isXHint) continue;

      let variesInGroups = true;
      for (const idxs of expRowIndices.values()) {
        if (idxs.length < 2) continue;
        const vals = idxs
          .map((r) => parsedGrid[r][colIdx].numericValue)
          .filter((v): v is number => v !== null);
        const uniqueCount = new Set(vals).size;
        if (uniqueCount < 2) {
          variesInGroups = false;
          break;
        }
      }
      if (variesInGroups) {
        curveXColIndex = colIdx;
        break;
      }
    }

    if (curveXColIndex !== -1) {
      for (let colIdx = 0; colIdx < headers.length; colIdx += 1) {
        if (colIdx === idColIndex || colIdx === curveXColIndex) continue;
        // A numeric column whose values vary across repeated rows of the same experiment is a Curve Y channel
        let varies = false;
        for (const idxs of expRowIndices.values()) {
          if (idxs.length < 2) continue;
          const vals = idxs
            .map((r) => parsedGrid[r][colIdx].numericValue)
            .filter((v): v is number => v !== null);
          if (new Set(vals).size >= 2) {
            varies = true;
            break;
          }
        }
        if (varies) {
          curveYColIndices.add(colIdx);
        }
      }
    }
  }

  const hasCurveData = curveXColIndex !== -1 && curveYColIndices.size > 0;

  // 6. Build column profiles
  const columns: ParsedColumnProfile[] = [];
  for (let colIdx = 0; colIdx < headers.length; colIdx += 1) {
    const rawHeader = headers[colIdx];
    let numericCount = 0;
    let nonNullCount = 0;
    let censoredCount = 0;
    let euroDecimalCount = 0;
    let nullCount = 0;
    let detectedUnit = extractHeaderUnit(rawHeader);
    const sampleValues: string[] = [];

    for (let r = 0; r < parsedGrid.length; r += 1) {
      const cell = parsedGrid[r][colIdx];
      if (sampleValues.length < 4 && cell.raw !== '') {
        sampleValues.push(cell.raw);
      }
      if (cell.isNull) {
        nullCount += 1;
      } else {
        nonNullCount += 1;
        if (cell.numericValue !== null) numericCount += 1;
        if (cell.censoredFlag) censoredCount += 1;
        if (cell.isEuroDecimal) euroDecimalCount += 1;
        if (!detectedUnit && cell.unit) {
          detectedUnit = cell.unit;
        }
      }
    }

    let detectedType: ChannelDataType = 'text';
    if (colIdx === idColIndex) {
      detectedType = 'identifier';
    } else if (colIdx === curveXColIndex) {
      detectedType = 'curve_x';
    } else if (curveYColIndices.has(colIdx)) {
      detectedType = 'curve_y';
    } else if (nonNullCount > 0 && numericCount >= Math.ceil(nonNullCount * 0.5)) {
      detectedType = 'numeric';
    }

    const mapped = mapHeaderToProjectField(rawHeader, detectedType, project);

    columns.push({
      rawHeader,
      index: colIdx,
      detectedType,
      mappedFieldId: mapped.fieldId,
      mappedFieldLabel: mapped.fieldLabel,
      confidence: mapped.confidence,
      detectedUnit,
      censoredCount,
      euroDecimalCount,
      nullCount,
      sampleValues,
    });
  }

  // 7. Build experiment lookup map
  const expLookup = new Map<string, string>();
  if (project) {
    for (const exp of project.experiments) {
      expLookup.set(exp.name.trim().toLowerCase(), exp.id);
      expLookup.set(exp.id.trim().toLowerCase(), exp.id);
    }
  }

  // 8. Build ParsedInstrumentRow[] and CurveSeries[]
  const rows: ParsedInstrumentRow[] = [];
  const curves: CurveSeries[] = [];

  if (hasCurveData) {
    const xLabel = headers[curveXColIndex];
    for (const [expName, idxs] of expRowIndices.entries()) {
      for (const yColIdx of curveYColIndices) {
        const points: Array<{ x: number; y: number }> = [];
        for (const r of idxs) {
          const xVal = parsedGrid[r][curveXColIndex].numericValue;
          const yVal = parsedGrid[r][yColIdx].numericValue;
          if (xVal !== null && yVal !== null) {
            points.push({ x: xVal, y: yVal });
          }
        }
        curves.push({
          experimentName: expName,
          xLabel,
          yLabel: headers[yColIdx],
          points,
        });
      }

      // One aggregated scalar row per experiment for non-curve numeric columns
      const firstIdx = idxs[0];
      const values: Record<string, number | null> = {};
      const censoredFlags: Record<string, string> = {};
      const rowWarnings: string[] = [];

      for (const col of columns) {
        if (col.detectedType !== 'numeric') continue;
        const fieldKey = col.mappedFieldId ?? col.rawHeader;
        const cell = parsedGrid[firstIdx][col.index];
        values[fieldKey] = cell.numericValue;
        if (cell.censoredFlag) {
          censoredFlags[fieldKey] = cell.censoredFlag;
        }
      }

      rows.push({
        rowNumber: rawDataRows[firstIdx].lineNum,
        experimentName: expName,
        matchedExperimentId: expLookup.get(expName.toLowerCase()) ?? null,
        values,
        censoredFlags,
        warnings: rowWarnings,
      });
    }

    warnings.push({
      code: 'CURVE_DATA_DETECTED',
      severity: 'info',
      message: `Extracted ${curves.length} curve series across ${expRowIndices.size} experiment(s) (${xLabel} vs ${Array.from(curveYColIndices).map((i) => headers[i]).join(', ')}).`,
    });
  } else {
    const seenExpNames = new Set<string>();
    for (let r = 0; r < rawDataRows.length; r += 1) {
      const expName = (rawDataRows[r].cells[idColIndex] ?? '').trim() || `Row-${r + 1}`;
      const expKey = expName.toLowerCase();
      const values: Record<string, number | null> = {};
      const censoredFlags: Record<string, string> = {};
      const rowWarnings: string[] = [];

      if (seenExpNames.has(expKey)) {
        const msg = `Duplicate experiment row detected for '${expName}' (line ${rawDataRows[r].lineNum}).`;
        rowWarnings.push(msg);
        warnings.push({
          code: 'DUPLICATE_EXPERIMENT_ROW',
          severity: 'warning',
          message: msg,
        });
      }
      seenExpNames.add(expKey);

      for (const col of columns) {
        if (col.detectedType !== 'numeric') continue;
        const fieldKey = col.mappedFieldId ?? col.rawHeader;
        const cell = parsedGrid[r][col.index];
        values[fieldKey] = cell.numericValue;
        if (cell.isNull) {
          const msg = `Missing/NaN value for '${col.rawHeader}' on '${expName}' (line ${rawDataRows[r].lineNum}).`;
          rowWarnings.push(msg);
          warnings.push({
            code: 'MISSING_VALUE',
            severity: 'warning',
            message: msg,
          });
        }
        if (cell.censoredFlag) {
          censoredFlags[fieldKey] = cell.censoredFlag;
          rowWarnings.push(`Censored reading '${cell.censoredFlag}' preserved on '${col.rawHeader}'.`);
        }
      }

      rows.push({
        rowNumber: rawDataRows[r].lineNum,
        experimentName: expName,
        matchedExperimentId: expLookup.get(expKey) ?? null,
        values,
        censoredFlags,
        warnings: rowWarnings,
      });
    }
  }

  // 9. Build deterministic parser spec JSON and SDK snippet
  const columnMappings: DeterministicParserSpec['columnMappings'] = {};
  for (const col of columns) {
    columnMappings[col.rawHeader] = {
      targetField: col.mappedFieldId,
      type: col.detectedType,
      unit: col.detectedUnit,
    };
  }

  const parserSpec: DeterministicParserSpec = {
    version: '1.0',
    delimiter: winningDelim.char,
    decimalSeparator,
    preambleLinesSkipped: preambleLines.length,
    hasCurveData,
    columnMappings,
  };

  const projectSlug = project?.id ?? 'formulation-project';
  const sdkSnippet = [
    'from pathlib import Path',
    'from uncountable_sdk import UncountableClient  # UncountablePythonSDK v0.0.217',
    '',
    '# Note: explicitly expand ~ because SDK v0.0.217 invoke_uploader passes raw path strings',
    `export_path = Path("~/lab_exports/${projectSlug}_export.csv").expanduser().resolve()`,
    '',
    'client = UncountableClient.from_env()',
    'response = client.invoke_uploader(',
    `    project_ref="${projectSlug}",`,
    '    file_path=str(export_path),',
    `    delimiter=${JSON.stringify(winningDelim.char)},`,
    `    decimal_separator=${JSON.stringify(decimalSeparator)},`,
    `    skip_preamble_lines=${preambleLines.length},`,
    `    curve_mode=${hasCurveData ? 'True' : 'False'},`,
    ')',
  ].join('\n');

  return {
    delimiter: winningDelim.char,
    delimiterName: winningDelim.name,
    decimalSeparator,
    preambleLines,
    headerRowIndex,
    singleChannelAvoided,
    columns,
    rows,
    curves,
    warnings,
    parserSpec,
    sdkSnippet,
  };
}
