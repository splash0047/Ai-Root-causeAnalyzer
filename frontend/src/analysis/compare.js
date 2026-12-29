// Descriptive effect sizes. Thresholds are review rules, not significance tests.
export const rules = {
  shift: 0.2,
  missing: 0.05,
  accuracy: 0.05,
  minRows: 30,
  minCoverage: 0.8,
  coverageDrop: 0.1,
  minGroup: 20,
  excessError: 0.1,
}

const number = (value) =>
  /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(value) && Number.isFinite(Number(value))
const ascending = (a, b) => a - b
const unique = (values) => [...new Set(values)]
const at = (sorted, q) => sorted[Math.floor((sorted.length - 1) * q)]
const crosses = (value, threshold) => value + 1e-12 >= threshold

// Advance past ties in both empirical CDFs before measuring their distance.
export function ksDistance(a, b) {
  let i = 0,
    j = 0,
    max = 0
  while (i < a.length || j < b.length) {
    const x = Math.min(a[i] ?? Infinity, b[j] ?? Infinity)
    while (a[i] === x) i++
    while (b[j] === x) j++
    max = Math.max(max, Math.abs(i / a.length - j / b.length))
  }
  return max
}

function frequencies(values) {
  const counts = new Map()
  for (const v of values) counts.set(v, (counts.get(v) || 0) + 1)
  return counts
}

function classify(data, prediction, label) {
  const p = data.headers.indexOf(prediction)
  const l = data.headers.indexOf(label)
  if (p < 0 || l < 0 || p === l) throw Error('Choose two distinct columns present in both files.')
  if (data.rows.some((row) => number(row[p]) && +row[p] > 0 && +row[p] < 1)) {
    throw Error('Prediction appears to contain probabilities. Export class labels instead.')
  }
  const errors = data.rows.map((row) => (row[p] && row[l] ? Number(row[p] !== row[l]) : null))
  const scored = errors.filter((x) => x !== null)
  if (!scored.length) throw Error('Each file needs at least one complete prediction and label pair.')
  const mistakes = scored.reduce((sum, x) => sum + x, 0)
  return { errors, metrics: { scored: scored.length, mistakes, accuracy: 1 - mistakes / scored.length } }
}

function summarize(groups, errors) {
  const totals = new Map()
  groups.forEach((key, i) => {
    const group = totals.get(key) || { rows: 0, scored: 0, mistakes: 0 }
    group.rows++
    if (errors && errors[i] !== null) {
      group.scored++
      group.mistakes += errors[i]
    }
    totals.set(key, group)
  })
  return totals
}

// Groups use the same reference cuts for both windows. Only compare error
// rates where both groups have enough labeled observations.
function breakdown(a, b, errors, describe) {
  const before = summarize(a, errors?.[0])
  const after = summarize(b, errors?.[1])
  const empty = { rows: 0, scored: 0, mistakes: 0 }
  return unique([...before.keys(), ...after.keys()])
    .sort(ascending)
    .map((key) => {
      const x = before.get(key) || empty
      const y = after.get(key) || empty
      const change =
        Math.min(x.scored, y.scored) >= rules.minGroup
          ? y.mistakes / y.scored - x.mistakes / x.scored
          : null
      return { group: describe(key), before: x, after: y, change }
    })
}

function profile(data, field) {
  const index = data.headers.indexOf(field)
  if (index < 0) return null
  const raw = data.rows.map((row) => row[index])
  const values = raw.filter(Boolean)
  const type = !values.length ? 'empty' : values.every(number) ? 'numeric' : 'category'
  return { raw, values, type, missing: 1 - values.length / raw.length }
}

// Test common unit mistakes against the whole distribution. A closer match
// is a lead for the pipeline owner, never an automatic correction.
function scaleHint(x, y, distance) {
  const factors = [0.001, 0.01, 0.1, 10, 100, 1000]
  for (const factor of factors) {
    if (
      ![0.25, 0.5, 0.75].every((q) => {
        const ratio = at(y, q) / at(x, q)
        return Math.abs(ratio / factor - 1) <= 0.05
      })
    )
      continue
    const corrected = y.map((v) => v / factor)
    if (!corrected.every(Number.isFinite)) continue
    const residual = ksDistance(x, corrected)
    if (residual < rules.shift && distance - residual >= 0.15) return { factor, residual }
  }
  return null
}

function inspect(name, a, b, errors, spikeThreshold) {
  const field = {
    name,
    type: a?.type || b.type,
    before: a?.missing ?? null,
    after: b?.missing ?? null,
    distance: null,
    flags: [],
    groups: [],
    skipped: null,
  }
  if (!a || !b) {
    field.flags.push(a ? 'Removed' : 'Added')
    return field
  }
  if (crosses(b.missing - a.missing, rules.missing)) field.flags.push('More blanks')
  const n = Math.min(a.values.length, b.values.length)
  if (!n) {
    field.skipped = 'At least one column is entirely blank.'
    if (a.type !== b.type) field.flags.push(b.type === 'empty' ? 'Empty' : 'Populated')
    return field
  }
  if (a.type !== b.type) {
    field.flags.push('Type change')
    field.skipped = `Inferred type changed from ${a.type} to ${b.type}.`
    return field
  }
  if (n < rules.minRows) field.skipped = 'Fewer than 30 nonblank values in at least one file.'
  if (a.type === 'numeric') {
    const x = a.values.map(Number).sort(ascending)
    const y = b.values.map(Number).sort(ascending)
    field.medians = [at(x, 0.5), at(y, 0.5)]
    if (!field.skipped) field.distance = ksDistance(x, y)
    if (field.distance >= rules.shift) {
      field.scale = scaleHint(x, y, field.distance)
      if (field.scale) field.flags.push('Possible unit change')
    }
    const cuts = unique([0.25, 0.5, 0.75].map((q) => at(x, q)))
    const bin = (v) => (!v ? -1 : cuts.filter((c) => Number(v) > c).length)
    function describe(i) {
      if (i === -1) return 'Blank'
      if (i === 0) return `≤ ${cuts[0]}`
      if (i === cuts.length) return `> ${cuts.at(-1)}`
      return `(${cuts[i - 1]}, ${cuts[i]}]`
    }
    field.groups = breakdown(a.raw.map(bin), b.raw.map(bin), errors, describe)
  } else {
    const x = frequencies(a.values)
    const y = frequencies(b.values)
    const keys = unique([...x.keys(), ...y.keys()])
    if (keys.length > Math.min(50, n / 5)) {
      field.skipped = 'Too many distinct categories for the sample size. Check for IDs or free text.'
      return field
    }
    if (!field.skipped) {
      field.distance =
        keys.reduce(
          (total, key) =>
            total + Math.abs((x.get(key) || 0) / a.values.length - (y.get(key) || 0) / b.values.length),
          0,
        ) / 2
    }
    const bin = (v) => keys.indexOf(v)
    field.groups = breakdown(a.raw.map(bin), b.raw.map(bin), errors, (i) =>
      i < 0 ? 'Blank' : JSON.stringify(keys[i]),
    )
  }
  if (field.distance !== null && crosses(field.distance, rules.shift)) field.flags.push('Shift')
  for (const group of field.groups) {
    group.spike = group.change !== null && crosses(group.change, spikeThreshold)
  }
  field.spikes = field.groups.filter((g) => g.spike).length
  return field
}

export function compare(baseline, current, { prediction = '', label = '' } = {}) {
  const data = [baseline, current]
  const scored = prediction || label ? data.map((d) => classify(d, prediction, label)) : null
  const performance = scored?.map((s) => s.metrics) ?? null
  const names = unique(data.flatMap((d) => d.headers)).filter((n) => n !== prediction && n !== label)
  const spikeThreshold =
    rules.excessError +
    (performance ? Math.max(0, performance[0].accuracy - performance[1].accuracy) : 0)
  const fields = names.map((name) =>
    inspect(
      name,
      profile(baseline, name),
      profile(current, name),
      scored?.map((s) => s.errors),
      spikeThreshold,
    ),
  )
  fields.sort(
    (a, b) =>
      Number(!!b.scale) - Number(!!a.scale) ||
      b.flags.length - a.flags.length ||
      (b.spikes || 0) - (a.spikes || 0) ||
      (b.distance ?? -1) - (a.distance ?? -1),
  )
  const regression =
    performance && crosses(performance[0].accuracy - performance[1].accuracy, rules.accuracy)
  const flagged = fields.filter((f) => f.flags.length).length
  const spikes = fields.reduce((total, f) => total + (f.spikes || 0), 0)
  const skipped = fields.filter((f) => f.skipped).length
  const smallSample = data.some((d, i) => (performance?.[i].scored ?? d.rows.length) < rules.minRows)
  const coverage = performance?.map((m, i) => m.scored / data[i].rows.length) ?? null
  const coverageDrop = coverage && crosses(coverage[0] - coverage[1], rules.coverageDrop)
  const lowCoverage = coverage?.some((c) => c < rules.minCoverage) ?? false
  const status =
    coverageDrop || regression || flagged || spikes
      ? 'Review'
      : skipped || smallSample || lowCoverage || !fields.length
        ? 'Limited'
        : 'Stable'
  return {
    version: 1,
    status,
    rules,
    rows: data.map((d) => d.rows.length),
    prediction,
    label,
    performance,
    coverage,
    lowCoverage,
    coverageDrop: Boolean(coverageDrop),
    regression: Boolean(regression),
    smallSample,
    flagged,
    spikes,
    skipped,
    fields,
  }
}
