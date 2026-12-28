import test from 'node:test'
import assert from 'node:assert/strict'
import { decode, parseCSV } from '../src/analysis/csv.js'
import { compare, ksDistance } from '../src/analysis/compare.js'

const batch = (header, row, n = 100) =>
  parseCSV([header, ...Array.from({ length: n }, (_, i) => row(i))].join('\n'))
const labels = { prediction: 'pred', label: 'actual' }

test('quoted, multiline, and reordered CSV headers', () => {
  const a = parseCSV('\ufeffcity,code\n"New, York",1\n"Paris\nFR",2')
  assert.equal(a.rows[1][0], 'Paris\nFR')
  const b = batch('code,city', (i) => i + ',west')
  assert.equal(compare(a, b).flagged, 0)
})
test('duplicate headers, malformed rows, oversized input and invalid UTF-8 fail early', () => {
  for (const input of ['a,a\n1,2', 'x,y\n1', 'x,y\n"missing,1', 'x,y\n', 'x,\n1,2'])
    assert.throws(() => parseCSV(input))
  assert.throws(() => decode(new Uint8Array([255])))
  assert.throws(() => decode(new Uint8Array(10 * 1024 * 1024 + 1)))
})
test('KS handles ties and unequal samples', () => {
  assert.equal(ksDistance([1, 1], [1, 1, 1, 1]), 0)
  assert.equal(ksDistance([1, 1, 2, 2], [1, 2, 2, 2]), 0.25)
  assert.equal(ksDistance([1], [2]), 1)
})
test('healthy data stays stable without claiming model accuracy', () => {
  const a = batch('a,b', (i) => i + ',same')
  const result = compare(a, a)
  assert.equal(result.status, 'Stable')
  assert.equal(result.performance, null)
  assert.equal(result.flagged, 0)
})
test('reports a plausible unit conversion with a measured residual', () => {
  const a = batch('time', (i) => String(i + 1))
  const b = batch('time', (i) => String((i + 1) * 1000))
  assert.deepEqual(compare(a, b).fields[0].scale, { factor: 1000, residual: 0 })
})
test('schema, inferred type changes and blank increases are surfaced', () => {
  const a = batch('x,old,z,w', (i) => i + ',1,yes,1')
  const b = batch('x,new,z,w', (i) => 'bad,1,' + (i < 5 ? '' : 'yes') + ',')
  const fields = new Map(compare(a, b).fields.map((f) => [f.name, f.flags]))
  for (const [name, flag] of [
    ['x', 'Type change'],
    ['new', 'Added'],
    ['old', 'Removed'],
    ['z', 'More blanks'],
    ['w', 'Empty'],
  ]) {
    assert.ok(fields.get(name).includes(flag))
  }
})
test('category distance is symmetric and prototype-like names are safe', () => {
  const a = batch('__proto__', () => 'constructor')
  const b = batch('__proto__', (i) => (i < 25 ? 'other' : 'constructor'))
  assert.equal(compare(a, b).fields[0].distance, 0.25)
  assert.equal(compare(b, a).fields[0].distance, 0.25)
})
test('small and high cardinality samples are inconclusive', () => {
  const a = batch('id', (i) => 'id' + i)
  assert.equal(compare(a, a).status, 'Limited')
  assert.equal(compare(a, a).fields[0].groups.length, 0)
  const b = batch('x', (i) => String(i), 10)
  assert.equal(compare(b, b).fields[0].distance, null)
})
test('unlabeled rows excluded and target columns never ranked', () => {
  const a = batch('pred,actual,region', (i) => 'cat,' + (i < 20 ? '' : 'cat') + ',west')
  const b = batch('actual,pred,region', (i) => 'cat,' + (i < 10 ? 'dog' : 'cat') + ',west')
  const r = compare(a, b, labels)
  assert.equal(r.performance[0].scored, 80)
  assert.equal(r.performance[1].accuracy, 0.9)
  assert.equal(r.regression, true)
  assert.equal(r.fields.length, 1)
  assert.equal(r.flagged, 0)
})
test('a localized regression is isolated from a batch-wide change', () => {
  const a = batch('pred,actual,channel', (i) => 'yes,yes,' + (i < 25 ? 'mobile' : 'web'))
  const b = batch(
    'pred,actual,channel',
    (i) => (i < 10 ? 'no' : 'yes') + ',yes,' + (i < 25 ? 'mobile' : 'web'),
  )
  const result = compare(a, b, labels)
  assert.equal(result.flagged, 0)
  assert.equal(result.spikes, 1)
  assert.equal(result.fields[0].groups[0].change, 0.4)
  assert.equal(result.fields[0].groups[1].spike, false)
})
test('invalid, incomplete and probability mappings fail', () => {
  const a = parseCSV('pred,actual\n1,1')
  for (const mapping of [
    { prediction: 'pred' },
    { ...labels, label: 'pred' },
    { ...labels, label: 'typo' },
  ]) {
    assert.throws(() => compare(a, a, mapping))
  }
  assert.throws(() => compare(a, parseCSV('pred,actual\n0.8,1'), labels))
  assert.throws(() => compare(a, parseCSV('pred,actual\n,1'), labels))
})

import { suggestColumns } from '../src/analysis/columns.js'
test('suggests only one unambiguous pair, preserving original names', () => {
  assert.deepEqual(suggestColumns(['ID', 'Predicted', 'Actual']), {
    prediction: 'Predicted',
    label: 'Actual',
  })
  for (const fields of [
    ['prediction'],
    ['prediction', 'pred', 'label'],
    ['score', 'label'],
    ['y_pred', 'label', 'y_true'],
  ]) {
    assert.deepEqual(suggestColumns(fields), { prediction: '', label: '' })
  }
})
