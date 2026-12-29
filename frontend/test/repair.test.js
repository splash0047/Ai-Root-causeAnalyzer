import test from 'node:test'
import assert from 'node:assert/strict'
import { applyPatch } from 'diff'
import { repairPatch } from '../src/analysis/repair.js'
test('reviewed patch round trips without executing source', () => {
  const a = 'const retries = 1\n',
    b = 'const retries = 3\n'
  const patch = repairPatch('src/a.js', a, b)
  assert.equal(applyPatch(a, patch), b)
  assert.throws(() => repairPatch('../a.js', a, b))
  assert.throws(() => repairPatch('src/a.js', a, 'const = 3'))
  assert.throws(() => repairPatch('src/a.js', a, a))
})
