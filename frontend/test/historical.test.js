// Minimal, sanitized fragments from failed Actions runs in splash0047/Ai-Root-causeAnalyzer.
// A regression set, not a held-out accuracy estimate.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { diagnose } from '../src/analysis/signatures.js'

for (const [run, lines, category] of [
  [
    52358882702,
    [
      'remote: Your push was rejected because it contains binary files.',
      '! [remote rejected] main -> main (pre-receive hook declined)',
    ],
    'binary',
  ],
  [
    52489379360,
    [
      'not ok 22 - install template matches deployed monitor and safely quotes selected workflow names',
      "  code: 'ERR_ASSERTION'",
      "  name: 'AssertionError'",
    ],
    'test',
  ],
  [52488912458, ['Writable private volume not confirmed.'], 'storage'],
]) {
  test('Historical Actions failure ' + run, () => {
    const result = diagnose([...lines, '##[error]Process completed with exit code 1.'].join('\n'))
    assert.equal(result.code, category)
    assert.ok(result.line <= lines.length)
  })
}
