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

import { candidateFiles, localDependencies } from '../src/analysis/repair.js'
test('repository matching is bounded and skips hidden, credential and vendor paths', () => {
  const files = [
    'app/db.py',
    'app/orders.py',
    'dist/index.js',
    '.github/action.js',
    'credentials.py',
    'secret.js',
    'vendor/old.go',
    'lib/admin.key',
    'app/.config.py',
  ].map((path) => ({ name: path.split('/').pop(), webkitRelativePath: 'repo/' + path, size: 50 }))
  const ranked = candidateFiles(files, '/srv/app/orders.py:71')
  assert.deepEqual(
    ranked.map((x) => x.path),
    ['app/orders.py', 'app/db.py'],
  )
  assert.deepEqual(localDependencies('from app.db import session', ranked), ['app/db.py'])
})
