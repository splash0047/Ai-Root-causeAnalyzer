import test from 'node:test'
import assert from 'node:assert/strict'
import { parseDataset, maxBytes } from '../src/analysis/csv.js'
import { download, publicURL, runPath, inspectRun } from '../src/analysis/sources.js'
import { inspectLog } from '../src/analysis/logs.js'

test('spreadsheet ranges preserve quoted tabs and blanks', () => {
  assert.deepEqual(parseDataset('a\tb\r\n"x\ty"\t\r\n', 'sheet.tsv'), {
    headers: ['a', 'b'],
    rows: [['x\ty', '']],
  })
})
test('JSON envelopes align sparse keys, nulls and falsy values', () => {
  for (const items of [
    '[{"id":0,"x":null},{"y":false}]',
    '{"results":[{"id":0},{"y":false,"x":null}]}',
  ]) {
    const data = parseDataset(items, 'api.JSON')
    assert.deepEqual(data.rows[1][data.headers.indexOf('y')], 'false')
    assert.equal(data.rows[0][0], '0')
    assert.equal(data.rows[1][data.headers.indexOf('x')], '')
  }
})
test('invalid records and unsafe values are rejected', () => {
  for (const input of [
    '{}',
    '[]',
    'not JSON',
    '[null]',
    '[{}]',
    '[{"x":[1]}]',
    '[{"a":1," a":2}]',
    '[{"id":999999999999999999}]',
    JSON.stringify([{ x: 'x'.repeat(1025) }]),
  ]) {
    assert.throws(() => parseDataset(input, 'data.json'))
  }
})
test('rejects accidental API credentials, non-HTTPS and unrelated run hosts', () => {
  for (const url of [
    'http://example.com',
    'https://a:b@example.com',
    'https://example.com/?api_key=123',
    'https://example.com/?access_token=abc',
  ])
    assert.throws(() => publicURL(url))
  assert.throws(() => runPath('https://example.com/foo/bar/actions/runs/1'))
  assert.deepEqual(runPath('https://github.com/foo/bar/actions/runs/12/job/34#step:1:1'), {
    repo: 'foo/bar',
    id: '12',
  })
})
test('download enforces response size, refuses redirects and omits cookies', async (t) => {
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(options.credentials, 'omit')
    assert.equal(options.redirect, 'error')
    assert.equal(options.referrerPolicy, 'no-referrer')
    return new Response(new Uint8Array(maxBytes + 1))
  })
  await assert.rejects(download('https://example.com'), /10 MiB/)
})
test('reports failed step, skips exit-code noise and constrains annotation requests', async (t) => {
  const failed = {
    id: 4,
    name: 'test',
    conclusion: 'failure',
    steps: [
      { name: 'Install', conclusion: 'success' },
      { name: 'Test', conclusion: 'failure' },
    ],
    check_run_url: 'https://api.github.com/repos/foo/bar/check-runs/23',
  }
  t.mock.method(globalThis, 'fetch', async (url) => {
    if (url.endsWith('/jobs?per_page=100'))
      return Response.json({ total_count: 2, jobs: [failed, { id: 5, status: 'queued' }] })
    assert.equal(url, 'https://api.github.com/repos/foo/bar/check-runs/23/annotations')
    return Response.json([
      { annotation_level: 'failure', message: 'Process completed with exit code 1.' },
      { annotation_level: 'failure', message: 'expected 1, got 0' },
    ])
  })
  const run = await inspectRun('https://github.com/foo/bar/actions/runs/12')
  assert.equal(run.failures.length, 1)
  assert.equal(run.failures[0].step.name, 'Test')
  assert.equal(run.failures[0].annotation.message, 'expected 1, got 0')
  assert.equal(run.jobs[1].status, 'queued')
})
test('python keeps exception source, java selects nested cause, node locates first frame', () => {
  const py = inspectLog('  File "example.py", line 14\nModuleNotFoundError: foo\nRuntimeError: failed')
  assert.match(py.frame, /example.py/)
  assert.equal(py.line, 2)
  assert.equal(
    inspectLog('RuntimeException: failed\nCaused by: IOException\nCaused by: UnknownHostException: host')
      .title,
    'DNS lookup failed',
  )
  assert.match(inspectLog('TypeError: invalid\n at main (index.js:42:3)').frame, /index.js/)
  assert.throws(() => inspectLog('Process completed with exit code 1.'), /No specific error/)
  assert.throws(() => inspectLog('x'.repeat(100001)), /100,000/)
})
