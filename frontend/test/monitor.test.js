import test from 'node:test'
import assert from 'node:assert/strict'
import { analyze, render } from '../../monitor/analyze.mjs'
import { diagnose } from '../src/analysis/signatures.js'

const options = { repo: 'team/project', token: 'test-only', runId: 11, attempt: 2 }
const failure = {
  id: 55,
  conclusion: 'failure',
  name: 'sensitive job',
  steps: [{ number: 3, conclusion: 'failure', name: 'sensitive step' }],
}

test('private job logs are analyzed without sending auth to storage or returning raw fields', async () => {
  const calls = []
  const fetcher = async (url, init) => {
    calls.push([String(url), init.headers?.Authorization, init.redirect])
    if (calls.length === 1)
      return Response.json({ jobs: [{ id: 34, conclusion: 'success' }, failure], total_count: 2 })
    if (calls.length === 2)
      return new Response(null, {
        status: 302,
        headers: { location: 'https://logs.blob.core.windows.net/signed' },
      })
    return new Response(
      'sensitive payload\nTypeError: wrapper\nCaused by: java.net.UnknownHostException: sensitive-host\n##[error]Process completed with exit code 1.',
    )
  }
  const report = await analyze({ ...options, fetcher })
  const output = render(options.repo, report)
  assert.match(calls[0][0], /runs\/11\/attempts\/2\/jobs/)
  assert.equal(calls[1][1], 'Bearer test-only')
  assert.equal(calls[1][2], 'manual')
  assert.equal(calls[2][1], undefined)
  assert.equal(calls[2][2], 'error')
  assert.equal(report.results[0].line, 3)
  assert.equal(output.artifact, 'rootcause-v1-11-2-55-dns')
  assert.doesNotMatch(JSON.stringify({ output, report }), /sensitive|test-only|signed/)
})
test('installation selects a recent non-monitor failure and tolerates unavailable logs', async () => {
  const fetcher = async (url) => {
    if (url.includes('?status=failure'))
      return Response.json({
        workflow_runs: [
          { id: 9, path: '.github/workflows/rootcause.yml' },
          { id: 8, run_attempt: 1 },
        ],
      })
    if (url.includes('/attempts/')) return Response.json({ jobs: [failure], total_count: 1 })
    if (url.endsWith('/logs'))
      return new Response(null, { status: 302, headers: { location: 'https://example.org/log' } })
    throw Error('Unexpected destination')
  }
  const report = await analyze({ ...options, runId: '', fetcher })
  assert.equal(report.run, '8')
  assert.equal(report.results[0].code, 'unavailable')
})
test('no incident is created for an empty history and invalid IDs are rejected', async () => {
  assert.equal(
    await analyze({
      ...options,
      runId: null,
      fetcher: async () => Response.json({ workflow_runs: [] }),
    }),
    null,
  )
  await assert.rejects(analyze({ ...options, runId: '../123' }), /identifier/)
})
test('identify the deployment fault and avoid inferring causes from cleanup or bare exit codes', () => {
  assert.equal(
    diagnose('remote: Your push was rejected because it contains binary files.').code,
    'binary',
  )
  assert.equal(
    diagnose('##[error]Process completed with exit code 1.\nerror: connection refused').code,
    'unknown',
  )
  assert.equal(diagnose('ModuleNotFoundError: No module named app').code, 'dependency')
  assert.equal(
    diagnose('FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory').code,
    'memory',
  )
})
