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

import { readFileSync } from 'node:fs'
import { combine, repoName, workflowFor, readRepository } from '../src/analysis/monitor.js'
import { download } from '../src/analysis/sources.js'

test('dashboard binds reports to the trusted workflow, default branch and exact failed attempt', () => {
  const incident = [{ id: 101, run_attempt: 2 }]
  const runs = [{ id: 1, event: 'workflow_run', conclusion: 'success', head_branch: 'main' }]
  const artifact = { name: 'rootcause-v1-101-2-42-binary', workflow_run: { id: 1 } }
  const join = (files) => combine(incident, runs, files, 'main')[0].report
  assert.match(join([artifact]).title, /Binary files/)
  assert.equal(join([{ ...artifact, expired: true }]), undefined)
  assert.equal(join([{ ...artifact, workflow_run: { id: 9 } }]), undefined)
  assert.equal(join([{ ...artifact, name: 'rootcause-v1-101-1-42-binary' }]), undefined)
  assert.equal(combine(incident, runs, [artifact], 'dev')[0].report, undefined)
})

test('private session sends the credential exclusively to api.github.com', async (t) => {
  const calls = []
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    calls.push(url)
    assert.equal(init.redirect, 'error')
    assert.equal(init.headers.Authorization, 'Bearer fixture-only')
    assert.equal(new URL(url).origin, 'https://api.github.com')
    return Response.json({ private: true, default_branch: 'main', workflows: [], workflow_runs: [] })
  })
  const value = await readRepository('team/repo', 'fixture-only')
  assert.equal(value.private, true)
  assert.doesNotMatch(JSON.stringify(value), /fixture-only/)
  await assert.rejects(download('https://example.org/repos/team', null, 'fixture-only'), /restricted/)
  assert.equal(calls.length, 3)
  assert.throws(() => repoName('https://github.com.evil.invalid/a/b'))
  assert.throws(() => repoName('team/..'))
})

test('install template matches deployed monitor and safely quotes selected workflow names', () => {
  const template = readFileSync(new URL('../src/analysis/rootcause.yml', import.meta.url), 'utf8')
  assert.equal(
    template,
    readFileSync(new URL('../../.github/workflows/rootcause.yml', import.meta.url), 'utf8'),
  )
  const names = ['Build "one"', 'Test: CI']
  const yaml = workflowFor(template, names)
  assert.ok(yaml.includes('workflows: ' + JSON.stringify(names)))
  assert.match(yaml, /actions: read/)
  assert.match(yaml, /Ai-Root-causeAnalyzer@[a-f0-9]{40}/)
  assert.doesNotMatch(yaml, /checkout|secrets\./)
  assert.throws(() => workflowFor(template, ['Rootcause monitor']))
  assert.throws(() => workflowFor(template, ['${{ github.token }}']))
})

import { inspectLog } from '../src/analysis/logs.js'
import { compare } from '../src/analysis/compare.js'
test('resolved retries never displace the terminal cause and readers agree', () => {
  const input = 'Connection refused, retrying...\nConnected successfully\nModuleNotFoundError: pandas'
  assert.equal(diagnose(input).code, 'dependency')
  assert.equal(inspectLog(input).line, 3)
  assert.equal(diagnose('Connection refused\nConnection restored').code, 'unknown')
  assert.equal(
    inspectLog('Your push was rejected because it contains binary files.').title,
    'Binary files rejected by remote',
  )
  assert.equal(
    diagnose('2026-01-01T10:00:01Z Connection refused\n2026-01-01T10:02:30Z AssertionError', {
      started_at: '2026-01-01T10:02:00Z',
    }).code,
    'test',
  )
})
test('coverage loss requires review, sparse labels cannot imply stability', () => {
  const build = (n) => ({
    headers: ['x', 'pred', 'actual'],
    rows: Array.from({ length: 1000 }, (_, i) => ['a', 'yes', i < n ? 'yes' : '']),
  })
  const options = { prediction: 'pred', label: 'actual' }
  const report = compare(build(1000), build(30), options)
  assert.equal(report.status, 'Review')
  assert.deepEqual(report.coverage, [1, 0.03])
  assert.equal(compare(build(30), build(30), options).status, 'Limited')
  assert.equal(compare(build(1000), build(1000), options).status, 'Stable')
})
