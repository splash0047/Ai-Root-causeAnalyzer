import test from 'node:test'
import assert from 'node:assert/strict'
import { githubIncidents, overlaps } from '../src/analysis/providerStatus.js'

test('match only Actions outages intersecting the execution interval', async (t) => {
  const incident = {
    id: '123abcdef123',
    name: 'Runner delays',
    components: [{ name: 'Actions' }],
    started_at: '2026-01-01T10:05Z',
    resolved_at: '2026-01-01T10:15Z',
  }
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, 'https://www.githubstatus.com/api/v2/incidents.json')
    assert.equal(options.credentials, 'omit')
    assert.equal(options.headers, undefined)
    assert.equal(options.referrerPolicy, 'no-referrer')
    return Response.json({ incidents: [incident, { ...incident, components: [{ name: 'Issues' }] }] })
  })
  const rows = await githubIncidents()
  assert.deepEqual(overlaps({ started: '2026-01-01T10:00Z', date: '2026-01-01T10:20Z' }, rows), [
    incident,
  ])
  assert.deepEqual(overlaps({ date: '2026-01-01T10:16Z' }, rows), [])
  assert.deepEqual(overlaps({ date: 'bad date' }, rows), [])
})
