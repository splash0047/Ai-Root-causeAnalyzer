import test from 'node:test'
import assert from 'node:assert/strict'
import {
  answer,
  exampleIncident,
  postmortem,
  dependencyLinks,
  sources,
} from '../src/analysis/assistant.js'
const item = exampleIncident('checkout')
test('investigation cites concrete evidence for every timeline claim', () => {
  const result = answer(item, 'Why did checkout fail?')
  assert.match(result.text, /pool/)
  assert.ok(result.refs.includes('E2'))
  assert.deepEqual(dependencyLinks(item), [['checkout', 'orders-db']])
  const changed = answer(item, 'What changed?')
  assert.match(changed.text, /checkout-v2.4.1/)
  assert.deepEqual(changed.refs, ['E1'])
  assert.equal(answer(item, 'Tell me more', [changed]).topic, 'release')
  assert.ok(answer(item, 'Previous fixes').refs.includes('H1'))
  assert.match(postmortem(item), /Recovery still needs verification/)
})
test('assistant avoids inventing evidence or impact', () => {
  const unknown = { ...item, timeline: [], history: [] }
  assert.deepEqual(sources(unknown), [])
  assert.match(answer(unknown, 'Which commit?').text, /No release/)
  assert.match(answer(unknown, 'similar incident?').text, /No verified/)
  assert.match(answer(item, 'how many users?').text, /no verified count/)
  assert.equal(answer(item, 'current weather?').topic, 'other')
})
test('service runbooks are retrieved by the requested subject and cited', () => {
  const scoped = {
    ...item,
    runbooks: [
      { title: 'Restart', text: 'Check readiness.' },
      { title: 'Connection pool', text: 'Check occupancy.' },
    ],
  }
  const result = answer(scoped, 'Show the connection pool runbook')
  assert.deepEqual(result.refs, ['R2'])
  assert.match(result.text, /occupancy/)
})

test('answers cite the linked dependency and ignore unrelated branches', () => {
  const incident = {
    ...item,
    trace_basis: 'linked',
    hypotheses: [{ ...item.hypotheses[0], event_id: 'db', anchor_id: 'cart' }],
    timeline: [
      {
        ...item.timeline[1],
        service: 'analytics',
        signal: 'bad sibling',
        id: 'sibling',
        parent: 'gateway',
        span: 'stats',
      },
      { ...item.timeline[1], id: 'db' },
      { ...item.timeline[2], id: 'cart' },
    ],
  }
  const result = answer(incident, 'Why did this fail?')
  assert.deepEqual(result.refs, ['E2', 'E3'])
  assert.doesNotMatch(result.text, /analytics/)
  assert.deepEqual(dependencyLinks(incident), [['checkout', 'orders-db']])
  incident.timeline[1].environment = 'other'
  assert.deepEqual(dependencyLinks(incident), [])
})

test('a historical lead cites only the matching operator confirmations', () => {
  const recurrence = {
    ...item,
    history: ['one', 'two', 'three'].map((id) => ({ id, resolution: 'Checked ' + id })),
    hypotheses: [{
      ...item.hypotheses[0],
      history_ids: ['one', 'three'],
      reason: 'Current cause is unverified.',
    }],
  }
  const response = answer(recurrence, 'What caused the problem?')
  assert.deepEqual(response.refs, ['H1', 'H3'])
  assert.match(response.text, /unverified/)
})
