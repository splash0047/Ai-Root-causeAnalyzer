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
