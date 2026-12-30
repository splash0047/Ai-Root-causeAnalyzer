import { diagnose, finding } from './signatures.js'
import { responsePlan } from './response.js'

const timestamp = (at) => new Date(at * 1000).toISOString()
export const timeLabel = (at) => new Date(at * 1000).toLocaleTimeString('en-GB', { hour12: false })
const pools = {
  pool: 'Compare active connections with the pool limit. Check for unclosed sessions and long-running queries before changing the limit.',
  memory:
    'Compare peak memory with the container limit. Run a smaller batch and check whether memory returns to baseline.',
  dependency:
    'Rebuild from the lockfile in a clean environment. Compare the installed runtime and import path with the last successful build.',
  timeout: 'Check the slowest dependency span and its retry count before increasing the timeout.',
  dns: 'Resolve the same hostname from the affected workload and compare its DNS configuration with a healthy replica.',
  config:
    'Compare required variable names with the last healthy deployment. Never paste their values into chat.',
  contract: 'Replay the failing input against both API versions and compare the response schema.',
  connection: 'Check dependency readiness and the listener port from the affected service.',
  access:
    'Check the workload identity and required resource permissions. Verify the minimum access needed.',
  disk: 'Inspect free space, retention and the largest recent outputs before removing anything.',
  query: 'Inspect lock waits, query duration and query plans during the failure window.',
}
export const examples = [
  {
    id: 'checkout',
    service: 'checkout',
    cause: 'pool',
    up: 'orders-db',
    signal: 'Database connection pool saturated',
    symptom: 'Checkout requests timed out',
    file: 'db/session.py',
    release: 'checkout-v2.4.1',
    fix: 'Closed sessions on the exception path and replayed the failed requests.',
  },
  {
    id: 'worker',
    service: 'image-worker',
    cause: 'memory',
    signal: 'Container memory limit exceeded',
    symptom: 'Batch processor stopped',
    file: 'images/resize.py',
    release: 'worker-v1.8.0',
    fix: 'Bounded the number of simultaneous image decodes and measured peak memory again.',
  },
  {
    id: 'ci',
    service: 'build',
    cause: 'dependency',
    signal: 'Missing runtime dependency',
    symptom: 'Build failed',
    file: 'tests/test_orders.py',
    release: 'c481a90',
  },
]
export function exampleIncident(id) {
  const ex = examples.find((e) => e.id === id) ?? examples[0]
  const { service, cause, up, signal, symptom, file, release, fix } = ex
  const t = Date.UTC(2026, 5, 2, 10, 36) / 1000
  return {
    id: ex.id,
    service,
    title: symptom,
    environment: 'Sample',
    state: 'open',
    count: 1,
    opened: t,
    last: t,
    trace: 'sample-42',
    hypotheses: [
      {
        code: cause,
        title: signal,
        reason: up
          ? 'The database reported saturation four seconds before checkout timed out on the same trace.'
          : 'The first specific error preceded the failure by four seconds.',
        check: pools[cause],
        strength: 'Observed',
      },
    ],
    timeline: [
      {
        at: t - 240,
        kind: 'deploy',
        service,
        signal: ex.id === 'ci' ? 'Revision selected' : 'Release deployed',
        release,
        source: 'github',
      },
      {
        at: t - 4,
        kind: 'error',
        service: up || service,
        signal,
        component: file,
        trace: 'sample-42',
        span: 'backend',
        parent: up ? 'request' : '',
        source: 'traces',
      },
      {
        at: t,
        kind: 'error',
        service,
        signal: symptom,
        trace: 'sample-42',
        span: 'request',
        source: 'logs',
      },
    ],
    history: fix ? [{ resolution: fix, closed: t - 18 * 86400 }] : [],
  }
}
export function singleFinding(service, title, reason, check, component) {
  return {
    service,
    title,
    environment: 'This tab',
    state: 'review',
    timeline: [{ kind: 'error', service, signal: reason, component, source: 'Investigation' }],
    history: [],
    hypotheses: [{ title, reason, check, code: 'local' }],
  }
}

export function sources(item) {
  return [
    ...item.timeline.map((e, i) => ({
      ...e,
      ref: 'E' + (i + 1),
      text: [
        e.at ? timeLabel(e.at) : '',
        e.service,
        e.signal || e.kind,
        e.release,
        e.component,
        e.metric,
        e.value,
      ]
        .filter((x) => x !== undefined && x !== '')
        .join(' · '),
    })),
    ...(item.runbooks || []).map((b, i) => ({
      ref: 'R' + (i + 1),
      kind: 'runbook',
      text: b.title + ' · ' + b.text,
      service: b.service,
    })),
    ...item.history.map((h, i) => ({
      kind: 'history',
      id: h.id,
      ref: 'H' + (i + 1),
      text: 'Previous resolution · ' + h.resolution,
    })),
  ]
}
export function postmortem(item) {
  return [
    '# Incident review — ' + item.title,
    '',
    'Service · ' + item.service + ' / ' + item.environment,
    'Status · ' + item.state,
    'Owner · ' + (item.owner || 'Unassigned'),
    'Impact · ' +
      (item.count || 1) +
      ' reported occurrences. Customer impact needs independent verification.',
    '',
    '## Timeline',
    ...item.timeline.map(
      (e, i) =>
        '- [E' +
        (i + 1) +
        '] ' +
        [e.at && timestamp(e.at), e.service, e.signal || e.kind, e.release, e.change?.resolution]
          .filter(Boolean)
          .join(' · '),
    ),
    '',
    '## Findings to verify',
    ...item.hypotheses.map((h) => '- ' + h.title + ' — ' + h.reason),
    '',
    '## Recovery',
    item.resolution || 'No recovery notes recorded.',
    item.verified ? 'Recovery verified.' : 'Recovery still needs verification.',
    '',
    responsePlan(item),
  ].join('\n')
}

export function dependencyLinks(item) {
  const links = new Map()
  for (const e of item.timeline) {
    if (!e.parent || !e.trace) continue
    const parents = item.timeline.filter(
      (p) => p.trace === e.trace && p.span === e.parent && p.environment === e.environment,
    )
    if (parents.length !== 1 || e.parent === e.span) continue
    const parent = parents[0]
    if (parent && parent.service !== e.service)
      links.set(parent.service + '→' + e.service, [parent.service, e.service])
  }
  return [...links.values()]
}

export function answer(item, question, previous = []) {
  const q = question.trim().toLowerCase()
  const all = sources(item)
  const errors = all.filter((e) => e.kind === 'error')
  const changes = all.filter((e) => e.kind === 'deploy')
  const history = all.filter((e) => e.kind === 'history')
  const [first] = item.hypotheses
  const match = first.event_id
    ? errors.find((e) => e.id === first.event_id)
    : !item.trace_basis &&
      errors.find((e) => e.trace === item.trace && e.service !== item.service && e.at < item.last)
  const anchor =
    errors.find((e) => first.anchor_id && e.id === first.anchor_id) ||
    errors.findLast((e) => e.service === item.service)
  const refs = first.history_ids
    ? history.filter((h) => first.history_ids.includes(h.id))
    : [match, anchor, ...errors.filter((e) => e.service === item.service)].filter(Boolean)
  const respond = (text, events = refs, topic = 'cause') => ({
    text,
    refs: [...new Set(events.map((e) => e.ref))].slice(0, 5),
    topic,
  })
  const books = all.filter((e) => e.kind === 'runbook')
  if (books.length && /runbook|procedure|playbook|next check|how do i fix/.test(q)) {
    const words = q.split(/[^a-z0-9]+/).filter((w) => w.length > 3)
    const score = (b) => words.filter((w) => b.text.toLowerCase().includes(w)).length
    const best = books.sort((a, b) => score(b) - score(a))[0]
    return respond('Service runbook · ' + best.text, [best], 'runbook')
  }
  const last = previous.at(-1)?.topic
  const follow =
    /^(and |what about |can you |please )?(why|more|explain|elaborate|how so|details|tell me more)[?!. ]*$/.test(
      q,
    )
  if (/connect\b|set up|integrat|onboard|start monitoring/.test(q))
    return respond(
      'Open Operations → Integrations. The owner can register a GitHub App or generate a source token. Send one event and check the last receipt. To keep CI logs on GitHub, use Investigate → GitHub Actions instead.',
      [],
      'setup',
    )
  if (/postmortem|post-mortem|incident report|write a report/.test(q))
    return respond(postmortem(item), all, 'report')
  if (
    /past|before\b.*(fix|similar)|previous|similar|last time|history|known fix|happened before/.test(
      q,
    ) ||
    (follow && last === 'history')
  ) {
    const h = history[0]
    return respond(
      h
        ? 'A previous incident with the same fingerprint was resolved this way. ' +
            item.history[0].resolution +
            ' Verify that the same conditions apply before repeating it.'
        : 'No verified resolution with notes is linked to this incident yet.',
      history,
      'history',
    )
  }
  if (
    /deploy|release|commit|changed|version|rollback|roll back|diff/.test(q) ||
    (follow && last === 'release')
  ) {
    const change = changes.at(-1)
    return respond(
      change
        ? 'The recorded change was ' +
            (change.release || 'an unnamed release') +
            ' at ' +
            timeLabel(change.at) +
            '. Timing alone cannot establish a cause. Compare this revision with the last passing one and replay the failure before considering a rollback.'
        : 'No release event is linked here. Link a deployment or compare the failing run with the last pass in GitHub Actions.',
      changes,
      'release',
    )
  }
  if (/time(line)?\b|sequence|order of events|when|chronolog/.test(q))
    return respond(
      all
        .filter((e) => !['history', 'runbook'].includes(e.kind))
        .slice(-8)
        .map((e) => e.text)
        .join('\n') || 'No timeline recorded.',
      all.slice(-8),
      'timeline',
    )
  if (/recover|resolved|fixed yet|status|owner|assigned/.test(q))
    return respond(
      'Status · ' +
        item.state +
        '. ' +
        (item.verified ? 'Recovery was verified. ' : 'Recovery has not been verified. ') +
        (item.resolution || '') +
        ' Owner · ' +
        (item.owner || 'Unassigned'),
      all.filter((e) => ['edit', 'recovery'].includes(e.kind)),
      'status',
    )
  if (/test|reproduc|regression|prevent/.test(q))
    return respond(
      'Replay the failing request in staging. Confirm that ' +
        item.title +
        ' occurs before the change. ' +
        first.check +
        ' Repeat with a known healthy input. Compare error rates and latency before marking recovery. ',
      refs,
      'test',
    )
  if (/file|where in|line of code|source code/.test(q)) {
    const located = errors.filter((e) => e.component)
    return respond(
      located.length
        ? 'Start in ' +
            located[0].component +
            '. This is an observed location. The responsible line still needs verification.'
        : 'No source location was captured. Add a stack frame or a trace with a file path.',
      located,
      'location',
    )
  }
  if (
    /fix|next|check|mitigat|solve|repair|action|recommend|how (can|do|to)|suggest|runbook/.test(q) ||
    (follow && last === 'fix')
  ) {
    const check = match?.signal?.includes('pool') ? pools.pool : pools[first.code] || first.check
    return respond(
      check +
        ' Verify the result against a healthy request.' +
        (history.length ? ' A past resolution is available under Previous fixes.' : ''),
      refs,
      'fix',
    )
  }
  const explicit = diagnose(question)
  if (explicit.code !== 'unknown') {
    const f = finding(explicit.code)
    return respond(
      'Your message matches ' +
        f.title +
        '. ' +
        f.advice +
        ' This signature alone does not establish a link to the selected incident.',
      [],
      'log',
    )
  }
  if (/impact|users|customers|affected|blast radius/.test(q))
    return respond(
      'Observed services · ' +
        [...new Set(errors.map((e) => e.service))].join(', ') +
        '. There is no verified count of affected users in these events.',
      refs,
      'impact',
    )
  if (
    /cause|error|happen|why|problem|fail|explain|summary|summar|trace|evidence|service|wrong|issue|incident|diagnos|investigate|^more\b/.test(
      q,
    ) ||
    follow
  ) {
    const clue =
      match?.signal && first.title !== match.signal
        ? match.service + ' reported ' + match.signal.toLowerCase() + '. '
        : ''
    return respond(
      (first.code === 'local' ? first.reason + '. ' : first.title + '. ' + clue + first.reason + ' ') +
        first.check,
      refs,
    )
  }
  return respond(
    'I can help investigate ' +
      item.service +
      '. Ask what failed, which release preceded it, what to check next, or whether an earlier fix exists. I don’t have evidence for that specific question.',
    [],
    'other',
  )
}
