export function responsePlan(item) {
  const first = item.hypotheses[0]
  const affected =
    item.timeline.find((e) => first.event_id && e.id === first.event_id && e.component) ||
    item.timeline.find((e) => e.service === item.service && e.component)
  const change = item.timeline.find((e) => e.kind === 'deploy')
  const verification = item.history[0]?.resolution
  return [
    '# Investigate ' + item.service + ' · ' + item.title,
    '',
    '## Evidence',
    ...item.hypotheses.map((h) => '- ' + h.title + ' — ' + h.reason),
    '',
    '## Proposed change',
    first.check,
    affected
      ? 'Inspect ' + affected.component + ' in the affected release.'
      : 'Locate the first failing application frame before editing code.',
    ...(verification ? ['Previous verified resolution — ' + verification] : []),
    '',
    '## Regression test',
    '- Recreate the failing request in a test environment with the same input shape.',
    '- Confirm the existing version reproduces ' + item.title.toLowerCase() + '.',
    '- Apply the smallest reviewed change and replay the same case plus a healthy control.',
    '- Confirm the affected service and its downstream callers recover.',
    '',
    '## Rollback',
    change
      ? 'Compare release ' +
        change.release +
        ' with the previous healthy revision. Confirm compatibility before reverting.'
      : 'Identify the last known healthy release and verify compatibility before rollback.',
    '',
    '## Approval',
    'Require code review and passing checks before deployment. Verify the original symptom has stopped before closing.',
  ].join('\n')
}
