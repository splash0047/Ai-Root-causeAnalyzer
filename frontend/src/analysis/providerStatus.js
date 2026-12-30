// This call carries no repository path, incident contents or GitHub credentials.
export async function githubIncidents(signal) {
  const response = await fetch('https://www.githubstatus.com/api/v2/incidents.json', {
    signal,
    credentials: 'omit',
    referrerPolicy: 'no-referrer',
    redirect: 'error',
  })
  if (!response.ok) throw Error('Status feed unavailable')
  const { incidents } = await response.json()
  if (!Array.isArray(incidents)) throw Error('Invalid status feed')
  return incidents.filter(
    (row) =>
      /^[a-z0-9]{12}$/.test(row.id) &&
      typeof row.name === 'string' &&
      row.components?.some((component) => component.name === 'Actions'),
  )
}

export function overlaps(run, incidents) {
  const end = Date.parse(run.date)
  const start = Date.parse(run.started || run.date)
  if (!(start <= end)) return []
  return incidents.filter((row) => {
    const opened = Date.parse(row.started_at || row.created_at)
    const closed = row.resolved_at
      ? Date.parse(row.resolved_at)
      : ['resolved', 'postmortem'].includes(row.status)
        ? NaN
        : Date.now()
    return opened <= closed && opened <= end && closed >= start
  })
}
