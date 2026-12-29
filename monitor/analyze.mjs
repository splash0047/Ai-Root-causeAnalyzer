import { diagnose, finding } from '../frontend/src/analysis/signatures.js'

const failed = new Set(['failure', 'timed_out', 'startup_failure', 'action_required'])
const maxLogBytes = 8 * 1024 * 1024

function numeric(value) {
  if (!/^[1-9]\d{0,15}$/.test(String(value))) throw Error('Invalid GitHub identifier')
  return String(value)
}

// GitHub returns a one-minute signed storage redirect. Never forward the
// repository token beyond api.github.com or print a signed URL on errors.
async function logFor(api, id, fetcher, failedStep) {
  let response = await api('/actions/jobs/' + numeric(id) + '/logs')
  if (response.status === 302) {
    const url = new URL(response.headers.get('location'))
    if (
      url.protocol !== 'https:' ||
      url.username ||
      url.password ||
      url.port ||
      !['.blob.core.windows.net', '.actions.githubusercontent.com', '.githubusercontent.com'].some(
        (suffix) => url.hostname.endsWith(suffix),
      )
    )
      throw Error('Unexpected log host')
    response = await fetcher(url, { redirect: 'error', signal: AbortSignal.timeout(25000) })
  }
  if (!response.ok || !response.body) throw Error('Missing log')
  const chunks = []
  let size = 0,
    truncated = false
  for await (const chunk of response.body) {
    const take = Math.min(chunk.length, maxLogBytes - size)
    chunks.push(chunk.subarray(0, take))
    size += take
    if (take < chunk.length) {
      truncated = true
      break
    }
  }
  return { ...diagnose(Buffer.concat(chunks).toString('utf8'), failedStep), truncated }
}

export async function analyze({ repo, token, runId, attempt, fetcher = fetch }) {
  if (!/^[\w-]+\/[\w.-]+$/.test(repo) || !token) throw Error('Missing GitHub context')
  const api = (path) =>
    fetcher('https://api.github.com/repos/' + repo + path, {
      headers: { Authorization: 'Bearer ' + token, Accept: 'application/vnd.github+json' },
      redirect: 'manual',
      signal: AbortSignal.timeout(20000),
    })
  async function json(path) {
    const response = await api(path)
    if (!response.ok) throw Error('GitHub metadata unavailable')
    return response.json()
  }
  if (!runId) {
    const recent = await json('/actions/runs?status=failure&per_page=30')
    const last = recent.workflow_runs.find((r) => r.path !== '.github/workflows/rootcause.yml')
    if (!last) return null
    runId = last.id
    attempt = last.run_attempt
  }
  const run = numeric(runId)
  const attemptId = numeric(attempt || (await json('/actions/runs/' + run)).run_attempt)
  const jobs = []
  let total = 0
  for (let page = 1; page <= 5; page++) {
    const result = await json(
      '/actions/runs/' + run + '/attempts/' + attemptId + '/jobs?per_page=100&page=' + page,
    )
    jobs.push(...result.jobs)
    total = result.total_count
    if (jobs.length >= total || !result.jobs.length) break
  }
  const errors = jobs.filter((job) => failed.has(job.conclusion))
  const results = []
  for (const job of errors.slice(0, 10)) {
    const id = numeric(job.id)
    const failedStep = job.steps?.find((s) => failed.has(s.conclusion))
    const step = failedStep?.number
    let match
    for (let retry = 0; retry < 2; retry++) {
      try {
        match = await logFor(api, id, fetcher, failedStep)
        break
      } catch {
        if (!retry) await new Promise((resolve) => setTimeout(resolve, 1500))
      }
    }
    match ??= { code: 'unavailable', line: null }
    if (job.conclusion === 'timed_out' && match.code === 'unknown') match.code = 'timeout'
    results.push({ id, step: step ? numeric(step) : null, ...match, ...finding(match.code) })
  }
  return { run, attempt: attemptId, total, checked: jobs.length, failed: errors.length, results }
}

export function render(repo, report) {
  const { run, attempt, total, checked, failed: count, results } = report
  const url = 'https://github.com/' + repo + '/actions/runs/' + run
  const main = results.find((r) => !['unknown', 'unavailable'].includes(r.code)) || results[0]
  const artifact = ['rootcause', 'v1', run, attempt, main?.id || '0', main?.code || 'unknown'].join('-')
  const lines = [
    '## Rootcause investigation',
    `[Run ${run} · attempt ${attempt}](${url}/attempts/${attempt})`,
    `Checked ${checked} of ${total} jobs. Found ${count} failed or blocked jobs and inspected ${results.length}.`,
  ]
  if (!results.length)
    lines.push('No failed job was available. Check the workflow configuration and run status.')
  for (const r of results) {
    lines.push(
      `### ${r.title}`,
      `[Job ${r.id}](${url}/job/${r.id}) · Step ${r.step ?? 'unknown'}` +
        (r.line ? ` · Job log line ${r.line}` : '') +
        (r.truncated ? ' · First 8 MiB only' : ''),
      r.advice,
      ...(r.ranked || [])
        .slice(1)
        .map(
          (item) =>
            'Also check ' +
            finding(item.code).title +
            ' · log line ' +
            item.line +
            ' · ' +
            item.evidence,
        ),
    )
  }
  lines.push('These are diagnostic leads. Verify the original failure before changing production.')
  return { artifact, markdown: lines.join('\n\n') + '\n' }
}
