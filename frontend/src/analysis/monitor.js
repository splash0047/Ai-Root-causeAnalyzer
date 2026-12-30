import { readAPI } from './sources.js'
import { finding } from './signatures.js'

export const monitorPath = '.github/workflows/rootcause.yml'

export function repoName(input) {
  const match = input.trim().match(/^(?:https:\/\/github\.com\/)?([a-z\d-]+\/[\w.-]+)\/?$/i)
  if (!match || ['.', '..'].includes(match[1].split('/')[1]))
    throw Error('Use owner/repository or a GitHub repository URL.')
  return match[1]
}

export function workflowFor(template, names) {
  if (
    !names.length ||
    names.some((name) => !name || name === 'Rootcause monitor' || name.includes('${{'))
  )
    throw Error('Choose at least one workflow with a static name.')
  return template.replace(
    /^ {4}workflows: .*$/m,
    () => '    workflows: ' + JSON.stringify([...new Set(names)]),
  )
}

// Only accept reports from a successful monitor on the default branch.
// The artifact name carries a fixed diagnosis code, never arbitrary log text.
export function combine(incidents, runs, artifacts, branch) {
  const trusted = new Set(
    runs
      .filter(
        (r) =>
          r.head_branch === branch &&
          r.conclusion === 'success' &&
          ['workflow_run', 'push', 'workflow_dispatch'].includes(r.event),
      )
      .map((r) => r.id),
  )
  const reports = new Map()
  for (const item of artifacts) {
    const monitor = item.workflow_run?.id
    if (item.expired || !trusted.has(monitor)) continue
    const m = item.name.match(/^rootcause-v1-(\d+)-(\d+)-(\d+)-([a-z]+)$/)
    if (!m) continue
    const key = m[1] + '-' + m[2]
    if (!reports.has(key)) reports.set(key, { monitor, job: m[3], ...finding(m[4]) })
  }
  return incidents.map((run) => ({
    id: run.id,
    workflow: run.name,
    sha: run.head_sha?.slice(0, 7),
    branch: run.head_branch,
    started: run.run_started_at || run.created_at,
    date: run.updated_at,
    report: reports.get(run.id + '-' + run.run_attempt),
  }))
}

export async function readRepository(input, token, signal) {
  const repo = repoName(input)
  const get = (path) => readAPI('https://api.github.com/repos/' + repo + path, signal, token)
  const [metadata, all, failed] = await Promise.all([
    get(''),
    get('/actions/workflows?per_page=100'),
    get('/actions/runs?status=failure&per_page=20'),
  ])
  const workflow = all.workflows.find((w) => w.path === monitorPath)
  const workflows = all.workflows
    .filter((w) => w.path !== monitorPath && w.name !== 'Rootcause monitor' && w.state === 'active')
    .map((w) => w.name)
  const incidents = failed.workflow_runs.filter((r) => r.path !== monitorPath).slice(0, 8)
  let runs = [],
    artifacts = [],
    warning = ''
  if (workflow) {
    try {
      const [history, files] = await Promise.all([
        get('/actions/workflows/' + workflow.id + '/runs?per_page=100'),
        get('/actions/artifacts?per_page=100'),
      ])
      runs = history.workflow_runs
      artifacts = files.artifacts
      if (runs.find((r) => r.conclusion && r.conclusion !== 'skipped')?.conclusion === 'failure')
        warning = 'The most recent monitor job failed. Check its logs in GitHub.'
    } catch {
      warning = 'Reports unavailable. Review monitor runs in GitHub and check Actions read access.'
    }
  }
  const entries = combine(incidents, runs, artifacts, metadata.default_branch)
  return {
    ...coverage(workflow?.state, runs, entries, warning),
    repo,
    private: metadata.private,
    branch: metadata.default_branch,
    workflows,
    state: workflow?.state,
    warning,
    incidents: entries,
    checked: new Date().toLocaleTimeString(),
  }
}

export function coverage(state, runs, incidents, warning) {
  const success = runs.find((r) => r.conclusion === 'success')
  const lastReport = incidents.find((i) => i.report)
  const gaps = incidents.filter((i) => !i.report && runs.some((r) => r.created_at <= i.date))
  return {
    health: !state
      ? 'Not installed'
      : state !== 'active'
        ? 'Disabled'
        : warning || gaps.length
          ? 'Degraded'
          : !lastReport
            ? 'Awaiting evidence'
            : 'Healthy',
    lastEvent: runs[0]?.updated_at,
    lastSuccess: success?.updated_at,
    missing: gaps.length,
    verified: [...new Set(incidents.filter((i) => i.report).map((i) => i.workflow))],
  }
}

// Fetch change metadata only on request. Never send diffs to the model lab.
export async function changes(repo, id, token, signal) {
  const get = (path) => readAPI('https://api.github.com/repos/' + repoName(repo) + path, signal, token)
  const run = await get('/actions/runs/' + id)
  if (!run.head_repository?.id || !run.head_branch)
    throw Error('The source branch or repository is no longer available.')
  const history = await get(
    '/actions/workflows/' +
      run.workflow_id +
      '/runs?status=success&per_page=50&branch=' +
      encodeURIComponent(run.head_branch),
  )
  const previous = history.workflow_runs.find(
    (r) => r.created_at < run.created_at && r.head_repository?.id === run.head_repository.id && r.head_branch === run.head_branch,
  )
  if (!previous)
    throw Error('No earlier passing run found for this workflow and branch in the last 50 successes.')
  const link = 'https://github.com/' + repoName(repo) + '/compare/' + previous.head_sha + '...' + run.head_sha
  if (previous.head_sha === run.head_sha) return { files: [], link, same: true }
  const diff = await get('/compare/' + previous.head_sha + '...' + run.head_sha)
  const files = diff.files ?? []
  return {
    link,
    count: diff.total_commits,
    commits: (diff.commits ?? []).slice(-10).map((entry) => ({
      sha: entry.sha,
      subject: (entry.commit?.message ?? '').split('\n')[0].slice(0, 120),
      link: 'https://github.com/' + repoName(repo) + '/commit/' + entry.sha,
    })),
    files: files.slice(0, 30).map((f) => ({
      path: f.filename,
      kind: /package(-lock)?\.json|requirements|\.lock$|pyproject|pom.xml|go\.mod/i.test(f.filename)
        ? 'Dependency'
        : /workflow|docker|config|\.ya?ml$/i.test(f.filename)
          ? 'Configuration'
          : 'Source',
      delta: f.changes,
      dependencyChanges: (f.patch ?? '')
        .split('\n')
        .filter((line) => /^[+-]\s*["']?[\w@./-]+["']?\s*(?::\s*["']|[=~<>])\^?\d/.test(line))
        .slice(0, 5)
        .map((line) => line.slice(0, 120)),
    })),
  }
}
