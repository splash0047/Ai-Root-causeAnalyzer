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
  return {
    repo,
    private: metadata.private,
    branch: metadata.default_branch,
    workflows,
    state: workflow?.state,
    warning,
    incidents: combine(incidents, runs, artifacts, metadata.default_branch),
    checked: new Date().toLocaleTimeString(),
  }
}
