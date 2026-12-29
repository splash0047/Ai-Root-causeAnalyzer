import { maxBytes, decode } from './csv.js'

export function publicURL(input) {
  let url
  try {
    url = new URL(input)
  } catch {
    throw Error('Enter a full HTTPS URL.')
  }
  if (
    url.protocol !== 'https:' ||
    url.username ||
    url.password ||
    url.hash ||
    [...url.searchParams.keys()].some((k) =>
      /key|token|auth|signature|secret|password|credential|^sig$/i.test(k),
    )
  )
    throw Error('Use a public HTTPS URL without credentials or fragments.')
  return url
}

export async function download(url, signal, token = '') {
  const headers = { Accept: 'application/json' }
  if (token) {
    const target = new URL(url)
    if (target.origin !== 'https://api.github.com' || !target.pathname.startsWith('/repos/'))
      throw Error('GitHub access is restricted to the GitHub API.')
    headers.Authorization = 'Bearer ' + token
  }
  const timeout = AbortSignal.timeout(15000)
  const combined = signal ? AbortSignal.any([signal, timeout]) : timeout
  try {
    const response = await fetch(url, {
      credentials: 'omit',
      referrerPolicy: 'no-referrer',
      redirect: 'error',
      cache: 'no-store',
      signal: combined,
      headers,
    })
    if (token && response.status === 401)
      throw Error('GitHub rejected this token. Check its expiry or replace it.')
    if (token && response.status === 404)
      throw Error('Repository or run unavailable. Check the name and token access for this repository.')
    if (token && response.status === 403)
      throw Error(
        'GitHub denied access. Check Actions read permission, organization approval and rate limits.',
      )
    if (!response.ok)
      throw Error(`HTTP ${response.status}. Check public access, the URL and API rate limits.`)
    if (!response.body) throw Error('The endpoint returned no data.')
    const reader = response.body.getReader()
    const chunks = []
    let size = 0
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      size += value.byteLength
      if (size > maxBytes) {
        await reader.cancel()
        throw Error('Response exceeds 10 MiB. Request a smaller window.')
      }
      chunks.push(value)
    }
    return new Blob(chunks)
  } catch (error) {
    if (combined.aborted)
      throw Error(timeout.aborted ? 'Request timed out. Try again.' : 'Request cancelled.', {
        cause: error,
      })
    if (error instanceof TypeError)
      throw Error(
        'Connection failed. Check network access, redirects and CORS or paste the data instead.',
        { cause: error },
      )
    throw error
  }
}

export async function readAPI(url, signal, token) {
  const blob = await download(url, signal, token)
  return JSON.parse(decode(await blob.arrayBuffer()))
}

export function runPath(input) {
  const url = publicURL(input.trim().split('#')[0])
  const match = url.pathname.match(/^\/([\w-]+\/[\w.-]+)\/actions\/runs\/(\d+)(?:\/job\/\d+)?\/?$/)
  if (url.host !== 'github.com' || !match) throw Error('Paste the URL of a GitHub Actions run or job.')
  return { repo: match[1], id: match[2] }
}

export async function inspectRun(input, signal, token) {
  const { repo, id } = runPath(input)
  const base = 'https://api.github.com/repos/' + repo
  const result = await readAPI(base + '/actions/runs/' + id + '/jobs?per_page=100', signal, token)
  const jobs = result.jobs.map((job) => ({
    name: job.name,
    status: job.conclusion || job.status,
    step: job.steps?.find((step) => ['failure', 'timed_out'].includes(step.conclusion)),
    href: `https://github.com/${repo}/actions/runs/${id}/job/${job.id}`,
    check: job.check_run_url?.match(/\/check-runs\/(\d+)$/)?.[1],
  }))
  const failures = jobs.filter((j) =>
    ['failure', 'timed_out', 'action_required', 'startup_failure'].includes(j.status),
  )
  // Keep the anonymous API budget bounded. Job and step evidence survives annotation errors.
  await Promise.all(
    failures.slice(0, 5).map(async (job) => {
      if (!job.check) return
      try {
        const annotations = await readAPI(
          base + '/check-runs/' + job.check + '/annotations',
          signal,
          token,
        )
        job.annotation = annotations.find(
          (a) =>
            a.annotation_level === 'failure' && !/Process completed with exit code/i.test(a.message),
        )
      } catch {
        job.unavailable = true
      }
    }),
  )
  return {
    repo,
    id,
    workflow: result.jobs[0]?.workflow_name,
    commit: result.jobs[0]?.head_sha?.slice(0, 7),
    jobs,
    failures,
    total: result.total_count,
  }
}
