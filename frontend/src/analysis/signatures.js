// Only fixed text and numeric locations may leave the analysis step.
// Prefer specific symptoms over cascading build failures and generic exit codes.
export const signatures = {
  storage: [
    /^(?:[0-9T:.Z-]+ )?(?:##\[error\])?(?:Writable private volume not confirmed|Expected recovery volume has no snapshots|Snapshot read-back failed)/i,
    'Storage verification failed',
    'Compare the configured mount with the running service and verify the latest backup before writing.',
  ],
  binary: [
    /push was rejected because it contains binary files/i,
    'Binary files rejected by remote',
    'Check the files in the pushed history. Use supported large-file storage or deploy only runtime sources.',
  ],
  lockfile: [
    /npm (?:ci|error code EUSAGE).*in sync|package.json and package-lock.json.*in sync|ERR_PNPM_OUTDATED_LOCKFILE|lockfile would have been modified/i,
    'Lockfile out of sync',
    'Regenerate the lockfile with the project package manager and verify a clean install.',
  ],
  dependency: [
    /ModuleNotFoundError:|ImportError:|Cannot find module |ERR_MODULE_NOT_FOUND|No matching distribution found|Could not resolve dependency|npm (?:error|ERR!) code ERESOLVE/i,
    'Missing or incompatible dependency',
    'Check the failing runtime version, package manifest, lockfile and import path.',
  ],
  disk: [
    /ENOSPC|no space left on device/i,
    'Runner disk full',
    'Inspect build outputs and cache size. Free space or split the build.',
  ],
  memory: [
    /OutOfMemoryError|heap out of memory|OOMKilled/i,
    'Memory limit reached',
    'Check peak memory, concurrency and the runner or container limit.',
  ],
  dns: [
    /ENOTFOUND|EAI_AGAIN|UnknownHostException|could not resolve host/i,
    'DNS lookup failed',
    'Check service names and name resolution from the runner.',
  ],
  connection: [
    /ECONNREFUSED|ConnectionRefusedError|connection refused/i,
    'Connection refused',
    'Check the target port and whether the service became ready before the client started.',
  ],
  access: [
    /PermissionError:|EACCES|permission denied|Resource not accessible by integration|fatal: Authentication failed/i,
    'Access denied',
    'Verify the identity and permissions required by this step and the resource it accesses.',
  ],
  timeout: [
    /ETIMEDOUT|TimeoutError:|timed out|exceeded the maximum execution time/i,
    'Operation timed out',
    'Check service latency and the step timeout. Review retries and queue delays.',
  ],
  compile: [
    /error TS\d{4}:|SyntaxError:|IndentationError:|fatal error: .*No such file|compilation failed/i,
    'Compilation or syntax failure',
    'Inspect the first compiler diagnostic and reproduce with the same toolchain.',
  ],
  value: [
    /\b(?:KeyError|TypeError|ReferenceError|NullPointerException|ValueError):/i,
    'Unexpected application value',
    'Trace the failing value back to the caller and verify the input contract.',
  ],
  test: [
    /AssertionError|assertion failed|\b[1-9]\d* failed, \d+ passed|Tests failed:/i,
    'Test assertion failed',
    'Compare expected and actual values in the first failing test. Rerun that test with the same fixtures.',
  ],
}

export function finding(code) {
  if (Object.hasOwn(signatures, code)) {
    const [, title, advice] = signatures[code]
    return { title, advice }
  }
  return {
    title: code === 'unavailable' ? 'Job log unavailable' : 'Cause undetermined',
    advice:
      code === 'unavailable'
        ? 'Check Actions read access and log retention, then rerun the monitor.'
        : 'Review the failed step in GitHub. The available evidence does not identify a specific cause.',
  }
}

// Rank only unresolved signals. When GitHub timestamps are available,
// exclude earlier successful steps and cleanup outside the failed step.
export function diagnose(text, step) {
  const start = Date.parse(step?.started_at)
  const stop = Date.parse(step?.completed_at)
  const candidates = new Map()
  let line = 0
  const rules = Object.entries(signatures)
  for (const raw of text.split('\n')) {
    line++
    // eslint-disable-next-line no-control-regex
    const value = raw.slice(0, 4096).replace(/\x1b\[[0-9;]*m/g, '')
    const timestamp = /^\d{4}-\d\d-\d\dT/.test(value) ? Date.parse(value.split(' ', 1)[0]) : NaN
    if (timestamp < start || timestamp >= stop + 1000) continue
    if (/##\[group\]|##\[warning\]|##\[debug\]|^\S+ (?:Run |Post job cleanup\.)/.test(value)) continue
    if (/##\[error\]Process completed with exit code/.test(value)) break
    if (
      /\b(?:connected successfully|connection (?:restored|established)|reconnected|retry succeeded|service is ready)\b/i.test(
        value,
      )
    ) {
      for (const key of ['connection', 'dns', 'timeout']) candidates.delete(key)
      continue
    }
    const rule = rules.find(([, [re]]) => re.test(value))
    if (!rule) continue
    const code = rule[0]
    const weight = /Caused by:/i.test(value)
      ? 4
      : /retrying|will retry/i.test(value)
        ? 0
        : /##\[error\]|\bfatal\b/i.test(value)
          ? 3
          : ['test', 'value'].includes(code)
            ? 1
            : 2
    if (weight && weight >= (candidates.get(code)?.weight ?? 0))
      candidates.set(code, { code, line, weight })
  }
  const ranked = [...candidates.values()]
    .sort((a, b) => b.weight - a.weight || b.line - a.line)
    .slice(0, 3)
    .map(({ code, line, weight }) => ({
      code,
      line,
      evidence:
        weight >= 3 ? 'Explicit error' : weight === 2 ? 'Matched symptom' : 'Possible consequence',
    }))
  return { code: ranked[0]?.code ?? 'unknown', line: ranked[0]?.line ?? null, ranked }
}
