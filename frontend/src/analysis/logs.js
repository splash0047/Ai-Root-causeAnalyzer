const patterns = [
  [
    /ModuleNotFoundError|ImportError|Cannot find module|ERR_MODULE_NOT_FOUND/i,
    'Missing dependency',
    'Check the import path and casing. Verify that the failing runtime installs the dependency from the same lockfile.',
  ],
  [
    /ECONNREFUSED|ConnectionRefusedError|connection refused/i,
    'Connection refused',
    'Check the target host and port from the failing service. Verify that the dependency is listening and ready before requests start.',
  ],
  [
    /ETIMEDOUT|TimeoutError|timed out/i,
    'Request timed out',
    'Compare dependency latency with the configured timeout. Check service health and network reachability before changing retries.',
  ],
  [
    /ENOTFOUND|EAI_AGAIN|UnknownHostException/i,
    'DNS lookup failed',
    'Verify the configured hostname and test name resolution from the failing environment.',
  ],
  [
    /OutOfMemoryError|heap out of memory|OOMKilled/i,
    'Memory limit reached',
    'Compare peak memory with the container limit and inspect recent changes to batch size and concurrency.',
  ],
  [
    /PermissionError|EACCES|Permission denied/i,
    'Access denied',
    'Check the runtime identity and permissions on the resource named in the error.',
  ],
  [
    /KeyError|TypeError|NullPointerException|ReferenceError/i,
    'Unexpected value',
    'Inspect the value at the failing line. Compare the caller’s payload and schema with a working request.',
  ],
]

export function inspectLog(input) {
  if (input.length > 100000) throw Error('Select the relevant 100,000 characters or fewer.')
  // ANSI color escapes appear in terminal and CI output.
  // eslint-disable-next-line no-control-regex
  const lines = input.split(/\r?\n/).map((line) => line.replace(/\u001b\[[0-9;]*m/g, '').trim())
  const matches = lines.map((text, index) => ({
    text,
    index,
    rule: patterns.find(([re]) => re.test(text)),
  }))
  const causal = matches.filter((m) => /Caused by:/i.test(m.text)).at(-1)
  const match =
    causal ||
    matches.find((m) => m.rule) ||
    matches.find(
      (m) =>
        /\b[\w.]+(?:Error|Exception):|\b(?:ERROR|FATAL):/i.test(m.text) && !/exit code/i.test(m.text),
    )
  if (!match)
    throw Error(
      'No specific error found. Include the exception and surrounding stack frames from one failure.',
    )
  const { text, index, rule } = match
  const python = lines
    .slice(0, index)
    .reverse()
    .find((line) => /File ".*", line \d+|Traceback|Caused by:/.test(line))
  const frame = lines.slice(index + 1, index + 5).find((line) => /^at .+[:(]\d+/.test(line))
  return {
    title: rule?.[1] || 'Exception found',
    line: index + 1,
    text,
    frame: frame || (python?.includes('File "') ? python : null),
    advice:
      rule?.[2] ||
      'Check the first application frame and reproduce the exception with the same inputs and release.',
  }
}
