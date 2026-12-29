import { diagnose, finding } from './signatures.js'

export function inspectLog(input) {
  if (input.length > 100000) throw Error('Select the relevant 100,000 characters or fewer.')
  // ANSI color escapes appear in terminal and CI output.
  // eslint-disable-next-line no-control-regex
  const lines = input.split(/\r?\n/).map((line) => line.replace(/\u001b\[[0-9;]*m/g, '').trim())
  const diagnosis = diagnose(input)
  if (!diagnosis.line)
    throw Error(
      'No specific error found. Include the exception and surrounding stack frames from one failure.',
    )
  const index = diagnosis.line - 1
  const text = lines[index]
  const python = lines
    .slice(0, index)
    .reverse()
    .find((line) => /File ".*", line \d+|Traceback|Caused by:/.test(line))
  const frame = lines.slice(index + 1, index + 5).find((line) => /^at .+[:(]\d+/.test(line))
  return {
    ...finding(diagnosis.code),
    alternatives: diagnosis.ranked.slice(1).map((item) => ({ ...item, ...finding(item.code) })),
    line: index + 1,
    text,
    frame: frame || (python?.includes('File "') ? python : null),
  }
}
