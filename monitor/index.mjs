import { readFileSync, writeFileSync, appendFileSync } from 'node:fs'
import { analyze, render } from './analyze.mjs'

const env = process.env
try {
  const event = JSON.parse(readFileSync(env.GITHUB_EVENT_PATH, 'utf8'))
  const trigger = env.GITHUB_EVENT_NAME === 'workflow_run' ? event.workflow_run : null
  const report = await analyze({
    repo: env.GITHUB_REPOSITORY,
    token: env.INPUT_TOKEN,
    runId: trigger?.id || env['INPUT_RUN-ID'],
    attempt: trigger?.run_attempt,
  })
  if (report) {
    const { markdown, artifact } = render(env.GITHUB_REPOSITORY, report)
    appendFileSync(env.GITHUB_STEP_SUMMARY, markdown)
    writeFileSync('rootcause.json', JSON.stringify(report, null, 2))
    appendFileSync(env.GITHUB_OUTPUT, 'artifact=' + artifact + '\n')
    if (report.results.some((r) => r.code === 'unavailable'))
      console.log('::warning::Some job logs could not be retrieved. Check the summary for details.')
  } else {
    appendFileSync(env.GITHUB_STEP_SUMMARY, 'Monitor installed. No recent failed run found.\n')
  }
} catch {
  // Exceptions from fetch may contain signed URLs. Do not write them to CI.
  console.error(
    '::error::Unable to inspect this run. Check its ID, Actions read access and GitHub availability.',
  )
  process.exitCode = 1
}
