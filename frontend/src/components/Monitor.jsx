import { githubIncidents, overlaps } from '../analysis/providerStatus'
import { useEffect, useState, useRef } from 'react'
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  LockKeyhole,
  RefreshCw,
  Download,
  ShieldCheck,
} from 'lucide-react'
import { Button } from './ui/button'
import { Input } from './ui/input'
import { InlineAssistant } from './Assistant'
import { singleFinding } from '../analysis/assistant'
import { readRepository, changes, workflowFor, monitorPath } from '../analysis/monitor'
import template from '../analysis/rootcause.yml?raw'

function Setup({ data, github }) {
  const [selected, setSelected] = useState(data.workflows)
  const [error, setError] = useState('')
  function download() {
    try {
      const yaml = workflowFor(template, selected)
      const a = document.createElement('a')
      a.href = URL.createObjectURL(new Blob([yaml], { type: 'text/yaml' }))
      a.download = 'rootcause.yml'
      a.click()
      setTimeout(() => URL.revokeObjectURL(a.href), 1000)
      setError('')
    } catch (e) {
      setError(e.message)
    }
  }
  if (data.state)
    return (
      <p>
        {data.state === 'active'
          ? 'Review monitored workflows and reports in GitHub.'
          : 'Enable the monitor in GitHub Actions.'}{' '}
        <a href={github + '/actions/workflows/rootcause.yml'} target="_blank" rel="noreferrer">
          Open monitor ↗
        </a>
      </p>
    )
  return (
    <details className="install" open>
      <summary>Set up continuous monitoring</summary>
      {data.workflows.length ? (
        <>
          <p>
            Choose the workflows to analyze after failure. The monitor runs inside GitHub, even when this
            page is closed. GitHub Actions usage applies.
          </p>
          <div className="workflows">
            {data.workflows.map((name, i) => (
              <label key={i}>
                <input
                  type="checkbox"
                  checked={selected.includes(name)}
                  onChange={(e) =>
                    setSelected(
                      e.target.checked ? [...selected, name] : selected.filter((n) => n !== name),
                    )
                  }
                />
                {name}
              </label>
            ))}
          </div>
          <p>
            Commit the downloaded file as <code>{monitorPath}</code> on <strong>{data.branch}</strong>,
            then refresh here. The first run checks the latest failure.
          </p>
          <div className="monitorRow">
            <Button onClick={download} disabled={!selected.length}>
              <Download />
              Download workflow
            </Button>
            <Button asChild variant="outline">
              <a
                target="_blank"
                rel="noreferrer"
                href={github + '/upload/' + encodeURIComponent(data.branch) + '/.github/workflows'}
              >
                Upload on GitHub
                <ArrowUpRight />
              </a>
            </Button>
          </div>
          {selected.length > 0 && selected.every((name) => !name.includes('${{')) && (
            <p>
              <a
                target="_blank"
                rel="noreferrer"
                href={
                  github +
                  '/new/' +
                  encodeURIComponent(data.branch) +
                  '?filename=' +
                  encodeURIComponent(monitorPath) +
                  '&value=' +
                  encodeURIComponent(workflowFor(template, selected))
                }
              >
                Open prefilled file in GitHub ↗
              </a>
            </p>
          )}
          {error && <p role="alert">{error}</p>}
        </>
      ) : (
        <p>No active workflows found. Enable a GitHub Actions workflow first.</p>
      )}
    </details>
  )
}

function Changes({ repo, id, token }) {
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const ref = useRef()
  useEffect(() => () => ref.current?.abort(), [])
  async function compare() {
    setBusy(true)
    setError('')
    ref.current = new AbortController()
    try {
      setResult(await changes(repo, id, token, ref.current.signal))
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="changeReview">
      {!result ? (
        <Button size="sm" variant="outline" disabled={busy} onClick={compare}>
          {busy ? 'Checking…' : 'Compare with last pass'}
        </Button>
      ) : (
        <details open>
          <summary>
            {result.same
              ? 'Same commit as last pass. Check environment or flaky tests.'
              : result.count + (result.count === 1 ? ' commit' : ' commits') + ' since last pass'}
          </summary>
          {result.commits?.map((commit) => (
            <div className="changedFile" key={commit.sha}>
              <a href={commit.link} target="_blank" rel="noreferrer">
                <code>{commit.sha.slice(0, 7)}</code> {commit.subject}
              </a>
            </div>
          ))}
          {result.files.map((f) => (
            <div className="changedFile" key={f.path}>
              <strong>{f.kind}</strong> · {f.path} · {f.delta} changed lines
              {f.kind === 'Dependency' &&
                f.dependencyChanges.map((change, i) => <pre key={i}>{change}</pre>)}
            </div>
          ))}
          {!result.same && (
            <a href={result.link} target="_blank" rel="noreferrer">
              Review complete diff on GitHub ↗
            </a>
          )}
        </details>
      )}
      {error && <p role="alert">{error} Private diffs require Contents read.</p>}
    </div>
  )
}

function Feed({ data, token }) {
  const [outages, setOutages] = useState([])
  useEffect(() => {
    if (!data.incidents.length) return
    const controller = new AbortController()
    githubIncidents(AbortSignal.any([controller.signal, AbortSignal.timeout(10000)]))
      .then((list) => {
        if (!controller.signal.aborted) setOutages(list)
      })
      .catch(() => {
        if (!controller.signal.aborted) setOutages(null)
      })
    return () => controller.abort()
  }, [data])
  const github = 'https://github.com/' + data.repo
  return (
    <>
      <div className="monitorRow">
        <h3>{data.repo}</h3>
        {data.private && (
          <span className="privateTag">
            <LockKeyhole />
            Private
          </span>
        )}
        <span className={'monitorState ' + (data.health === 'Healthy' ? 'installed' : '')}>
          <Activity />
          {data.health}
        </span>
      </div>
      {data.state && (
        <div className="coverageBox">
          <div>
            Last monitor event{' '}
            <b>{data.lastEvent ? new Date(data.lastEvent).toLocaleString() : 'None'}</b>
          </div>
          <div>
            Last successful run{' '}
            <b>{data.lastSuccess ? new Date(data.lastSuccess).toLocaleString() : 'None'}</b>
          </div>
          <div>
            Missing recent reports <b>{data.missing}</b>
          </div>
          <p>
            Workflows with a recent diagnosis · {data.verified.join(', ') || 'None yet'}. Confirm
            coverage for other workflows in GitHub, especially after renaming them.
          </p>
        </div>
      )}
      <Setup data={data} github={github} />
      {data.warning && <p role="alert">{data.warning}</p>}
      <div className="monitorRow feedTitle">
        <h3>Recent failures</h3>
        <small>Checked {data.checked}</small>
      </div>
      {outages === null && <p>GitHub Status is unavailable. Provider overlap is unknown.</p>}
      {!data.incidents.length && <p>No recent failed workflows found.</p>}
      {data.incidents.map((run) => {
        const link = github + '/actions/runs/' + run.id
        const result = run.report
        return (
          <article className="incident" key={run.id}>
            <div className="monitorRow">
              <strong>{run.workflow}</strong>
              <small>
                {run.branch} · {run.sha}
              </small>
              <small>{new Date(run.date).toLocaleString()}</small>
            </div>
            {overlaps(run, outages || []).map((row) => (
              <p key={row.id}>
                GitHub reported an Actions incident during this run.{' '}
                <a
                  href={'https://www.githubstatus.com/incidents/' + row.id}
                  target="_blank"
                  rel="noreferrer"
                >
                  {row.name} ↗
                </a>{' '}
                Compare the affected region and failure symptoms before assigning a cause.
              </p>
            ))}
            {result ? (
              <>
                <h3>{result.title}</h3>
                <p>{result.advice}</p>
                <InlineAssistant
                  item={singleFinding(
                    data.repo,
                    result.title,
                    run.workflow + ' · ' + run.sha,
                    result.advice,
                  )}
                />
              </>
            ) : (
              <p>
                No saved diagnosis for this attempt.{' '}
                {data.state === 'active'
                  ? 'Check the monitor or use Run workflow with this run ID.'
                  : 'Set up monitoring for automatic analysis.'}
              </p>
            )}
            <div className="monitorRow">
              {result && (
                <a target="_blank" rel="noreferrer" href={github + '/actions/runs/' + result.monitor}>
                  Diagnosis ↗
                </a>
              )}
              <a target="_blank" rel="noreferrer" href={link}>
                Run #{run.id} ↗
              </a>
              {result && result.job !== '0' && (
                <a target="_blank" rel="noreferrer" href={link + '/job/' + result.job}>
                  Failed job ↗
                </a>
              )}
            </div>
            <Changes repo={data.repo} id={run.id} token={token} />
          </article>
        )
      })}
    </>
  )
}

export default function Monitor({ children }) {
  const [repo, setRepo] = useState('')
  const [token, setToken] = useState('')
  const [showKey, setShowKey] = useState(false)
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const controller = useRef(null)
  const connected = data?.repo
  async function connect() {
    controller.current?.abort()
    const current = new AbortController()
    controller.current = current
    setBusy(true)
    setError('')
    try {
      const response = await readRepository(repo, token.trim(), current.signal)
      if (!current.signal.aborted) setData(response)
    } catch (e) {
      if (!current.signal.aborted) setError(e.message)
    } finally {
      if (!current.signal.aborted) setBusy(false)
    }
  }
  useEffect(() => {
    if (!connected) return
    const timer = setInterval(
      () => {
        if (!document.hidden) connect()
      },
      token ? 60000 : 600000,
    )
    return () => clearInterval(timer)
    // Repository and credential inputs are locked for the duration of a connection.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [connected, repo, token])
  useEffect(() => () => controller.current?.abort(), [])
  function disconnect() {
    controller.current?.abort()
    setBusy(false)
    setToken('')
    setShowKey(false)
    setData(null)
    setRepo('')
    setError('')
  }
  return (
    <div className="monitor">
      <div className="monitorRow">
        <h2>Repository monitor</h2>
        {data && (
          <>
            <Button variant="outline" disabled={busy} onClick={connect}>
              <RefreshCw />
              {busy ? 'Checking…' : 'Refresh'}
            </Button>
            <Button variant="ghost" onClick={disconnect}>
              Disconnect
            </Button>
          </>
        )}
      </div>
      {!data ? (
        <form
          autoComplete="off"
          onSubmit={(e) => {
            e.preventDefault()
            connect()
          }}
        >
          <p>Connect a GitHub repository to see failed builds and set up automatic log analysis.</p>
          <div className="monitorRow connect">
            <Input
              aria-label="Repository"
              disabled={busy}
              required
              value={repo}
              onChange={(e) => setRepo(e.target.value)}
              placeholder="owner/repository"
              spellCheck={false}
              autoCapitalize="none"
            />
            <Button size="lg" disabled={busy || !repo.trim()}>
              {' '}
              {busy ? 'Connecting…' : 'Connect repository'}
              <ArrowRight />
            </Button>
          </div>
          <div className="monitorRow">
            <Button
              type="button"
              variant={showKey ? 'secondary' : 'outline'}
              disabled={busy}
              aria-expanded={showKey}
              onClick={() => {
                setShowKey(!showKey)
                setToken('')
                setError('')
              }}
            >
              <LockKeyhole />
              {showKey ? 'Remove token' : 'Private repository'}
            </Button>
            {!showKey && (
              <Button
                type="button"
                variant="ghost"
                disabled={busy}
                onClick={() => setRepo('splash0047/Ai-Root-causeAnalyzer')}
              >
                Use this project
              </Button>
            )}
          </div>
          {showKey && (
            <div className="credentials">
              <label>
                Fine-grained GitHub token
                <Input
                  type="password"
                  autoComplete="new-password"
                  spellCheck={false}
                  required
                  value={token}
                  disabled={busy}
                  onChange={(e) => setToken(e.target.value)}
                  placeholder="github_pat_…"
                />
              </label>
              <p>
                <a
                  href="https://github.com/settings/personal-access-tokens/new"
                  target="_blank"
                  rel="noreferrer"
                >
                  Create a token ↗
                </a>{' '}
                for this repository with <strong>Actions read</strong>. Use a short expiry. The app sends
                it only to api.github.com and keeps it in memory until disconnect or reload.
              </p>
            </div>
          )}
        </form>
      ) : (
        <>
          <p className="monitorRow">
            <ShieldCheck /> {token ? 'Refreshes every minute' : 'Refreshes every 10 minutes'} while this
            page is visible. Disconnect clears this session.
          </p>
          <Feed data={data} token={token.trim()} />
        </>
      )}
      {error && <p role="alert">{error}</p>}
      <details key={connected || 'no-repo'} className="singleRun">
        <summary>Inspect one workflow run</summary>
        {children(data ? token.trim() : '', connected)}
      </details>
    </div>
  )
}
