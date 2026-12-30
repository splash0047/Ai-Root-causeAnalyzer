import TeamSpaces from './TeamSpaces'
import { githubPopup } from '../analysis/githubPopup'
import ActivityFeed from './ActivityFeed'
import WorkspaceSettings from './WorkspaceSettings'
import { useCallback, useState, useEffect, useRef } from 'react'
import { Activity, ArrowRight, ArrowUpRight, LockKeyhole, RefreshCw } from 'lucide-react'
import { toast } from 'sonner'
import { Button } from './ui/button'
import { Input } from './ui/input'
import { request } from '../api'
import { Integrations, Notifications } from './Integrations'
import Incident from './Incident'

function Overview({ data, open, setTab, verify, owner }) {
  const [filter, setFilter] = useState('Active')
  const [search, setSearch] = useState('')
  const score = data.first_alert
  const entries = data.incidents.filter(
    (row) =>
      (filter === 'All' || (filter === 'Resolved' ? row.closed : !row.closed)) &&
      [row.title, row.service, row.environment, row.owner]
        .join(' ')
        .toLowerCase()
        .includes(search.toLowerCase()),
  )
  return (
    <>
      <div className="opsMetrics">
        {[
          ['Open incidents', data.open],
          ['Critical', data.critical],
          ['Sources configured', data.sources.filter((s) => s.configured).length],
          [
            'Mean recovery · 30d',
            data.mttr === null
              ? '—'
              : data.mttr >= 3600
                ? (data.mttr / 3600).toFixed(1) + ' h'
                : Math.round(data.mttr / 60) + ' min',
          ],
        ].map(([title, value]) => (
          <div key={title}>
            {title}
            <b>{value}</b>
          </div>
        ))}
      </div>
      {owner && !data.sources.some((s) => s.last) && (
        <section className="opsBlock">
          <h2>Connect your first service</h2>
          <p>
            Choose GitHub repositories or forward events from your application. Verify a real delivery
            here after installation.
          </p>
          <div className="opsRow">
            <Button onClick={() => setTab('Integrations')}>
              Connect a source <ArrowRight />
            </Button>
            <Button variant="outline" onClick={verify}>
              Preview a checkout incident
            </Button>
          </div>
        </section>
      )}
      {score?.eligible > 0 && (
        <details className="opsBlock">
          <summary>
            First alert accuracy · {score.reviewed
              ? `${score.correct} of ${score.reviewed} confirmed causes ranked first`
              : 'Waiting for a confirmed cause'}
          </summary>
          <p>
            {score.reviewed} of {score.eligible} production incidents reviewed · {score.top3} in the
            top three · {score.abstained} without a prediction among reviewed incidents.
          </p>
          <p>
            Compares the first incoming error with the cause selected at resolution. Includes
            production alerts with saved predictions from the latest 100 closures in 30 days.
            Later events and historical suggestions are excluded.
          </p>
        </details>
      )}
      {data.failed > 0 && (
        <p role="alert">
          {data.failed} background jobs exhausted their retries. Check provider configuration.
        </p>
      )}
      <div className="opsBlock">
        <div className="opsRow">
          <h2>Incident queue</h2>
          <Input
            type="search"
            aria-label="Search incidents"
            placeholder="Filter service or owner"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <select
            aria-label="Incident status"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          >
            {['Active', 'Resolved', 'All'].map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </div>
        {entries.length === 0 ? (
          <div className="queueEmpty">
            <Activity />
            <h3>{data.incidents.length ? 'No matching incidents' : 'Waiting for the first signal'}</h3>
            {!data.incidents.length && (
              <>
                <p>
                  Connect an event source or exercise the diagnosis path with a temporary checkout
                  failure.
                </p>
                <div className="opsRow">
                  {data.actor?.role === 'owner' && (
                    <Button onClick={() => setTab('Integrations')}>Connect a source</Button>
                  )}
                  <Button variant="outline" onClick={verify}>
                    Run verification
                  </Button>
                </div>
              </>
            )}
          </div>
        ) : (
          entries.map((row) => (
            <button key={row.id} className="incidentLink" onClick={() => open(row.id)}>
              <span className={'statusPill ' + (row.closed ? 'connected' : row.severity)}>
                {row.closed ? 'resolved' : row.severity}
              </span>
              <span>
                <strong>{row.title}</strong>
                <small>
                  {row.service} · {row.environment} · {row.count} events
                </small>
              </span>
              <span>
                {row.owner || 'Unassigned'}
                <small>{new Date(row.last * 1000).toLocaleString()}</small>
              </span>
              <ArrowUpRight />
            </button>
          ))
        )}
      </div>
      {data.incidents.length > 0 && (
        <div className="opsRow">
          <small>Latest 100 incidents · open first</small>
          <Button variant="outline" onClick={verify}>
            Run verification
          </Button>
        </div>
      )}
    </>
  )
}

export default function Operations({ active, investigate }) {
  const [key, setKey] = useState('')
  const [entry, setEntry] = useState('')
  const [data, setData] = useState()
  const [detail, setDetail] = useState()
  const [tab, setTab] = useState('Incidents')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const session = useRef(0)
  const api = useCallback((path, body) => request('/ops' + path, key, body), [key])
  const reload = useCallback(async () => {
    const id = session.current
    const response = await api('/overview')
    if (session.current === id) setData(response)
  }, [api])
  useEffect(() => {
    if (!active || !key) return
    const timer = setInterval(() => {
      if (!document.hidden)
        reload().catch(() => setError('Refresh failed. Check connectivity and reconnect.'))
    }, 30000)
    return () => clearInterval(timer)
  }, [active, key, reload])
  async function perform(fn) {
    setError('')
    setBusy(true)
    try {
      await fn()
    } catch (e) {
      setError(e.message)
      toast.error(e.message)
    } finally {
      setBusy(false)
    }
  }
  async function login(token) {
    const reply = await request('/ops/overview', token)
    setKey(token)
    setEntry('')
    setData(reply)
    const selected = window.location.hash.match(/^#incidents\/([a-f0-9]{32})$/)
    if (selected) setDetail(await request('/ops/incidents/' + selected[1], token))
  }
  function connect(e) {
    e.preventDefault()
    perform(() => login(entry.trim()))
  }
  async function githubLogin() {
    const result = await githubPopup((path, body) => request('/auth' + path, '', body))
    await login(result.token)
  }
  const owner = data?.actor?.role === 'owner'
  function disconnect() {
    if (!owner && !key.startsWith('rct_'))
      api('/logout', {}).catch(() =>
        toast.error('Session cleared locally. Server session expires in eight hours.'),
      )
    session.current++
    setKey('')
    setData(null)
    setDetail(null)
    setTab('Incidents')
    setError('')
    window.history.replaceState({}, '', window.location.pathname)
  }
  function open(id) {
    perform(async () => {
      setDetail(await api('/incidents/' + id))
      setTab('Incidents')
      window.history.replaceState({}, '', '#incidents/' + id)
      window.scrollTo(0, 0)
    })
  }
  function verify() {
    perform(async () => {
      setDetail({ ...(await api('/verify', {})), preview: true })
      window.scrollTo(0, 0)
    })
  }
  function save(edit) {
    perform(async () => {
      setDetail(await api('/incidents/' + detail.id, { ...edit, revision: detail.revision }))
      await reload()
      toast.success('Incident saved')
    })
  }
  if (!data)
    return (
      <div className="operations">
        <h1>Operations</h1>
        <p>Follow a production failure from the first alert to verified recovery.</p>
        <div className="opsLogin">
          <form className="opsBlock" onSubmit={connect}>
            <LockKeyhole />
            <h2>Open your workspace</h2>
            <Button type="button" variant="outline" disabled={busy} onClick={() => perform(githubLogin)}>
              Sign in with GitHub
            </Button>
            <p>For invited team members. Owners and team responders can enter a workspace key below.</p>

            <label>
              Workspace key
              <Input
                type="password"
                required
                autoComplete="off"
                value={entry}
                onChange={(e) => setEntry(e.target.value)}
                placeholder="RCA_API_KEY"
              />
            </label>
            <Button size="lg" disabled={busy || !entry.trim()}>
              {busy ? 'Connecting…' : 'Open workspace'}
              <ArrowRight />
            </Button>
            {error && <p role="alert">{error}</p>}
          </form>
          <div className="opsBlock">
            <Activity />
            <h2>Investigate without a key</h2>
            <p>
              Compare datasets, inspect GitHub Actions or analyze an application trace. The public tools
              work independently of the private workspace.
            </p>
            <Button variant="outline" onClick={investigate}>
              Open investigation
              <ArrowRight />
            </Button>
            <p>
              <a
                href="https://github.com/splash0047/Ai-Root-causeAnalyzer/blob/main/docs/operations.md"
                rel="noreferrer"
                target="_blank"
              >
                Read the setup guide ↗
              </a>
            </p>
          </div>
        </div>
      </div>
    )
  return (
    <div className="operations" aria-busy={busy}>
      <div className="opsRow">
        <h1>Operations</h1>
        <Button
          variant="outline"
          disabled={busy}
          onClick={() =>
            perform(async () => {
              await reload()
              if (detail && !detail.preview) setDetail(await api('/incidents/' + detail.id))
            })
          }
        >
          <RefreshCw />
          Refresh
        </Button>
        <small>
          {data.actor?.login} · {data.actor?.role}
        </small>
        <Button variant="ghost" disabled={busy} onClick={disconnect}>
          Disconnect
        </Button>
      </div>
      <div className="opsTabs">
        {[
          'Incidents',
          'Services',
          'Activity',
          'Knowledge',
          ...(owner ? ['Integrations', 'Settings'] : []),
        ].map((t) => (
          <button
            key={t}
            aria-pressed={t === tab}
            onClick={() => {
              window.history.replaceState({}, '', '#incidents')
              setTab(t)
              setDetail(null)
              setError('')
            }}
          >
            {t}
          </button>
        ))}
      </div>
      {error && <p role="alert">{error}</p>}
      {tab === 'Incidents' &&
        (detail ? (
          <>
            {!detail.preview &&
              data.incidents.some(
                (x) =>
                  x.id === detail.id && (x.revision !== detail.revision || x.count !== detail.count),
              ) && (
                <p role="alert">
                  New incident activity. Refresh to load the latest evidence before editing.
                </p>
              )}
            <Incident
              key={detail.id + detail.revision}
              item={detail}
              back={() => {
                setDetail(null)
                window.history.replaceState({}, '', '#incidents')
              }}
              save={data.actor?.role === 'viewer' ? null : save}
              perform={perform}
              preview={detail.preview}
              explain={
                owner &&
                data.explanation_enabled &&
                (() => api('/incidents/' + detail.id + '/explain', {}))
              }
            />
          </>
        ) : (
          <Overview owner={owner} data={data} open={open} setTab={setTab} verify={verify} />
        ))}
      {['Activity', 'Knowledge'].includes(tab) && (
        <ActivityFeed key={tab} api={api} view={tab} owner={owner} open={open} perform={perform} />
      )}
      {tab === 'Services' && (
        <div className="opsBlock">
          <h2>Reporting services</h2>
          <p>Event counts and last receipt. A quiet service may have stopped sending data.</p>
          {!data.services.length && <p>No service has sent an event yet.</p>}
          {data.services.map((row) => (
            <div key={row.name} className="opsRow service">
              <strong>{row.name}</strong>
              <span>{row.events} events</span>
              <small>{new Date(row.last * 1000).toLocaleString()}</small>
            </div>
          ))}
        </div>
      )}
      {tab === 'Integrations' && (
        <Integrations data={data} api={api} perform={perform} reload={reload} />
      )}
      {owner && tab === 'Settings' && (
        <>
          <TeamSpaces data={data} api={api} perform={perform} reload={reload} />
          <WorkspaceSettings data={data} api={api} perform={perform} reload={reload} />
          <Notifications data={data} api={api} perform={perform} reload={reload} />
        </>
      )}
    </div>
  )
}
