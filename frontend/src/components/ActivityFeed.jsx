import { ServiceLinks } from './TraceReplay'
import { useEffect, useState } from 'react'
import { Button } from './ui/button'
import { Input } from './ui/input'
import { Textarea } from './ui/textarea'
import { toast } from 'sonner'
export default function ActivityFeed({ api, open, owner, view, perform }) {
  const [data, setData] = useState()
  const [error, setError] = useState('')
  const [q, setQ] = useState('')
  const [type, setType] = useState('all')
  const [refresh, setRefresh] = useState(0)
  useEffect(() => {
    let current = true
    function load() {
      api('/feed')
        .then((result) => {
          if (current) {
            setData(result)
            setError('')
          }
        })
        .catch((err) => {
          if (current) setError(err.message)
        })
    }
    load()
    const timer = setInterval(() => {
      if (!document.hidden) load()
    }, 30000)
    return () => {
      current = false
      clearInterval(timer)
    }
  }, [api, refresh])
  const reload = () => setRefresh((x) => x + 1)
  if (error)
    return (
      <section role="alert">
        {error} <Button onClick={reload}>Try again</Button>
      </section>
    )
  if (!data) return <p>Loading recent activity…</p>
  const match = (row) => Object.values(row).join(' ').toLowerCase().includes(q.trim().toLowerCase())
  const books = data.runbooks.filter(match)
  const history = data.history.filter(match)
  const events = data.events.filter((e) => (type === 'all' || type === e.kind) && match(e))
  function add(e) {
    e.preventDefault()
    const form = e.currentTarget
    const body = Object.fromEntries(new FormData(form))
    perform(async () => {
      await api('/runbooks', body)
      form.reset()
      reload()
      toast.success('Runbook added')
    })
  }
  if (view === 'Knowledge')
    return (
      <>
        <section className="opsBlock">
          <div className="opsRow">
            <h2>Knowledge base</h2>
            <Input
              type="search"
              aria-label="Search knowledge"
              placeholder="Search notes or service"
              value={q}
              onChange={(e) => setQ(e.target.value)}
            />
          </div>
          {owner && (
            <details>
              <summary>Add a service runbook</summary>
              <form onSubmit={add}>
                <label>
                  Exact service name
                  <Input name="service" required maxLength={120} />
                </label>
                <label>
                  Runbook title
                  <Input name="title" required minLength={3} maxLength={100} />
                </label>
                <label>
                  Checks and recovery steps
                  <Textarea
                    name="text"
                    required
                    minLength={5}
                    maxLength={1500}
                    placeholder="Omit credentials and personal information."
                  />
                </label>
                <Button>Save runbook</Button>
              </form>
            </details>
          )}
          {!books.length && (
            <p>No matching runbooks. Ask Rootcause retrieves runbooks for the affected service.</p>
          )}
          {books.map((r) => (
            <article className="lead" key={r.id}>
              <b>
                {r.service} · {r.title}
              </b>
              <p>{r.text}</p>
              {owner && (
                <Button
                  variant="ghost"
                  onClick={() =>
                    perform(async () => {
                      if (confirm('Remove this runbook?')) {
                        await api('/runbooks/' + r.id + '/remove', {})
                        reload()
                      }
                    })
                  }
                >
                  Remove
                </Button>
              )}
            </article>
          ))}
        </section>
        <section className="opsBlock">
          <h2>Verified recovery notes</h2>
          {!history.length && <p>Verified resolutions with notes will appear here.</p>}
          {history.map((row) => (
            <article className="lead" key={row.id}>
              <b>
                {row.service} · {row.title}
              </b>
              <p>{row.resolution}</p>
              <Button variant="outline" onClick={() => open(row.id)}>
                View incident
              </Button>
            </article>
          ))}
        </section>
      </>
    )
  return (
    <>
      <section className="opsBlock">
        <h2>Live service calls</h2>
        <p>
          Parent and child spans from the latest 500 events. Use the search below to narrow the trace.
        </p>
        <ServiceLinks events={events} />
      </section>
      <section className="opsBlock">
        <h2>Rising metrics</h2>
        {data.trends.length === 0 ? (
          <p>No sustained rise detected in recent readings.</p>
        ) : (
          data.trends.map((t) => (
            <div className="lead" key={t.service + t.metric + t.environment}>
              <strong>
                {t.service} · {t.environment}
              </strong>
              <p>
                {t.metric} rose over {t.samples} readings to {(100 * t.reading).toFixed(1)}%. At the same
                rate it could reach {Math.round(t.limit * 100)}% in about {t.minutes} min.
              </p>
            </div>
          ))
        )}
        <small>
          Linear projection from recent samples. Only windows with at least five increasing readings over
          a minute are considered.
        </small>
      </section>
      <section className="opsBlock">
        <div className="opsRow">
          <h2>Recent events</h2>
          <Input
            type="search"
            aria-label="Search events"
            placeholder="Service, release or trace"
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
          <select aria-label="Event type" value={type} onChange={(e) => setType(e.target.value)}>
            {['all', 'deploy', 'error', 'sample', 'recovery', 'edit'].map((t) => (
              <option key={t}>{t}</option>
            ))}
          </select>
          <Button variant="outline" onClick={reload}>
            Reload events
          </Button>
        </div>
        <small>
          {events.length} matches across the latest {data.events.length} normalized events. Up to 500
          events are available.
        </small>
        {events.slice(0, 100).map((e) => (
          <div className="opsRow service" key={e.id}>
            <strong>
              {e.service} · {e.kind}
            </strong>
            <span>
              {e.signal || e.metric || e.release}
              {e.value != null ? ' · ' + e.value : ''}
            </span>
            <small>
              {e.environment} · {e.source} · {new Date(e.at * 1000).toLocaleString()}
            </small>
            {e.trace && (
              <Button
                variant="ghost"
                onClick={() => {
                  setQ(e.trace)
                  setType('all')
                }}
              >
                Trace {e.trace.slice(0, 8)}
              </Button>
            )}
            {e.incident && (
              <Button variant="outline" onClick={() => open(e.incident)}>
                Investigate
              </Button>
            )}
          </div>
        ))}
        {events.length > 100 && (
          <p>Showing the first 100 matches. Narrow your search for older events.</p>
        )}
      </section>
    </>
  )
}
