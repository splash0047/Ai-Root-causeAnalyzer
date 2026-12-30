import { useEffect, useState } from 'react'
import { base } from '../api'
import { Button } from './ui/button'

export default function Health() {
  const [data, setData] = useState()
  const [refresh, setRefresh] = useState(0)
  useEffect(() => {
    let live = true
    async function load() {
      try {
        const response = await fetch(base + '/health?history=true', {
          cache: 'no-store',
          credentials: 'omit',
          redirect: 'error',
          signal: AbortSignal.timeout(15000),
        })
        const info = await response.json()
        if (![200, 503].includes(response.status) || !['healthy', 'degraded'].includes(info.status))
          throw Error()
        if (live) setData({ ...info, at: Date.now() })
      } catch {
        if (live) setData({ at: Date.now(), status: 'unreachable' })
      }
    }
    load()
    const id = setInterval(() => {
      if (!document.hidden) load()
    }, 60000)
    return () => {
      live = false
      clearInterval(id)
    }
  }, [refresh])
  const labels = {
    healthy: 'Backend operational',
    degraded: 'Degraded service',
    unreachable: 'Unable to reach backend',
  }
  return (
    <section className="operations">
      <div className="opsRow">
        <h1>Service status</h1>
        <Button
          variant="outline"
          onClick={() => {
            setData(null)
            setRefresh(refresh + 1)
          }}
        >
          Check again
        </Button>
      </div>
      <section className="healthPanel opsBlock" aria-live="polite">
        <h2>{data ? labels[data.status] : 'Checking backend…'}</h2>
        {data && <time>Checked {new Date(data.at).toLocaleString()} · Refreshes every minute</time>}
        {data &&
          data.status !== 'unreachable' &&
          [
            ['Model', data.model_loaded],
            ['Incident worker', data.worker_alive],
            [
              'Database',
              data.database === 'postgresql',
              data.database === 'postgresql' ? 'PostgreSQL' : data.database,
            ],
            ['Recovery storage', ['verified', 'postgres'].includes(data.storage), data.storage],
          ].map(([name, ok, description]) => (
            <div className="healthItem" key={name}>
              {name}
              <b data-ok={ok}>{description || (ok ? 'Ready' : 'Unavailable')}</b>
            </div>
          ))}
        {data?.hours && (
          <>
            <h3>Probe history · Last 24 hours</h3>
            <div
              className="healthStrip"
              role="img"
              aria-label={data.hours.map((h) => h.count + ' checks, ' + h.failed + ' failed').join('. ')}
            >
              {data.hours.map((h) => (
                <i
                  key={h.start}
                  title={
                    new Date(h.start * 1000).toLocaleString() +
                    ' · ' +
                    h.count +
                    ' checks · ' +
                    h.failed +
                    ' failed'
                  }
                  className={h.failed ? 'poor' : h.count >= 11 ? 'ok' : h.count ? 'partial' : ''}
                />
              ))}
            </div>
            <p>
              {data.hours.reduce((n, h) => n + h.count, 0)} checks received ·{' '}
              {data.hours.reduce((n, h) => n + h.failed, 0)} failed checks
            </p>
            <small>
              Each bar covers one hour, oldest first. Green means at least 11 successful checks, amber
              means partial coverage, orange means failures and grey means no observations. History
              resets on restart. An outage can prevent requests from reaching the server.
            </small>
          </>
        )}
      </section>
    </section>
  )
}
