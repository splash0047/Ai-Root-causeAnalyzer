import { useState, useEffect } from 'react'
import { ArrowUpRight, ShieldCheck, ClipboardCopy } from 'lucide-react'
import { toast } from 'sonner'
import { base } from '../api'
import { Button } from './ui/button'
import { Input } from './ui/input'
import { Dialog, DialogContent, DialogTitle, DialogDescription } from './ui/dialog'

const providers = {
  events: [
    'Custom events',
    'Send an event or batch with service, environment, timestamp, message and an optional trace or recovery key.',
  ],
  logs: ['OpenTelemetry logs', 'OTLP/HTTP JSON · Error and fatal records only.'],
  traces: ['OpenTelemetry traces', 'OTLP/HTTP JSON · Error spans with service.name and trace IDs.'],
  metrics: ['OpenTelemetry metrics', 'OTLP/HTTP JSON · Supported utilization and error ratio gauges.'],
  alerts: [
    'Prometheus Alertmanager',
    'Send grouped firing and resolved alerts with a service or job label.',
  ],
  grafana: ['Grafana', 'Use the default webhook contact point with a service or job label.'],
  sentry: [
    'Sentry',
    'Add an internal integration webhook and enter the Sentry client secret to validate signed events.',
  ],
  deploy: ['Release events', 'Send service, environment and release after each deployment.'],
  docker: ['Docker', 'Forward Docker Engine OOM, die and restart events.'],
  kubernetes: ['Kubernetes', 'Forward Warning events using a cluster event exporter.'],
  mongodb: ['MongoDB', 'Forward normalized slow operation logs with a service name.'],
  postgresql: ['PostgreSQL', 'Forward structured log messages with a service name.'],
  cloudwatch: ['AWS CloudWatch', 'Route alarm state changes through an EventBridge API destination.'],
  vercel: ['Vercel', 'Forward project deployment events through an authenticated relay.'],
  netlify: ['Netlify', 'Forward ready and error events through an authenticated relay.'],
}
const date = (x) => (x ? new Date(x * 1000).toLocaleString() : 'No events yet')

function GitHub({ api, perform }) {
  const [status, setStatus] = useState(null)
  const [account, setAccount] = useState(null)
  const [waiting, setWaiting] = useState(false)
  useEffect(() => {
    let active = true
    api('/github/status')
      .then((s) => {
        if (active) setStatus(s)
      })
      .catch(() => {
        if (active) setStatus({ error: true })
      })
    return () => {
      active = false
    }
  }, [api])
  async function authorize() {
    const popup = window.open('about:blank', 'rcaGithub', 'popup,width=760,height=790')
    if (!popup) throw Error('Allow a popup for GitHub authorization.')
    setWaiting(true)
    let channel
    let timer
    let closed
    try {
      const setup = await api('/github/start', {})
      channel = new BroadcastChannel('rootcause-' + setup.state)
      const pending = new Promise((resolve, reject) => {
        timer = setTimeout(() => reject(Error('Authorization expired. Try again.')), 600000)
        closed = setInterval(() => {
          if (popup.closed) reject(Error('GitHub authorization closed.'))
        }, 750)
        channel.onmessage = (event) => {
          if (event.data?.state === setup.state) resolve(event.data)
        }
      })
      if (setup.mode === 'register') {
        const form = document.createElement('form')
        const input = document.createElement('input')
        form.method = 'post'
        form.target = 'rcaGithub'
        form.action = 'https://github.com/settings/apps/new?state=' + encodeURIComponent(setup.state)
        input.name = 'manifest'
        input.type = 'hidden'
        input.value = JSON.stringify(setup.manifest)
        form.append(input)
        document.body.append(form)
        form.submit()
        form.remove()
      } else {
        popup.location.href =
          'https://github.com/login/oauth/authorize?' +
          new URLSearchParams({
            client_id: setup.client,
            redirect_uri: setup.redirect,
            state: setup.state,
          })
      }
      const result = await api('/github/finish', await pending)
      if (result.slug) setStatus({ configured: true, slug: result.slug })
      else setAccount(result)
    } finally {
      clearTimeout(timer)
      clearInterval(closed)
      channel?.close()
      popup.close()
      setWaiting(false)
    }
  }
  return (
    <section className="opsBlock">
      <h3>GitHub App</h3>
      <p>
        Register a private GitHub App once for this workspace, then install it on selected repositories.
        The backend reads failed job logs temporarily and stores normalized findings. Use the Actions
        monitor instead to keep raw logs inside GitHub.
      </p>
      {status?.error ? (
        <p role="alert">Unable to load GitHub App settings.</p>
      ) : (
        <div className="opsRow">
          <Button disabled={!status || waiting} onClick={() => perform(authorize)}>
            {waiting
              ? 'Waiting for GitHub…'
              : status?.configured
                ? 'Sign in with GitHub'
                : 'Register GitHub App'}
            <ArrowUpRight />
          </Button>
          {status?.slug && (
            <Button asChild variant="outline">
              <a
                href={
                  'https://github.com/apps/' + encodeURIComponent(status.slug) + '/installations/new'
                }
                target="_blank"
                rel="noreferrer"
              >
                Select repositories <ArrowUpRight />
              </a>
            </Button>
          )}
        </div>
      )}
      {account && (
        <>
          <p>
            Signed in as {account.login} · {account.repositories.length} accessible repositories
          </p>
          {account.repositories.map((repo) => (
            <div className="opsRow" key={repo}>
              {repo}
              <a href={'https://github.com/' + repo + '/actions'} target="_blank" rel="noreferrer">
                View builds ↗
              </a>
            </div>
          ))}
        </>
      )}
    </section>
  )
}

export function Integrations({ data, api, perform, reload }) {
  const [selected, setSelected] = useState('')
  const [credential, setCredential] = useState('')
  const [secret, setSecret] = useState('')
  const info = data.sources.find((s) => s.name === selected)
  const endpoint =
    base + (['logs', 'traces', 'metrics'].includes(selected) ? '/v1/' : '/hooks/') + selected
  function close() {
    setSelected('')
    setSecret('')
    setCredential('')
  }
  async function configure() {
    if (
      info.configured &&
      !confirm('Replace this connection credential? Existing senders must be updated.')
    )
      return
    if (selected === 'sentry') {
      await api('/sentry', { secret })
      setSecret('')
      toast.success('Sentry signing secret saved')
    } else {
      const reply = await api('/integrations/' + selected + '/rotate', {})
      setCredential(reply.token)
    }
    await reload()
  }
  return (
    <>
      <GitHub api={api} perform={perform} />
      <div className="opsRow">
        <h2>Event sources</h2>
        <a
          href="https://github.com/splash0047/Ai-Root-causeAnalyzer/blob/main/docs/operations.md"
          target="_blank"
          rel="noreferrer"
        >
          Setup guide ↗
        </a>
      </div>
      <p>Give each sender its own credential. Keep the workspace key private. {data.storage}.</p>
      <div className="providerGrid">
        {Object.entries(providers).map(([key, [label]]) => {
          const item = data.sources.find((s) => s.name === key)
          return (
            <button className="sourceCard" key={key} onClick={() => setSelected(key)}>
              <span>
                <strong>{label}</strong>
                <small>{date(item?.last)}</small>
              </span>
              <span className={'statusPill ' + (item?.configured ? 'connected' : '')}>
                {item?.configured ? 'Manage' : 'Set up'}
              </span>
            </button>
          )
        })}
      </div>
      <Dialog
        open={!!selected}
        onOpenChange={(open) => {
          if (!open) close()
        }}
      >
        <DialogContent className="max-h-[90dvh] overflow-auto">
          <DialogTitle>{providers[selected]?.[0]}</DialogTitle>
          <DialogDescription>{providers[selected]?.[1]}</DialogDescription>
          <div className="opsRow">
            <b>POST endpoint</b>
            <Button
              size="sm"
              variant="outline"
              onClick={() => perform(() => navigator.clipboard.writeText(endpoint))}
            >
              <ClipboardCopy />
              Copy
            </Button>
          </div>
          <code className="wrapCode">{endpoint}</code>
          {selected === 'sentry' ? (
            <label>
              Client secret
              <Input
                type="password"
                value={secret}
                onChange={(e) => setSecret(e.target.value)}
                autoComplete="new-password"
              />
            </label>
          ) : (
            <p>
              Send the token in the Authorization header as a Bearer credential. Each request accepts up
              to 2 MiB and {['logs', 'metrics', 'traces'].includes(selected) ? 2048 : 250} signals.
            </p>
          )}
          {credential ? (
            <>
              <p>Copy this token now. It will disappear when you close this window.</p>
              <Input readOnly type="password" value={credential} aria-label="New source credential" />
              <Button
                onClick={() =>
                  perform(async () => {
                    await navigator.clipboard.writeText(credential)
                    toast.success('Copied token')
                  })
                }
              >
                Copy token
              </Button>
            </>
          ) : (
            <Button
              disabled={selected === 'sentry' && secret.length < 16}
              onClick={() => perform(configure)}
            >
              <ShieldCheck />
              {selected === 'sentry'
                ? 'Save signing secret'
                : info?.configured
                  ? 'Rotate token'
                  : 'Generate source token'}
            </Button>
          )}
          {info?.configured && (
            <Button
              variant="outline"
              onClick={() =>
                perform(async () => {
                  if (confirm('Revoke this connection? Current senders will lose access.')) {
                    await api('/integrations/' + selected + '/revoke', {})
                    close()
                    await reload()
                  }
                })
              }
            >
              Revoke connection
            </Button>
          )}
        </DialogContent>
      </Dialog>
    </>
  )
}

export function Notifications({ api, data, perform, reload }) {
  const [policy, setPolicy] = useState(data.policy)
  const choices = ['slack', 'teams', 'discord', 'email', 'github', 'jira']
  return (
    <div className="opsBlock">
      <h2>Delivery settings</h2>
      {data.dead?.map((job) => (
        <div key={job.id} className="opsRow">
          <span>Failed {job.kind} job</span>
          <Button
            variant="outline"
            onClick={() =>
              perform(async () => {
                await api('/tasks/' + job.id + '/retry', {})
                await reload()
              })
            }
          >
            Retry job
          </Button>
        </div>
      ))}
      <p>
        Choose destinations for new incidents, severity changes and recoveries. Saving enables real
        delivery. Configure missing destinations in the backend secret store.
      </p>
      <div className="providerGrid">
        {choices.map((choice) => (
          <label className="opsOption" key={choice}>
            <input
              type="checkbox"
              disabled={!data.channels.includes(choice)}
              checked={policy.channels.includes(choice)}
              onChange={(e) =>
                setPolicy({
                  ...policy,
                  channels: e.target.checked
                    ? [...policy.channels, choice]
                    : policy.channels.filter((x) => x !== choice),
                })
              }
            />
            {
              {
                github: 'GitHub Issues',
                jira: 'Jira',
                teams: 'Microsoft Teams',
                slack: 'Slack',
                email: 'Email',
                discord: 'Discord',
              }[choice]
            }
            {!data.channels.includes(choice) && <small>Not configured</small>}
          </label>
        ))}
      </div>
      <div className="opsRow">
        <label className="opsOption">
          <input
            type="checkbox"
            checked={policy.critical_only}
            onChange={(e) => setPolicy({ ...policy, critical_only: e.target.checked })}
          />
          Critical incidents only
        </label>
        <label>
          Cooldown in minutes
          <Input
            type="number"
            min="1"
            max="1440"
            value={policy.cooldown}
            onChange={(e) => setPolicy({ ...policy, cooldown: +e.target.value })}
          />
        </label>
      </div>
      <Button
        onClick={() =>
          perform(async () => {
            await api('/notifications', policy)
            await reload()
            toast.success('Notification policy saved')
          })
        }
      >
        Save delivery settings
      </Button>
      <p>
        {data.queue} queued tasks · {data.failed} exhausted retries
      </p>
    </div>
  )
}
