import { useState } from 'react'
import { base } from '../api'
import { Button } from './ui/button'
import { Input } from './ui/input'
import { toast } from 'sonner'

export default function WorkspaceSettings({ data, api, reload, perform }) {
  const [login, setLogin] = useState('')
  const [role, setRole] = useState('viewer')
  async function invite() {
    await api('/members', { login: login.trim(), role })
    setLogin('')
    await reload()
    toast.success('Workspace access saved')
  }
  const healthUrl = base + '/health'
  async function copyHealthUrl() {
    try {
      await navigator.clipboard.writeText(healthUrl)
      toast.success('Health URL copied')
    } catch {
      toast.error('Select the health URL and copy it manually.')
    }
  }

  async function archive() {
    const result = await api('/archive', {})
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([result.archive], { type: 'application/octet-stream' }))
    a.download = 'rootcause-' + new Date().toISOString().slice(0, 10) + '.rca'
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 2000)
  }
  return (
    <>
      <section className="opsBlock">
        <h2>Team access</h2>
        <p>
          Register a GitHub App under Integrations first. Grant access to an existing GitHub username.
          Viewers can read all incidents and responders can also edit them. Only the owner manages
          settings.
        </p>
        <form
          className="opsRow"
          onSubmit={(e) => {
            e.preventDefault()
            perform(invite)
          }}
        >
          <label>
            GitHub username
            <Input
              required
              pattern="[A-Za-z0-9\-]{1,39}"
              value={login}
              onChange={(e) => setLogin(e.target.value)}
            />
          </label>
          <label>
            Role
            <select value={role} onChange={(e) => setRole(e.target.value)}>
              <option value="viewer">Viewer</option>
              <option value="responder">Responder</option>
            </select>
          </label>
          <Button>Grant access</Button>
        </form>
        {data.members?.map((m) => (
          <div className="opsRow service" key={m.id}>
            <strong>@{m.login}</strong>
            {m.role}
            <Button
              variant="outline"
              onClick={() =>
                perform(async () => {
                  if (confirm('Revoke access for @' + m.login + '?')) {
                    await api('/members/' + m.id + '/remove', {})
                    await reload()
                  }
                })
              }
            >
              Revoke
            </Button>
          </div>
        ))}
      </section>
      {base === 'https://splash0047-rca-backend.hf.space' && (
        <section className="opsBlock">
          <h2>Uptime monitoring</h2>
          <p>
            Check the public health endpoint every five minutes with a free UptimeRobot account.
            Copy the URL below, paste it into “Website to monitor” and finish account setup.
            If you already have an account, add an HTTP monitor in your dashboard.
          </p>
          <div className="opsRow">
            <Input
              aria-label="Public health URL"
              value={healthUrl}
              onFocus={(event) => event.target.select()}
              readOnly
            />
            <Button type="button" variant="outline" onClick={copyHealthUrl}>
              Copy health URL
            </Button>
          </div>
          <div className="opsRow">
            <a href="https://dashboard.uptimerobot.com/sign-up" target="_blank" rel="noreferrer">
              Set up UptimeRobot
            </a>
            <a href="https://dashboard.uptimerobot.com/login" target="_blank" rel="noreferrer">
              Sign in to UptimeRobot
            </a>
            <a
              href="https://github.com/splash0047/Ai-Root-causeAnalyzer/actions/workflows/availability.yml?query=event%3Aschedule"
              target="_blank"
              rel="noreferrer"
            >
              Check GitHub timer history
            </a>
          </div>
        </section>
      )}
      <section className="opsBlock">
        <h2>Incident backup</h2>
        <p>
          {data.storage}.{' '}
          {data.storage.startsWith('SQLite') &&
            'The hosted disk can reset after a restart. Save an archive before redeployment.'}
        </p>
        {data.recovery && (
          <p role="status">
            {data.recovery.failed
              ? 'Snapshot failed. Automatic retries are active.'
              : 'Version ' +
                data.recovery.version +
                ' · ' +
                (data.recovery.restored ? 'Recovered at startup' : 'First startup') +
                ' · Last verified ' +
                new Date(data.recovery.verified * 1000).toLocaleString()}
            . Keep a separate incident export.
          </p>
        )}
        <p>
          Encrypted exports include incident notes and events. They exclude credentials, team access and
          delivery settings. Restore requires the same vault key and an empty workspace. The archive
          limit is 2 MB.
        </p>
        <Button variant="outline" onClick={() => perform(archive)}>
          Download encrypted backup
        </Button>
        <label>
          Restore an archive
          <Input
            type="file"
            accept=".rca"
            onChange={(e) => {
              const file = e.target.files[0]
              e.target.value = ''
              if (file && confirm('Restore this archive to an empty workspace?'))
                perform(async () => {
                  if (file.size > 2000000) throw Error('Archive exceeds 2 MB')
                  const result = await api('/restore', { archive: await file.text() })
                  await reload()
                  toast.success(result.restored + ' incidents restored')
                })
            }}
          />
        </label>
      </section>
    </>
  )
}
