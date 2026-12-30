import { useState } from 'react'
import { base } from '../api'
import { Button } from './ui/button'
import { Input } from './ui/input'

export default function TeamSpaces({ data, api, perform, reload }) {
  const [issued, setIssued] = useState(null)
  if (!data.workspaces?.length) return null

  function change(team, action) {
    if (
      team.enabled &&
      !window.confirm(
        'Invalidate both keys for ' + team.slot + '? Existing records will stay in this workspace.',
      )
    )
      return
    perform(async () => {
      setIssued(null)
      const result = await api('/workspaces/' + team.slot + '/' + action, {})
      if (result.rct) setIssued({ ...result, slot: team.slot })
      await reload()
    })
  }
  return (
    <section className="opsBlock">
      <h2>Separate team workspaces</h2>
      <p>
        Each team has its own incidents, events and history in PostgreSQL. The server and backup capacity
        are shared. Use one workspace per trusted team.
      </p>
      {data.workspaces.map((team) => (
        <div className="opsRow service" key={team.slot}>
          <strong>Team {team.slot}</strong>
          <span>{team.enabled ? 'Active' : team.created ? 'Disabled · data retained' : 'Unused'}</span>
          {team.enabled ? (
            <>
              <Button variant="outline" onClick={() => change(team, 'rotate')}>
                Rotate keys
              </Button>
              <Button variant="ghost" onClick={() => change(team, 'disable')}>
                Disable
              </Button>
            </>
          ) : (
            <Button variant="outline" onClick={() => change(team, 'enable')}>
              {team.created ? 'Reopen with existing data' : 'Create workspace'}
            </Button>
          )}
        </div>
      ))}
      {issued && (
        <div className="opsBlock" role="region" aria-label="Workspace keys">
          <h3>Team {issued.slot} · Save these keys now</h3>
          <p>
            Store both in a password manager. You can rotate the keys if lost. Disconnect and open
            Operations with the responder key to investigate and update incidents.
          </p>
          <label>
            Responder key
            <Input readOnly value={issued.rct} onFocus={(e) => e.target.select()} />
          </label>
          <p>
            Send application events to <code>{base}/hooks/events</code> with the sender key as a bearer
            token. Keep the responder key out of your application.
          </p>
          <label>
            Sender key
            <Input readOnly value={issued.rci} onFocus={(e) => e.target.select()} />
          </label>
          <Button variant="outline" onClick={() => setIssued(null)}>
            Hide keys
          </Button>
        </div>
      )}
    </section>
  )
}
