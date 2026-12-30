import TraceReplay from './TraceReplay'
import { InlineAssistant } from './Assistant'
import { useState } from 'react'
import { ArrowLeft, Download, ClipboardCopy } from 'lucide-react'
import { Button } from './ui/button'
import { Input } from './ui/input'
import { Textarea } from './ui/textarea'
import { responsePlan } from '../analysis/response'
import { toast } from 'sonner'

export default function Incident({ item, back, save, perform, preview, explain }) {
  const [edit, setEdit] = useState({
    state: item.state,
    owner: item.owner,
    resolution: item.resolution,
    verified: item.verified,
    confirmed_cause: item.confirmed_cause || '',
  })
  const [summary, setSummary] = useState('')
  const plan = responsePlan(item)
  function download() {
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([plan], { type: 'text/markdown' }))
    a.download = 'incident-' + item.id + '.md'
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 1000)
  }
  return (
    <>
      <div className="opsRow">
        <Button variant="ghost" onClick={back}>
          <ArrowLeft />
          All incidents
        </Button>
        <Button variant="outline" onClick={download}>
          <Download />
          Export plan
        </Button>
      </div>
      <InlineAssistant item={item} />
      {preview && (
        <p className="notice">
          Verification exercise · These three events were rolled back. {item.duplicates} duplicate
          deliveries were ignored.
        </p>
      )}
      <div className="opsBlock">
        <div className="opsRow">
          <span className="statusPill">
            {item.environment} / {item.service}
          </span>
          <small>
            {item.count} occurrence{item.count === 1 ? '' : 's'} · {item.state}
          </small>
        </div>
        <h2>{item.title}</h2>
        <p>Investigate these explanations in order. Timing alone cannot establish a cause.</p>
        {item.hypotheses.map((h, i) => (
          <article key={h.title} className="lead">
            <strong>
              {i + 1}. {h.title}
            </strong>{' '}
            <span className="statusPill">{h.strength}</span>
            <p>{h.reason}</p>
            <p>
              <b>Next check</b> · {h.check}
            </p>
          </article>
        ))}
        {explain && !preview && item.hypotheses[0].code !== 'unknown' && (
          <details>
            <summary>Optional AI explanation</summary>
            <p>
              Send only the category names and evidence labels to OpenAI. Check the answer against the
              timeline.
            </p>
            {summary ? (
              <p>{summary}</p>
            ) : (
              <Button
                variant="outline"
                onClick={() =>
                  perform(async () => {
                    const result = await explain()
                    setSummary(result.explanation)
                  })
                }
              >
                Explain these signals
              </Button>
            )}
          </details>
        )}
      </div>
      <TraceReplay item={item} />
      <div className="opsBlock">
        <h2>Incident timeline</h2>
        {item.trace && <p>Trace · {item.trace}</p>}
        <ol className="incidentTimeline">
          {item.timeline.map((e, i) => (
            <li key={i} className={e.kind}>
              <time>{new Date(e.at * 1000).toLocaleString()}</time>
              <strong>{e.service}</strong> · {e.signal || e.kind} {e.component && ' · ' + e.component}
              {e.change && (
                <p>
                  {e.change.actor} · {e.change.state} · {e.change.owner || 'Unassigned'} ·{' '}
                  {e.change.resolution}
                </p>
              )}
              <small>
                {[e.source, e.release, e.step && 'Step ' + e.step, e.metric && e.metric + ' ' + e.value]
                  .filter(Boolean)
                  .join(' · ')}
              </small>
              {e.job && e.source === 'github' && (
                <a
                  href={
                    'https://github.com/' +
                    e.service +
                    '/actions' +
                    (e.run ? '/runs/' + e.run + '/job/' + e.job : '')
                  }
                  target="_blank"
                  rel="noreferrer"
                >
                  Job #{e.job} ↗
                </a>
              )}
            </li>
          ))}
        </ol>
      </div>
      {item.history.length > 0 && (
        <div className="opsBlock">
          <h2>Previous verified fixes</h2>
          {item.history.map((h) => (
            <p key={h.id}>
              {new Date(h.closed * 1000).toLocaleDateString()} ·{' '}
              {h.confirmed_cause && item.cause_options?.[h.confirmed_cause] + ' · '}
              {h.resolution}
            </p>
          ))}
        </div>
      )}
      <details className="opsBlock">
        <summary>Suggested fix and pull request checklist</summary>
        <pre className="plan">{plan}</pre>
        <Button
          variant="outline"
          onClick={() =>
            perform(async () => {
              await navigator.clipboard.writeText(plan)
              toast.success('Draft copied')
            })
          }
        >
          <ClipboardCopy />
          Copy draft
        </Button>
      </details>
      {!preview && save && (
        <form
          className="opsBlock"
          onSubmit={(e) => {
            e.preventDefault()
            save(edit)
          }}
        >
          <h2>Resolution</h2>
          <div className="opsRow">
            <label>
              Owner
              <Input
                maxLength={100}
                value={edit.owner}
                onChange={(e) => setEdit({ ...edit, owner: e.target.value })}
              />
            </label>
            <label>
              Status
              <select
                aria-label="Status"
                value={edit.state}
                onChange={(e) => setEdit({ ...edit, state: e.target.value, verified: false, confirmed_cause: '' })}
              >
                <option value="open">Open</option>
                <option value="investigating">Investigating</option>
                <option value="resolved">Resolved</option>
              </select>
            </label>
          </div>
          <label>
            What changed and how was recovery verified?
            <Textarea
              maxLength={600}
              required={edit.verified}
              value={edit.resolution}
              onChange={(e) => setEdit({ ...edit, resolution: e.target.value })}
            />
          </label>
          <label className="opsOption">
            <input
              type="checkbox"
              checked={edit.verified}
              disabled={edit.state !== 'resolved'}
              onChange={(e) => setEdit({ ...edit, verified: e.target.checked, confirmed_cause: '' })}
            />
            I verified recovery on the affected service
          </label>
          {edit.verified && item.cause_options && (
            <label>
              Confirmed cause (optional)
              <select
                value={edit.confirmed_cause}
                onChange={(e) => setEdit({ ...edit, confirmed_cause: e.target.value })}
              >
                <option value="">Cause still uncertain</option>
                {Object.entries(item.cause_options)
                  .sort(([, a], [, b]) => a.localeCompare(b))
                  .map(([code, title]) => (
                    <option key={code} value={code}>{title}</option>
                  ))}
              </select>
              <small>Choose only a verified cause. Two matching diagnoses can guide a future alert.</small>
            </label>
          )}
          <Button>Save incident</Button>
        </form>
      )}
    </>
  )
}
