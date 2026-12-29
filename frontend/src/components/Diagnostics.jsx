import { useState, useRef, useEffect } from 'react'
import {
  ArrowUpRight,
  ArrowRight,
  Terminal,
  Workflow,
  Table2,
  ShieldCheck,
  CircleAlert,
} from 'lucide-react'
import { Tabs, TabsList, TabsTrigger, TabsContent } from './ui/tabs'
import { Input } from './ui/input'
import { Button } from './ui/button'
import { Textarea } from './ui/textarea'
import Monitor from './Monitor'
import { InlineAssistant } from './Assistant'
import { singleFinding } from '../analysis/assistant'
import { inspectRun, runPath } from '../analysis/sources'
import { inspectLog } from '../analysis/logs'

const sample = `Traceback (most recent call last):
  File "checkout/client.py", line 48, in load_cart
    socket.connect(address)
ConnectionRefusedError: [Errno 111] Connection refused

During handling of the above exception, another exception occurred:
RuntimeError: Could not load cart`

function LogReader() {
  const [text, setText] = useState('')
  const [result, setResult] = useState()
  const [error, setError] = useState('')
  function edit(value) {
    setText(value)
    setResult(null)
    setError('')
  }
  function analyze() {
    try {
      setResult(inspectLog(text))
    } catch (e) {
      setError(e.message)
    }
  }
  return (
    <>
      <h2>Read an error log</h2>
      <p>Paste one Python, Node.js or Java stack trace. Remove secrets and personal data first.</p>
      <Textarea
        aria-label="Error log"
        placeholder="Paste a stack trace or a failed build excerpt…"
        className="h-48 my-5"
        value={text}
        onChange={(e) => edit(e.target.value)}
        spellCheck={false}
      />
      <div className="flex items-center gap-3 flex-wrap">
        <Button onClick={analyze} disabled={!text.trim()} size="lg">
          Find error
          <ArrowRight />
        </Button>
        <Button variant="outline" onClick={() => edit(text ? '' : sample)}>
          {text ? 'Clear log' : 'Try example'}
        </Button>
        <span className="flex items-center gap-2 text-muted-foreground text-sm sm:ml-auto">
          <ShieldCheck />
          Processed in this tab only
        </span>
      </div>
      {error && <p role="alert">{error}</p>}
      {result && (
        <section className="diagnosis" aria-live="polite">
          <h3>
            <CircleAlert />
            {result.title}
          </h3>
          <pre>
            Line {result.line} · {result.text}
            {result.frame && '\n' + result.frame}
          </pre>
          <p>
            <strong>Next check</strong> · {result.advice}
          </p>
          <InlineAssistant
            item={singleFinding(
              'Application log',
              result.title,
              'Line ' + result.line + ' · ' + result.title,
              result.advice,
              result.frame,
            )}
          />
          {result.alternatives.map((item) => (
            <p key={item.code}>
              Also check {item.title} · line {item.line} · {item.evidence}
            </p>
          ))}
        </section>
      )}
    </>
  )
}

function RunReader({ logs, token, connected }) {
  const [url, setURL] = useState('')
  const [run, setRun] = useState()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const request = useRef()
  useEffect(() => () => request.current?.abort(), [])
  async function submit(event) {
    event.preventDefault()
    setError('')
    setBusy(true)
    setRun(null)
    request.current = new AbortController()
    try {
      if (connected && runPath(url).repo.toLowerCase() !== connected.toLowerCase())
        throw Error('Use a run from the connected repository, or disconnect to switch.')
      setRun(await inspectRun(url, request.current.signal, token))
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <>
      <p>
        {connected
          ? 'Use a run from ' + connected + '.'
          : 'Paste a public run URL, or connect above for private access.'}{' '}
        Annotations depend on GitHub permissions.
      </p>
      <form onSubmit={submit} className="flex max-sm:flex-col gap-3 my-5">
        <Input
          className="h-10"
          aria-label="GitHub Actions run URL"
          value={url}
          disabled={busy}
          type="url"
          required
          placeholder="https://github.com/owner/repo/actions/runs/…"
          onChange={(e) => {
            setURL(e.target.value)
            setRun(null)
            setError('')
          }}
        />
        <Button disabled={busy || !url.trim()} size="lg">
          {busy ? 'Checking…' : 'Inspect run'}
          <ArrowRight />
        </Button>
      </form>
      {error && <p role="alert">{error}</p>}
      {run && (
        <div aria-live="polite">
          <h3>
            {run.repo} · {run.workflow} #{run.id}
          </h3>
          <p>
            {run.commit} · {run.jobs.length} of {run.total} jobs shown · {run.failures.length} failed or
            blocked
          </p>
          {run.jobs.length === 0 && (
            <p>GitHub returned no jobs. Check the run page for workflow errors.</p>
          )}
          {run.failures.map((job) => (
            <section key={job.href} className="diagnosis">
              <h3>
                <CircleAlert />
                {job.name} · {job.status}
              </h3>
              {job.step && (
                <p>
                  Step {job.step.number} · <strong>{job.step.name}</strong>
                </p>
              )}
              {job.annotation ? (
                <pre>
                  {job.annotation.path} · line {job.annotation.start_line}
                  {'\n'}
                  {job.annotation.message}
                </pre>
              ) : (
                <p>
                  {job.unavailable ? 'Annotations unavailable.' : 'No specific error annotation loaded.'}{' '}
                  Check the monitor report for automatic analysis.
                </p>
              )}
              <div className="flex gap-3 flex-wrap mt-4">
                <Button asChild variant="outline">
                  <a href={job.href} target="_blank" rel="noreferrer">
                    Open job
                    <ArrowUpRight />
                  </a>
                </Button>
                <Button variant="ghost" onClick={logs}>
                  Paste log
                  <ArrowRight />
                </Button>
              </div>
            </section>
          ))}
          {run.jobs
            .filter((job) => !run.failures.includes(job))
            .map((job) => (
              <div className="job" key={job.href}>
                <a href={job.href} target="_blank" rel="noreferrer">
                  {job.name}
                </a>
                <small>{job.status}</small>
              </div>
            ))}
        </div>
      )}
    </>
  )
}

export default function Diagnostics({ children }) {
  const [tab, setTab] = useState('datasets')
  return (
    <Tabs value={tab} onValueChange={setTab} className="gap-5">
      <TabsList aria-label="Investigation type" className="sourceTabs max-sm:w-full">
        <TabsTrigger value="datasets">
          <Table2 />
          Datasets
        </TabsTrigger>
        <TabsTrigger value="github">
          <Workflow />
          GitHub Actions
        </TabsTrigger>
        <TabsTrigger value="logs">
          <Terminal />
          Error logs
        </TabsTrigger>
      </TabsList>
      <TabsContent value="datasets" forceMount hidden={tab !== 'datasets'}>
        {children}
      </TabsContent>
      <TabsContent value="github" forceMount hidden={tab !== 'github'} className="workspace diagnostic">
        <Monitor>
          {(token, connected) => (
            <RunReader token={token} connected={connected} logs={() => setTab('logs')} />
          )}
        </Monitor>
      </TabsContent>
      <TabsContent value="logs" forceMount hidden={tab !== 'logs'} className="workspace diagnostic">
        <LogReader />
      </TabsContent>
    </Tabs>
  )
}
