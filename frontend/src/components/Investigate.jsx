import { memo, useEffect, useRef, useState } from 'react'
import {
  ArrowRight,
  ArrowUpRight,
  CircleHelp,
  Database,
  FileCheck2,
  FileUp,
  Layers,
  LockKeyhole,
  X,
} from 'lucide-react'
import { maxBytes } from '../analysis/csv'
import { examples, exampleFiles } from '../analysis/examples'

// A wireframe of two offset bell curves. Decorative, separate from report data.
const Signal = memo(function Signal() {
  return (
    <svg aria-hidden="true" className="signal" viewBox="0 0 480 150" fill="none">
      {Array.from({ length: 37 }, (_, i) => {
        const t = i / 36
        const curve = Array.from({ length: 161 }, (_, j) => {
          const x = j * 3
          const peak = (center, width) => Math.exp(-(((x - center) / width) ** 2))
          const y =
            104 +
            37 * t -
            (42 + 70 * t) * peak(126 + 75 * t, 54 + 25 * t) -
            (100 - 78 * t) * peak(303 + 36 * t, 64 - 10 * t)
          return x + ',' + y.toFixed(2)
        }).join(' ')
        return <polyline key={i} points={curve} stroke="currentColor" strokeWidth=".85" />
      })}
    </svg>
  )
})

function Upload({ index, file, setFile, busy }) {
  const [over, setOver] = useState(false)
  const input = useRef(null)
  const title = index ? 'Current' : 'Baseline'
  return (
    <section className="upload">
      <div className="row">
        {index ? <Layers /> : <Database />}
        <h2>{title}</h2>
        <small>{index ? '02' : '01'}</small>
      </div>
      <p>{index ? 'The batch you want to investigate.' : 'A reference batch from a healthy period.'}</p>
      <input
        type="file"
        hidden
        ref={input}
        accept=".csv,text/csv"
        aria-label={title}
        onChange={(event) => {
          setFile(event.target.files[0])
          event.target.value = ''
        }}
      />
      <div
        className={'zone' + (over ? ' over' : '')}
        onDragOver={(event) => {
          event.preventDefault()
          setOver(true)
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(event) => {
          event.preventDefault()
          setOver(false)
          if (!busy) setFile(event.dataTransfer.files.length === 1 ? event.dataTransfer.files[0] : null)
        }}
      >
        {file ? (
          <>
            <FileCheck2 size={26} />
            <strong>{file.name}</strong>
            <span>
              {file.count.toLocaleString()} rows · {file.headers.length} columns
            </span>
            <button className="plain" disabled={busy} onClick={() => setFile(undefined)}>
              <X />
              Remove
            </button>
          </>
        ) : (
          <button className="plain pick" disabled={busy} onClick={() => input.current.click()}>
            <FileUp size={27} strokeWidth={1.5} />
            <strong>
              Drop CSV here or <u>browse</u>
            </strong>
            <span>Up to 10 MiB</span>
          </button>
        )}
      </div>
    </section>
  )
}

export default function Investigate({ open, help, active }) {
  const [files, setFiles] = useState([null, null])
  const [mapping, setMapping] = useState({ prediction: '', label: '' })
  const [source, setSource] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const worker = useRef()
  const pending = useRef(null)
  const visible = useRef(active)
  useEffect(() => {
    visible.current = active
  }, [active])
  useEffect(() => () => worker.current?.terminate(), [])

  function send(payload) {
    if (!worker.current)
      worker.current = new Worker(new URL('../analysis/worker.js', import.meta.url), { type: 'module' })
    return new Promise((resolve, reject) => {
      worker.current.onmessage = ({ data }) => (data.error ? reject(Error(data.error)) : resolve(data))
      worker.current.onerror = () => reject(Error('Analysis failed. Reload this page and try again.'))
      worker.current.postMessage(payload)
    })
  }

  async function task(action) {
    if (pending.current) return
    pending.current = true
    setBusy(true)
    setError('')
    try {
      await action()
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
      pending.current = false
    }
  }

  async function load(index, file) {
    if (file === null) throw Error('Drop a single CSV in each area.')
    if (file?.size > maxBytes) throw Error('Each file must be 10 MiB or smaller.')
    const parsed = file ? await send({ index, file }) : await send({ index, clear: true })
    const item = file ? { ...parsed, name: file.name } : null
    setSource(null)
    setFiles((old) => old.map((value, i) => (index === i ? item : value)))
    setMapping({ prediction: '', label: '' })
  }

  async function run(columns, name, example = false) {
    const { report } = await send({ mapping: columns })
    if (visible.current)
      open({
        ...report,
        name,
        example,
        id: crypto.randomUUID?.() ?? crypto.getRandomValues(new Uint32Array(4)).join('-'),
        date: new Date().toISOString(),
      })
  }

  const ready = files.every(Boolean)
  const common = ready ? files[0].headers.filter((h) => files[1].headers.includes(h)) : []
  return (
    <>
      <div className="hero">
        <div>
          <h1>New investigation</h1>
          <p>
            Compare two datasets to find drift, data quality issues
            <br className="wide" /> and changes in model accuracy.
          </p>
        </div>
        <Signal />
      </div>
      <div className="pair">
        {files.map((file, i) => (
          <Upload key={i} file={file} index={i} setFile={(f) => task(() => load(i, f))} busy={busy} />
        ))}
        <span className="bridge">
          <ArrowRight />
        </span>
      </div>
      {ready && (
        <section className="mapping">
          <div>
            <h3>
              Classification accuracy <small>Optional</small>
            </h3>
            <p>Choose class columns in both files. Leave both blank for drift only.</p>
          </div>
          {['prediction', 'label'].map((key) => (
            <label key={key}>
              {key === 'label' ? 'Actual label' : 'Prediction'}
              <select
                value={mapping[key]}
                onChange={(e) => setMapping({ ...mapping, [key]: e.target.value })}
              >
                <option value="">No column</option>
                {common.map((h) => (
                  <option key={h} disabled={mapping[key === 'label' ? 'prediction' : 'label'] === h}>
                    {h}
                  </option>
                ))}
              </select>
            </label>
          ))}
        </section>
      )}
      {files.some(Boolean) && (
        <button
          className="plain reset"
          disabled={busy}
          onClick={() =>
            task(async () => {
              await load(0, undefined)
              await load(1, undefined)
            })
          }
        >
          Clear both files
        </button>
      )}
      {error && <p role="alert">{error}</p>}
      <div className="actions row">
        <span>
          <LockKeyhole />
          Files stay in your browser
        </span>
        <button className="plain" onClick={help}>
          <CircleHelp />
          CSV format
        </button>
        <button
          className="primary"
          disabled={!ready || busy}
          onClick={() =>
            task(() => run(mapping, source || files[1].name + ' vs ' + files[0].name, Boolean(source)))
          }
        >
          {busy ? 'Processing…' : 'Run analysis'}
          <ArrowRight />
        </button>
      </div>
      {!files.some(Boolean) && (
        <section className="samples">
          <h2>Try an example</h2>
          <div className="examples">
            {examples.map(([title, subtitle], i) => (
              <button
                key={title}
                disabled={busy}
                onClick={() =>
                  task(async () => {
                    const pair = exampleFiles(i)
                    const cols = i
                      ? { prediction: '', label: '' }
                      : { prediction: 'prediction', label: 'actual' }
                    await load(0, pair[0])
                    await load(1, pair[1])
                    setMapping(cols)
                    setSource(title)
                    await run(cols, title, true)
                  })
                }
              >
                <svg viewBox="0 0 52 38" width="52" height="38" aria-hidden="true">
                  {[
                    [9, 15, 12, 19, 16, 26, 19, 31, 22, 29, 36, 32, 36],
                    [4, 7, 12, 18, 27, 34, 37, 32, 23, 15, 10, 6, 3],
                    [20, 29, 34, 24, 0, 0, 33, 27, 0, 16, 21, 31, 24],
                  ][i].map((h, x) => (
                    <rect key={x} x={x * 4} y={38 - h} width="2.6" height={h} />
                  ))}
                </svg>
                <span>
                  {title}
                  <span>{subtitle}</span>
                </span>
                <ArrowUpRight />
              </button>
            ))}
          </div>
        </section>
      )}
    </>
  )
}
