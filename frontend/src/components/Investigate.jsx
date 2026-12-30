import IncidentPreview from './IncidentPreview'
import DataImport from './DataImport'
import Diagnostics from './Diagnostics'
import { useEffect, useRef, useState, useImperativeHandle } from 'react'
import {
  ArrowRight,
  ArrowUpRight,
  ArrowLeftRight,
  CircleHelp,
  Database,
  FileCheck2,
  FileUp,
  Layers,
  ShieldCheck,
  X,
  RotateCcw,
} from 'lucide-react'
import { useDropzone } from 'react-dropzone'
import { maxBytes } from '../analysis/csv'
import { suggestColumns } from '../analysis/columns'
import { examples, exampleFiles } from '../analysis/examples'

function Upload({ index, file, setFile, busy, picker, invalid, onImport }) {
  const title = index ? 'Current' : 'Baseline'
  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    multiple: false,
    disabled: busy,
    maxSize: maxBytes,
    accept: {
      'text/csv': ['.csv'],
      'application/json': ['.json'],
      'text/tab-separated-values': ['.tsv'],
    },
    onDrop: (accepted, rejected) => {
      if (rejected.length) {
        const code = rejected[0].errors[0].code
        invalid(
          title +
            ' file: ' +
            (code === 'file-too-large'
              ? 'Choose a file up to 10 MiB.'
              : 'Choose one CSV, TSV or JSON file.'),
        )
      } else if (accepted.length) setFile(accepted[0])
    },
  })
  useImperativeHandle(picker, () => ({ open }), [open])
  return (
    <section className={'upload ' + (index ? 'current' : 'baseline')}>
      <div className="row">
        <span className="fileType">{index ? <Layers /> : <Database />}</span>
        <div>
          <h2>{title} dataset</h2>
          <p>{index ? 'The latest data you want to check.' : 'A reference from a healthy period.'}</p>
        </div>
      </div>
      <div
        {...getRootProps({
          role: 'button',
          'aria-label': (file ? 'Replace ' : 'Choose ') + title.toLowerCase() + ' dataset',
          className: 'zone' + (isDragActive ? ' over' : ''),
        })}
      >
        <input {...getInputProps({ 'aria-label': title })} />
        {file ? (
          <>
            <FileCheck2 />
            <strong>{file.name}</strong>
            <span>
              {file.count.toLocaleString()} rows · {file.headers.length} columns
            </span>
            <u>Replace file</u>
          </>
        ) : (
          <>
            <FileUp />
            <strong>
              {isDragActive ? (
                'Drop your file now'
              ) : (
                <>
                  Drop a file or <u>browse</u>
                </>
              )}
            </strong>
            <span>CSV, TSV or JSON · 10 MiB</span>
          </>
        )}
      </div>
      <DataImport title={title} busy={busy} onImport={onImport} />
      {file && (
        <button
          className="plain remove"
          aria-label={'Remove ' + title.toLowerCase()}
          disabled={busy}
          onClick={() => setFile(undefined)}
        >
          <X />
        </button>
      )}
    </section>
  )
}

export default function Investigate({ open, help, active, ask, source: tab, setSource: setTab }) {
  const [files, setFiles] = useState([null, null])
  const [selected, setMapping] = useState(null)
  const baselinePicker = useRef(null)
  const currentPicker = useRef(null)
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

  async function task(action, propagate = false) {
    if (pending.current) {
      if (propagate) throw Error('Please wait until the current task finishes.')
      return
    }
    pending.current = true
    setBusy(true)
    setError('')
    try {
      await action()
    } catch (e) {
      if (propagate) throw e
      setError(e.message)
    } finally {
      setBusy(false)
      pending.current = false
    }
  }

  async function load(index, file) {
    if (file === null) throw Error('Drop a single file in each area.')
    if (file?.size > maxBytes) throw Error('Each file must be 10 MiB or smaller.')
    const parsed = await send(file ? { index, file } : { index, clear: true }).catch((e) => {
      throw Error((index ? 'Current' : 'Baseline') + ' file: ' + e.message)
    })
    const item = file ? { ...parsed, name: file.name } : null
    setSource(null)
    setFiles((old) => old.map((value, i) => (index === i ? item : value)))
    setMapping(null)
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
  const next = files[0] ? currentPicker : baselinePicker
  const common = ready ? files[0].headers.filter((h) => files[1].headers.includes(h)) : []
  const mapping = selected ?? suggestColumns(common)
  const incomplete = Boolean(mapping.prediction) !== Boolean(mapping.label)
  return (
    <>
      <IncidentPreview
        ask={ask}
        start={() => {
          const panel = document.getElementById('investigation-tools')
          panel.focus({ preventScroll: true })
          panel.scrollIntoView({ block: 'start' })
        }}
      />
      <div id="investigation-tools" tabIndex={-1}>
        <h2>Investigate a failure</h2>
        <p>Compare model inputs, trace a failed build or inspect an error log.</p>
      </div>
      <Diagnostics tab={tab} setTab={setTab}>
        <section className="workspace">
          <div className="pair">
            {files.map((file, i) => (
              <Upload
                key={i}
                file={file}
                index={i}
                setFile={(f) => task(() => load(i, f))}
                busy={busy}
                picker={i ? currentPicker : baselinePicker}
                invalid={setError}
                onImport={(f) => task(() => load(i, f), true)}
              />
            ))}
            {ready && (
              <button
                className="bridge"
                title="Swap datasets"
                aria-label="Swap datasets"
                disabled={busy}
                onClick={() =>
                  task(async () => {
                    await send({ swap: true })
                    setFiles([...files].reverse())
                    if (source)
                      setSource(
                        source.endsWith(' (reversed)') ? source.slice(0, -11) : source + ' (reversed)',
                      )
                  })
                }
              >
                <ArrowLeftRight />
              </button>
            )}
          </div>
          {ready && (
            <section className="mapping">
              <div>
                <h3>
                  Check model accuracy <small>Optional</small>
                </h3>
                <p>
                  {!common.length
                    ? 'No matching headers. Only schema changes can be checked.'
                    : incomplete
                      ? 'Select the other column or clear both to skip accuracy.'
                      : !selected && mapping.prediction
                        ? 'We found a matching pair. Check the selections before running.'
                        : 'Choose class labels from both files, or leave both blank.'}
                </p>
              </div>
              {['prediction', 'label'].map((key) => (
                <label key={key}>
                  {key === 'label' ? 'Actual label' : 'Prediction'}
                  <select
                    disabled={busy || !common.length}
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
              {(mapping.prediction || mapping.label) && (
                <button
                  className="plain"
                  disabled={busy}
                  onClick={() => setMapping({ prediction: '', label: '' })}
                >
                  Clear columns
                </button>
              )}
            </section>
          )}
          {error && <p role="alert">{error}</p>}
          <div className="actions row">
            <span>
              <ShieldCheck />
              Files stay in your browser
            </span>
            <button className="plain" onClick={help}>
              <CircleHelp />
              Input guide
            </button>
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
                <RotateCcw />
                Start over
              </button>
            )}
            <button
              className="primary"
              disabled={busy || incomplete}
              onClick={() =>
                ready
                  ? task(() =>
                      run(mapping, source || files[1].name + ' vs ' + files[0].name, Boolean(source)),
                    )
                  : next.current.open()
              }
            >
              {busy
                ? 'Processing…'
                : ready
                  ? 'Run analysis'
                  : files[0]
                    ? 'Choose current file'
                    : 'Choose baseline file'}
              <ArrowRight />
            </button>
          </div>
        </section>
        {!files.some(Boolean) && (
          <section className="samples">
            <h2>Try an example</h2>
            <p>Explore a report using sample data.</p>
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
      </Diagnostics>
    </>
  )
}
