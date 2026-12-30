import WorkspaceHeading from './WorkspaceHeading'
import { useState } from 'react'
import { Play, FlaskConical, History, Layers, ChartNoAxesColumn, SlidersHorizontal, LoaderCircle } from 'lucide-react'
import { request } from '../api'

const experiments = [
  ['Simulator', SlidersHorizontal, 'Inject a failure into a synthetic batch and inspect the diagnosis.'],
  ['Ablation', Layers, 'Compare diagnostic performance with individual checks removed.'],
  ['Benchmark', ChartNoAxesColumn, 'Run the built-in test cases and compare results and latency.'],
  ['API history', History, 'Review recent diagnoses and record whether the findings were accurate.'],
]

const features = [
  'credit_score',
  'loan_amount',
  'income',
  'age',
  'debt_to_income',
  'employment_years',
  'num_credit_lines',
  'has_mortgage',
  'loan_purpose_encoded',
]
const percent = (value) => (value == null ? 'Unavailable' : (value * 100).toFixed(1) + '%')

export default function Lab() {
  const [key, setKey] = useState('')
  const [mode, setMode] = useState('Simulator')
  const [failure, setFailure] = useState('noise')
  const [feature, setFeature] = useState(features[0])
  const [second, setSecond] = useState(features[1])
  const [size, setSize] = useState(200)
  const [noise, setNoise] = useState(3)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [data, setData] = useState(null)
  const [fix, setFix] = useState(null)
  const [target, setTarget] = useState(features[0])
  const [notes, setNotes] = useState({})
  async function perform(action) {
    setError('')
    setBusy(true)
    try {
      await action()
    } catch (e) {
      setError(
        e.message === 'Failed to fetch'
          ? 'Cannot reach the lab API. Check the server and allowed origins.'
          : e.message,
      )
    } finally {
      setBusy(false)
    }
  }
  function run(e) {
    e.preventDefault()
    perform(async () => {
      setData(null)
      setFix(null)
      if (mode === 'Simulator') {
        setTarget(feature)
        setData(
          await request('/simulate', key, {
            failure_type: failure,
            feature,
            feature2: second,
            n_samples: Number(size),
            noise_factor: Number(noise),
          }),
        )
      } else if (mode === 'Ablation') setData(await request('/ablation?n_samples=' + size, key, {}))
      else if (mode === 'Benchmark') setData(await request('/benchmark/demo', key, {}))
      else {
        const [history, evaluation, metrics] = await Promise.all(
          ['/rca/history', '/eval/metrics/eval', '/metrics'].map((path) => request(path, key)),
        )
        setData({ history: history.results, evaluation: evaluation.metrics, metrics })
      }
    })
  }
  const options = features.map((f) => <option key={f}>{f}</option>)
  return (
    <div className="lab">
      <WorkspaceHeading
        title="Model lab"
        icon={FlaskConical}
        description="Test the synthetic loan classifier or review API runs. Your uploaded datasets stay separate."
      />
      <form
        onSubmit={run}
        onChange={() => {
          setData(null)
          setError('')
        }}
      >
        <fieldset className="labControls" disabled={busy} aria-busy={busy}>
          <div className="experimentPicker" role="group" aria-label="Experiment">
            {experiments.map(([name, Icon]) => (
              <button
                key={name}
                type="button"
                aria-pressed={mode === name}
                onClick={() => {
                  if (mode === name) return
                  setMode(name)
                  setData(null)
                  setError('')
                  setFix(null)
                }}
              >
                <Icon /> {name}
              </button>
            ))}
          </div>
          <p key={mode} className="experimentHint">{experiments.find(([name]) => name === mode)[2]}</p>
          {mode === 'Simulator' && (
            <>
              <label>
                Failure
                <select value={failure} onChange={(e) => setFailure(e.target.value)}>
                  {['noise', 'drop', 'skew', 'interaction', 'concept', 'missing'].map((f) => (
                    <option key={f}>{f}</option>
                  ))}
                </select>
              </label>
              {failure !== 'concept' && (
                <label>
                  Feature
                  <select value={feature} onChange={(e) => setFeature(e.target.value)}>
                    {options}
                  </select>
                </label>
              )}
              {failure === 'interaction' && (
                <label>
                  Second feature
                  <select value={second} onChange={(e) => setSecond(e.target.value)}>
                    {options}
                  </select>
                </label>
              )}
              {failure === 'noise' && (
                <label>
                  Noise factor
                  <input
                    required
                    type="number"
                    min="0"
                    max="10"
                    step=".1"
                    value={noise}
                    onChange={(e) => setNoise(e.target.value)}
                  />
                </label>
              )}
            </>
          )}
          {['Simulator', 'Ablation'].includes(mode) && (
            <label>
              Samples
              <input
                required
                type="number"
                min="10"
                max="1000"
                value={size}
                onChange={(e) => setSize(e.target.value)}
              />
            </label>
          )}
          <label>
            API key
            <input
              type="password"
              autoComplete="off"
              placeholder="Enter API key"
              value={key}
              onChange={(e) => setKey(e.target.value)}
            />
          </label>
          <button className="primary">
            {busy ? <LoaderCircle className="loadingIcon" /> : <Play />}
            {busy ? 'Working…' : mode === 'API history' ? 'Refresh' : 'Run experiment'}
          </button>
        </fieldset>
      </form>
      {error && <p role="alert">{error}</p>}
      {data?.rca_result && (
        <>
          <h2>{data.rca_result.root_cause}</h2>
          <p>{data.rca_result.root_cause_detail}</p>
          <p>
            Severity {data.rca_result.severity} · Diagnostic score {data.rca_result.confidence_score}{' '}
            (uncalibrated)
          </p>
          {data.rca_result.reasoning_chain.map((s) => (
            <p key={s.step}>
              <b>{s.step}</b> · {s.result}
            </p>
          ))}
          <h3>Test a substitution</h3>
          <fieldset disabled={busy}>
            <label>
              Feature
              <select
                value={target}
                onChange={(e) => {
                  setTarget(e.target.value)
                  setFix(null)
                }}
              >
                {options}
              </select>
            </label>
            {['impute', 'drop'].map((t) => (
              <button
                key={t}
                onClick={() =>
                  perform(async () =>
                    setFix(
                      await request('/simulate/fix', key, {
                        records: data.dataset_records,
                        actuals: data.actuals,
                        target_feature: target,
                        fix_type: t,
                      }),
                    ),
                  )
                }
              >
                {t === 'impute' ? 'Replace with median' : 'Set to zero'}
              </button>
            ))}
          </fieldset>
          {fix && (
            <p>
              {fix.fix_applied} · Predictions flipped {percent(fix.prediction_flip_rate)} · Accuracy{' '}
              {percent(fix.before_accuracy)} → {percent(fix.after_accuracy)}
            </p>
          )}
        </>
      )}
      {data?.configs && (
        <>
          <h2>Top-three hits on injected failures</h2>
          {data.configs.map((c) => (
            <details key={c.name}>
              <summary>
                {c.name} · {c.correct}/{c.total} hits · {c.avg_time_ms} ms average
              </summary>
              {c.scenarios.map((s) => (
                <p key={s.scenario}>
                  {s.scenario} · {s.hit ? 'Hit' : 'Miss'} · {s.detected || s.error}
                </p>
              ))}
            </details>
          ))}
        </>
      )}
      {data?.demo_results?.map((r) => (
        <p key={r.scenario}>
          <b>{r.scenario}</b> · {r.root_cause} · {r.latency_ms} ms
        </p>
      ))}
      {data?.history && (
        <>
          <h2>API runs</h2>
          <p>
            {data.metrics.total_predictions} labeled predictions in 24 hours · Accuracy{' '}
            {percent(data.metrics.accuracy)} · F1 {data.metrics.f1_score ?? 'Unavailable'}
          </p>
          <p>
            All time · {data.evaluation.total_rca_runs} runs · {data.evaluation.reviewed_count} reviews ·
            Agreement {percent(data.evaluation.reviewed_agreement_rate)}
          </p>
          <p>Latest 20 results from POST /rca. Simulator runs are excluded.</p>
          {data.history.map((item) => (
            <details key={item.id}>
              <summary>
                #{item.id} · {item.root_cause} · {item.user_feedback || 'Unreviewed'}
              </summary>
              <p>{item.explanation}</p>
              <p>{item.ranked_features.map((f) => f.feature).join(' · ')}</p>
              <fieldset disabled={busy}>
                <label>
                  Review notes
                  <input
                    value={notes[item.id] || ''}
                    maxLength={2000}
                    onChange={(e) => setNotes({ ...notes, [item.id]: e.target.value })}
                  />
                </label>
                {['accurate', 'rejected'].map((feedback) => (
                  <button
                    key={feedback}
                    onClick={() =>
                      perform(async () => {
                        await request('/feedback', key, {
                          rca_id: item.id,
                          feedback,
                          notes: notes[item.id] || null,
                        })
                        setNotes({ ...notes, [item.id]: '' })
                        const [history, evaluation] = await Promise.all([
                          request('/rca/history', key),
                          request('/eval/metrics/eval', key),
                        ])
                        setData({ ...data, history: history.results, evaluation: evaluation.metrics })
                      })
                    }
                  >
                    {feedback}
                  </button>
                ))}
              </fieldset>
            </details>
          ))}
        </>
      )}
    </div>
  )
}
