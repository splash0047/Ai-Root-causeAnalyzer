import { useState } from 'react'
import {
  ArrowRight,
  ArrowUpRight,
  Activity,
  GitCommitHorizontal,
  Timer,
  Database,
  Radio,
  Sparkles,
  ChevronDown,
} from 'lucide-react'
import { exampleIncident } from '../analysis/assistant'

const incident = exampleIncident('checkout')
const lead = incident.hypotheses[0]
const clock = (at) => new Date(at * 1000).toISOString().slice(11, 19)
// Simulated minute samples, never substituted for private workspace telemetry.
const pool = [
  20, 24, 28, 22, 31, 33, 29, 25, 36, 30, 24, 26, 29, 30, 45, 38, 36, 42, 39, 33, 32, 29, 33, 47, 43, 40,
  46, 69, 82, 95, 100,
]
const errors = [
  2, 3, 1, 1, 2, 3, 1, 5, 7, 2, 0, 1, 2, 3, 7, 4, 1, 1, 1, 2, 3, 1, 2, 4, 5, 3, 5, 11, 9, 19, 49,
]

function Trend() {
  const [minutes, setMinutes] = useState(15)
  const [index, setIndex] = useState(null)
  const selected = index ?? minutes
  const time = (i) => clock(incident.last - (minutes - i) * 60).slice(0, 5)
  const x = (i) => (i * 500) / minutes
  const y = (v) => 120 - 1.13 * v
  const line = (data) =>
    data
      .slice(-minutes - 1)
      .map((v, i, series) =>
        i === 0
          ? 'M0 ' + y(v)
          : 'C ' +
            x(i - 0.5) +
            ' ' +
            y(series[i - 1]) +
            ' ' +
            x(i - 0.5) +
            ' ' +
            y(v) +
            ' ' +
            x(i) +
            ' ' +
            y(v),
      )
      .join(' ')
  return (
    <section className="trendCard">
      <div className="trendTop">
        <h3>Service signals</h3>
        <div className="period">
          {[5, 15, 30].map((m) => (
            <button
              key={m}
              aria-pressed={minutes === m}
              onClick={() => {
                setMinutes(m)
                setIndex(null)
              }}
            >
              {m}m
            </button>
          ))}
        </div>
      </div>
      <div className="keyLine">
        <span>
          Pool usage <b>{pool.at(selected - minutes - 1)}%</b>
        </span>
        <span>
          Errors <b>{errors.at(selected - minutes - 1)}%</b>
        </span>
        <time>{time(selected)}</time>
      </div>
      <div
        className="curve"
        onPointerMove={(e) => {
          const b = e.currentTarget.getBoundingClientRect()
          setIndex(Math.round(Math.min(1, Math.max(0, (e.clientX - b.left) / b.width)) * minutes))
        }}
        onPointerLeave={() => setIndex(null)}
      >
        <svg
          viewBox="0 0 500 132"
          preserveAspectRatio="none"
          role="img"
          aria-label="Sample pool usage reaches 100 percent before a spike in request errors"
        >
          <defs>
            <linearGradient id="shadePool" x2="0" y2="1">
              <stop stopColor="#9084ff" stopOpacity=".35" />
              <stop offset="1" stopColor="#9084ff" stopOpacity="0" />
            </linearGradient>
          </defs>
          {[7, 35, 63, 91, 120].map((n) => (
            <path
              key={n}
              d={'M0 ' + n + 'H500'}
              stroke="currentColor"
              opacity=".1"
              strokeDasharray="3 4"
            />
          ))}
          <path d={line(pool) + ' V120 H0 Z'} fill="url(#shadePool)" />
          <path
            d={'M' + x(selected) + ' 2V120'}
            stroke="currentColor"
            opacity=".5"
            strokeDasharray="2 3"
          />
          {[pool, errors].map((serie, i) => (
            <g key={i} stroke={i ? '#f078b4' : '#998cff'} fill="none" strokeWidth="2.5">
              <path d={line(serie)} vectorEffect="non-scaling-stroke" />
              <circle
                cx={x(selected)}
                cy={y(serie.at(selected - minutes - 1))}
                r="4"
                fill="currentColor"
              />
            </g>
          ))}
        </svg>
      </div>
      <div className="axis">
        {[0, 1, 2, 3, 4, 5].map((i) => (
          <span key={i}>{time((i * minutes) / 5)}</span>
        ))}
      </div>
    </section>
  )
}
export default function IncidentPreview({ ask, start }) {
  const [event, setEvent] = useState(1)
  const current = incident.timeline[event]
  return (
    <>
      <section className="intro">
        <h1>
          Find the <em>root cause</em>
          <br />
          behind every alert.
        </h1>
        <p>
          Trace failures across services, logs and deployments.
          <br /> Ask questions and verify the fix with evidence.
        </p>
        <div className="introActions">
          <button className="launch" onClick={start}>
            Start investigation <ArrowUpRight />
          </button>
          <button className="sampleAction" onClick={ask}>
            Try a sample incident <ArrowRight />
          </button>
        </div>
      </section>
      <section className="showcase" aria-label="Interactive sample incident">
        <div className="caseBar">
          <div>
            <Activity />
            <strong>Incident overview</strong>
            <span>Sample data</span>
          </div>
          <button onClick={ask}>
            Open in assistant <ArrowUpRight />
          </button>
        </div>
        <div className="caseTitle">
          <div>
            <small>
              <i /> High priority <span>·</span> checkout
            </small>
            <h2>{incident.title}</h2>
          </div>
          <div className="caseStats">
            <div>
              <Database />2<small>Services</small>
            </div>
            <div>
              <Radio />3<small>Events</small>
            </div>
            <div>
              <Timer />
              4s<small>Failure gap</small>
            </div>
          </div>
        </div>
        <div className="caseCards">
          <section className="eventCard">
            <h3>Incident timeline</h3>
            {incident.timeline.map((row, i) => (
              <button key={row.at} onClick={() => setEvent(i)} aria-pressed={i === event}>
                {i === 0 ? <GitCommitHorizontal /> : i === 1 ? <Database /> : <Timer />}
                <span>
                  {['Release deployed', 'Pool saturated', 'Request timeout'][i]}
                  <time>{clock(row.at)} UTC</time>
                </span>
              </button>
            ))}
          </section>
          <Trend />
          <section className="leadCard" aria-live="polite">
            <h3>
              <Sparkles />
              {['Deployment', 'Likely cause', 'Impact'][event]}
            </h3>
            <strong>{current.signal}</strong>
            <p>
              {
                [
                  current.release +
                    ' was released four minutes before the timeout. Check its connection handling.',
                  lead.reason,
                  'The checkout request waited for a database connection on the same trace.',
                ][event]
              }
            </p>
            <button onClick={ask}>
              View evidence <ArrowRight />
            </button>
          </section>
        </div>
      </section>
      <button className="toTools" onClick={start}>
        <ChevronDown /> Investigation tools
      </button>
    </>
  )
}
