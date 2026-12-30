import { useEffect, useRef, useState } from 'react'
import './incidentMotion.css'
import {
  ArrowRight,
  ArrowUpRight,
  Activity,
  GitCommitHorizontal,
  Timer,
  Database,
  Radio,
  Play,
  Pause,
  Cloud,
  Terminal,
  Server,
  GitBranch,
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

// The six paths terminate at the edge of the incident panel. They are decorative.
const routes = [
  'M 67 51 V 127 Q 67 147 87 167 L 141 221 Q 161 241 161 269 V 350',
  'M 166 116 V 161 Q 166 181 186 201 L 204 219 Q 224 239 224 265 V 350',
  'M 41 224 H 61 Q 101 224 101 264 V 350',
]
const icons = {
  left: [GitBranch, Database, Terminal],
  right: [Cloud, Activity, Server],
}

function SignalPaths({ side }) {
  return (
    <div className={'signalPaths ' + side} aria-hidden="true">
      <svg viewBox="0 0 260 350" fill="none" preserveAspectRatio="none">
        {routes.map((d, i) => (
          <g key={d} style={{ '--delay': -(i * 1.6 + (side === 'left' ? 0.2 : 1.1)) + 's' }}>
            <path d={d} stroke="currentColor" opacity=".28" />
            <path className="packet" d={d} pathLength="100" stroke="currentColor" />
            <path className="packet tip" d={d} pathLength="100" stroke="currentColor" />
          </g>
        ))}
      </svg>
      {icons[side].map((Icon, i) => (
        <span key={i}><Icon size={18} strokeWidth={1.7} /></span>
      ))}
    </div>
  )
}

function Trend({ event }) {
  const [minutes, setMinutes] = useState(15)
  const [index, setIndex] = useState(null)
  // The last two events share the final minute of the sampled series.
  const offset = Math.round((incident.last - incident.timeline[event].at) / 60)
  const selected = index ?? minutes - offset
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
          <g key={minutes} className="plotLines">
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
                {event === i + 1 && index === null && (
                  <circle className="signalRing" cx={x(selected)} cy={y(serie.at(selected - minutes - 1))} r="5" />
                )}
                <circle
                  cx={x(selected)}
                  cy={y(serie.at(selected - minutes - 1))}
                  r="4"
                  fill="currentColor"
                />
              </g>
            ))}
          </g>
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
  const sample = useRef(null)
  const [paused, setPaused] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [event, setEvent] = useState(() => paused ? 1 : 0)
  const [visible, setVisible] = useState(false)
  const [inspecting, setInspecting] = useState(false)

  useEffect(() => {
    const motion = matchMedia('(prefers-reduced-motion: reduce)')
    const onChange = () => {
      if (motion.matches) setPaused(true)
    }
    let inView = false
    const syncVisibility = () => setVisible(inView && !document.hidden)
    const observer = new IntersectionObserver(([entry]) => {
      inView = entry.isIntersecting
      syncVisibility()
    })
    document.addEventListener('visibilitychange', syncVisibility)
    observer.observe(sample.current)
    motion.addEventListener('change', onChange)
    return () => {
      observer.disconnect()
      document.removeEventListener('visibilitychange', syncVisibility)
      motion.removeEventListener('change', onChange)
    }
  }, [])

  const playing = !paused && visible && !inspecting
  const toggleLabel = paused ? 'Play incident animation' : 'Pause incident animation'
  return (
    <div className="homePreview" data-paused={paused} data-playing={playing}>
      <section className="intro">
        <SignalPaths side="left" />
        <SignalPaths side="right" />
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
      <section ref={sample} className="showcase" aria-label="Interactive sample incident">
        <div className="caseBar">
          <div>
            <Activity />
            <strong>Incident overview</strong>
            <span>Sample data</span>
            <button
              className="motionToggle"
              aria-label={toggleLabel}
              title={toggleLabel}
              onClick={() => setPaused(!paused)}
            >
              {paused ? <Play /> : <Pause />}
            </button>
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
        <div
          className="caseCards"
          onPointerEnter={(e) => {
            if (e.pointerType === 'mouse') setInspecting(true)
          }}
          onPointerLeave={() => setInspecting(false)}
        >
          <section className="eventCard">
            <h3>Incident timeline</h3>
            {incident.timeline.map((row, i) => (
              <button
                key={row.at}
                onClick={() => {
                  setPaused(true)
                  setEvent(i)
                }}
                aria-pressed={i === event}
              >
                {i === event && (
                  <i
                    aria-hidden="true"
                    className="stepProgress"
                    onAnimationEnd={() => setEvent((step) => (step + 1) % incident.timeline.length)}
                  />
                )}
                {i === 0 ? <GitCommitHorizontal /> : i === 1 ? <Database /> : <Timer />}
                <span>
                  {['Release deployed', 'Pool saturated', 'Request timeout'][i]}
                  <time>{clock(row.at)} UTC</time>
                </span>
              </button>
            ))}
          </section>
          <Trend event={event} />
          <section className="leadCard" aria-live={paused ? 'polite' : 'off'}>
            <div className="leadStack">
              {incident.timeline.map((row, i) => (
                <div key={row.at} aria-hidden={event !== i}>
                  <h3>
                    <Sparkles />
                    {['Deployment', 'Likely cause', 'Impact'][i]}
                  </h3>
                  <strong>{row.signal}</strong>
                  <p>
                    {[
                      row.release + ' was released four minutes before the timeout. Check its connection handling.',
                      lead.reason,
                      'The checkout request waited for a database connection on the same trace.',
                    ][i]}
                  </p>
                </div>
              ))}
            </div>
            <button onClick={ask}>
              View evidence <ArrowRight />
            </button>
          </section>
        </div>
      </section>
      <button className="toTools" onClick={start}>
        <ChevronDown /> Investigation tools
      </button>
    </div>
  )
}
