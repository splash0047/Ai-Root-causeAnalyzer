import { useEffect, useState } from 'react'
import { ArrowRight, ChevronLeft, ChevronRight, Pause, Play, RotateCcw } from 'lucide-react'
import { Button } from './ui/button'
import { dependencyLinks, timeLabel } from '../analysis/assistant'
import './diagnosis.css'

export function ServiceLinks({ events, active }) {
  const links = dependencyLinks({ timeline: events })
  if (!links.length) return <p>Waiting for linked parent and child spans in the same trace.</p>
  return (
    <div className="serviceLinks" aria-label="Observed service calls">
      {links.map(([caller, child]) => (
        <div key={JSON.stringify([caller, child])} className={active === child ? 'selectedPath' : ''}>
          <strong>{caller}</strong>
          <ArrowRight aria-label="called" size={18} />
          <strong>{child}</strong>
        </div>
      ))}
    </div>
  )
}

export default function TraceReplay({ item }) {
  const events = item.timeline
  const end = events.length - 1
  const [pos, setPos] = useState(end)
  const [playing, setPlaying] = useState(false)
  const [previous, setPrevious] = useState(0)
  const index = Math.min(pos, end)
  useEffect(() => {
    if (!playing || index >= end) return
    const timer = setTimeout(() => setPos(index + 1), 1250)
    return () => clearTimeout(timer)
  }, [playing, index, end])
  if (end < 0) return null
  const event = events[index]
  const visible = events.slice(0, index + 1)
  const past = item.history[previous]
  const move = (n) => {
    setPlaying(false)
    setPos(n)
  }
  const isPlaying = playing && index < end
  const trace = event.trace || item.trace
  return (
    <section className="replay opsBlock" aria-label="Incident replay">
      <div className="opsRow">
        <h2>Incident replay</h2>
        <small>
          Event {index + 1} of {events.length}
        </small>
      </div>
      <div className="replaySignal" aria-live="polite">
        <time key={index}>{timeLabel(event.at)}</time>
        <strong>{event.service}</strong>
        <span key={'signal-' + index}>{event.signal || event.kind}</span>
      </div>
      {end > 0 && (
        <>
          <input
            type="range"
            aria-label="Replay position"
            min={0}
            max={end}
            value={index}
            onChange={(e) => move(Number(e.target.value))}
          />
          <div className="opsRow">
            <Button variant="outline" onClick={() => move(0)} aria-label="First event">
              <RotateCcw />
            </Button>
            <Button
              variant="outline"
              disabled={!index}
              onClick={() => move(index - 1)}
              aria-label="Previous event"
            >
              <ChevronLeft />
            </Button>
            <Button
              onClick={() => {
                if (index === end) setPos(0)
                setPlaying(!isPlaying)
              }}
            >
              {isPlaying ? <Pause /> : <Play />}
              {isPlaying ? 'Pause' : 'Replay'}
            </Button>
            <Button
              variant="outline"
              disabled={index === end}
              onClick={() => move(index + 1)}
              aria-label="Next event"
            >
              <ChevronRight />
            </Button>
            <small>+{Number((event.at - events[0].at).toFixed(3))}s from first event</small>
          </div>
        </>
      )}
      {trace && (
        <>
          <h3>Calls observed so far</h3>
          <ServiceLinks events={visible.filter((e) => e.trace === trace)} active={event.service} />
        </>
      )}
      {past && (
        <details>
          <summary>Compare with a verified resolution</summary>
          {item.history.length > 1 && (
            <select
              aria-label="Prior incident"
              value={previous}
              onChange={(e) => setPrevious(Number(e.target.value))}
            >
              {item.history.map((h, i) => (
                <option key={h.id} value={i}>
                  {new Date(h.closed * 1000).toLocaleString()}
                </option>
              ))}
            </select>
          )}
          <p>
            {new Date(past.closed * 1000).toLocaleDateString()} · {past.resolution}
          </p>
          {past.opened && (
            <p>
              Previous recovery {Math.round(past.closed - past.opened)}s · Occurrences {past.count} then,{' '}
              {item.count} now.
            </p>
          )}
        </details>
      )}
    </section>
  )
}
