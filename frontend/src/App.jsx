import Health from './components/Health'
import { Toaster, toast } from 'sonner'
import { base } from './api'
import { lazy, Suspense, useRef, useState } from 'react'
import { BookOpen, FlaskConical, FolderClosed, ScanLine, X, Trash2, ArrowUpRight } from 'lucide-react'
import Investigate from './components/Investigate'

import Operations from './components/Operations'
import { Activity, MessageSquareText, Moon, Sun } from 'lucide-react'
import Assistant from './components/Assistant'

const Report = lazy(() => import('./components/Report'))
const Lab = lazy(() => import('./components/Lab'))

const storageKey = 'rootcause.reports.v1'
function loadReports() {
  try {
    const reports = JSON.parse(localStorage.getItem(storageKey) || '[]')
    return reports.filter((item) => item.version === 1 && Array.isArray(item.fields))
  } catch {
    return []
  }
}

export default function App() {
  const [page, setPage] = useState(
    base && location.hash === '#status'
      ? 'Status'
      : base && location.hash.startsWith('#incidents')
        ? 'Operations'
        : location.hash === '#ask'
          ? 'Ask Rootcause'
          : 'Investigate',
  )
  const [night, setNight] = useState(() => document.documentElement.classList.contains('night'))
  const [returnPage, setReturnPage] = useState('Investigate')
  const [report, setReport] = useState(null)
  const [reports, setReports] = useState(loadReports)
  const [error, setError] = useState('')
  const guide = useRef(null)
  function go(next) {
    setError('')
    setPage(next)
    const target =
      next === 'Status'
        ? '#status'
        : next === 'Ask Rootcause'
          ? '#ask'
          : next === 'Operations'
            ? '#incidents'
            : ''
    window.history.replaceState({}, '', window.location.pathname + window.location.search + target)
    window.scrollTo(0, 0)
  }
  function open(item) {
    setReturnPage(page)
    setReport(item)
    go('Report')
  }
  function persist(items) {
    try {
      localStorage.setItem(storageKey, JSON.stringify(items))
      toast.success(items.length > reports.length ? 'Report saved in this browser' : 'Report deleted')
      setReports(items)
      setError('')
    } catch {
      setError('Browser storage is unavailable or full. Export JSON to keep a copy.')
    }
  }
  return (
    <>
      <Toaster closeButton position="bottom-center" />
      {page === 'Investigate' && (
        <div aria-hidden="true" className="sky">
          <div className="beam" />
          <div className="particles" />
        </div>
      )}
      <header>
        <div className="wrap top">
          <button className="brand plain" onClick={() => go('Investigate')}>
            <img src="./favicon.svg" alt="" width="30" height="30" />
            Rootcause
          </button>
          <nav>
            {[
              ['Investigate', ScanLine, 'Inspect'],
              ['Ask Rootcause', MessageSquareText, 'Ask'],
              ['Operations', Activity, 'Ops'],
              ['Reports', FolderClosed, 'Reports'],
              ['Model lab', FlaskConical, 'Lab'],
            ]
              .filter(([name]) => !['Operations', 'Model lab'].includes(name) || base)
              .map(([name, Icon, compact]) => (
                <button
                  className="plain"
                  key={name}
                  aria-label={name}
                  aria-current={
                    page === name || (page === 'Report' && name === returnPage) ? 'page' : undefined
                  }
                  onClick={() => go(name)}
                >
                  <Icon />
                  <span className="navFull">{name}</span>
                  <span className="navCompact">{compact}</span>
                  {name === 'Reports' && reports.length > 0 && (
                    <span className="count">{reports.length}</span>
                  )}
                </button>
              ))}
          </nav>
          <button
            className="plain guide"
            aria-label={night ? 'Use light theme' : 'Use dark theme'}
            onClick={() => {
              document.documentElement.classList.toggle('night', !night)
              setNight(!night)
            }}
          >
            {night ? <Sun /> : <Moon />}
          </button>
          <button className="plain" onClick={() => guide.current.showModal()}>
            <BookOpen />
            Guide
          </button>
        </div>
      </header>
      <main className="wrap">
        {error && <p role="alert">{error}</p>}
        <div hidden={page !== 'Ask Rootcause'}>
          <Assistant connect={() => go(base ? 'Operations' : 'Investigate')} />
        </div>
        <div hidden={page !== 'Investigate'}>
          <Investigate
            ask={() => go('Ask Rootcause')}
            open={open}
            help={() => guide.current.showModal()}
            active={page === 'Investigate'}
          />
        </div>
        {page === 'Report' && (
          <Suspense fallback={<p>Loading report…</p>}>
            <Report
              key={report.id}
              report={report}
              back={() => go(returnPage)}
              backLabel={returnPage === 'Reports' ? 'Reports' : 'Inputs'}
              saved={reports.some((r) => r.id === report.id)}
              save={() => persist([report, ...reports])}
            />
          </Suspense>
        )}
        {page === 'Reports' && (
          <>
            <h1>Saved reports</h1>
            <p>
              Stored only in this browser. Reports include column names, category values and group
              statistics.
            </p>
            {!reports.length && (
              <div className="empty">
                <FolderClosed size={28} />
                <h2>No saved reports</h2>
                <p>Run a comparison and select Save report to find it here.</p>
                <button onClick={() => go('Investigate')}>New investigation</button>
              </div>
            )}
            {reports.map((item) => (
              <div className="row saved" key={item.id}>
                <button className="plain" onClick={() => open(item)}>
                  {item.name}
                  <ArrowUpRight />
                </button>
                <small>{new Date(item.date).toLocaleString()}</small>
                <b className={item.status}>{item.status}</b>
                <button
                  className="plain"
                  aria-label={`Delete ${item.name}`}
                  onClick={() => {
                    if (confirm('Delete this saved report from this browser?'))
                      persist(reports.filter((r) => r.id !== item.id))
                  }}
                >
                  <Trash2 />
                </button>
              </div>
            ))}
          </>
        )}
        {base && (
          <div hidden={page !== 'Operations'}>
            <Operations active={page === 'Operations'} investigate={() => go('Investigate')} />
          </div>
        )}
        {page === 'Model lab' && (
          <Suspense fallback={<p>Loading model lab…</p>}>
            <Lab />
          </Suspense>
        )}
        {base && page === 'Status' && <Health />}
        {base && page !== 'Status' && (
          <div className="statusFoot">
            <a
              href="#status"
              onClick={(e) => {
                e.preventDefault()
                go('Status')
              }}
            >
              Service status ↗
            </a>
          </div>
        )}
      </main>
      <dialog ref={guide} aria-labelledby="guide-title">
        <div className="row">
          <h2 id="guide-title">Investigation guide</h2>
          <button className="plain" aria-label="Close" onClick={() => guide.current.close()}>
            <X />
          </button>
        </div>
        <h3>Choose a source</h3>
        <p>
          Open GitHub Actions to connect a repository and install automatic failure analysis. Private
          dashboards use a read-only token. For application errors outside Actions, paste a single
          sanitized stack trace into Error logs. Rule matches suggest the next check and may miss the
          cause. Clear sensitive excerpts after use.
        </p>
        <p>
          For datasets, paste a range with headers from Excel or Google Sheets, import a public JSON
          endpoint or choose CSV, TSV or JSON files. Use a representative baseline and a recent batch
          with comparable populations. Rows do not need to match. Use UTF-8 and unique headers. JSON rows
          must be flat objects. Only the selected API receives the request. Blank cells count as missing.
          Remove IDs and sensitive fields first.
        </p>
        <code>
          region,latency_ms,prediction,actual
          <br />
          west,145,late,on_time
          <br />
          east,92,on_time,on_time
        </code>
        <p>
          Each file can have up to 10 MiB, 50,000 rows, 100 columns and one million cells. Files are
          processed locally. Saved reports and JSON exports can include category names.
        </p>
        <h3>Measure classification errors</h3>
        <p>
          Choose predicted and observed classes in both files. Values must be class names or IDs, not
          probabilities. Comparison is case-sensitive after trimming. Rows missing either value are
          excluded from accuracy.
        </p>
        <h3>Interpret a review</h3>
        <p>
          We flag added, removed, newly empty or populated columns, inferred type changes and increases
          of at least 5 percentage points in blanks. Numeric shifts use the two-sample KS distance.
          Categories use total variation. Both flag at 0.20 with at least 30 nonblank values per file.
        </p>
        <p>
          A 5-point accuracy drop triggers review. A group error spike must rise at least 10 points
          beyond any batch-wide increase. Each group needs 20 scored rows per file. These are screening
          rules. Check sampling, label coverage and upstream changes before attributing a cause.
        </p>
      </dialog>
    </>
  )
}
