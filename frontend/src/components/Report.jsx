import { InlineAssistant } from './Assistant'
import { singleFinding } from '../analysis/assistant'
import { toast } from 'sonner'
import { useState } from 'react'
import { ArrowLeft, Bookmark, Check, ChevronDown, Download } from 'lucide-react'

const pct = (n) => (n == null ? '—' : (100 * n).toFixed(1) + '%')
const points = (n) => (n > 0 ? '+' : '') + (100 * n).toFixed(1) + ' pp'
const advice = {
  'Possible unit change':
    'Verify units and scaling in the feature pipeline. Replay the original batch after confirming the conversion.',
  'More blanks': 'Check join coverage, upstream null handling and recent changes to required fields.',
  'Type change':
    'Inspect parsing, decimal separators and new category codes before comparing distributions.',
  Removed: 'Check for a renamed or dropped field in the current export.',
  Added: 'Confirm the schema version and whether the model expects this input.',
  Empty: 'Check whether the source stopped populating this field.',
  Populated: 'Confirm the new values are valid before refreshing the baseline.',
  Shift: 'Compare traffic mix and feature transformations across the two periods.',
}

function exportReport(report) {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }),
  )
  link.download = 'investigation-' + report.date.slice(0, 10) + '.json'
  link.click()
  toast.success('JSON export started')
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

function Finding({ field, report, initial }) {
  const [expanded, setExpanded] = useState(initial)
  const { name, type, flags, distance, groups, medians, skipped } = field
  return (
    <div className="finding">
      <button className="plain columns" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
        <strong>{name}</strong>
        <span>
          {flags.join(' · ') || (skipped ? 'Limited' : 'No input flag')}
          {field.spikes > 0 && <small className="groupNote">Error spikes · {field.spikes}</small>}
        </span>
        <span className="mono">
          {pct(field.before)} → {pct(field.after)}
        </span>
        <span className="mono">{distance === null ? '—' : distance.toFixed(3)}</span>
        <ChevronDown className={expanded ? 'up' : ''} />
      </button>
      {expanded && (
        <div className="evidence">
          <p>
            {skipped ||
              (distance !== null
                ? (type === 'numeric' ? 'KS distance' : 'Total variation distance') +
                  ' · Review threshold 0.20'
                : 'Only present in one dataset.')}
            {medians && (
              <>
                {' '}
                · Lower median {medians[0]} → {medians[1]}
              </>
            )}
          </p>
          {field.scale && (
            <p>
              Dividing current values by {field.scale.factor} reduces KS distance from{' '}
              {distance.toFixed(3)} to {field.scale.residual.toFixed(3)}. The source data is unchanged.
            </p>
          )}
          {flags.map((flag) => (
            <p key={flag}>
              <b>{flag}. </b>
              {advice[flag]}
            </p>
          ))}
          {field.spikes > 0 && (
            <p>
              <b>Group errors.</b> Review misclassified rows and replay the previous model on the same
              group. A rise in errors alone does not establish that this input changed.
            </p>
          )}
          {groups.length > 0 && (
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Group</th>
                    <th className="baseline">Baseline share</th>
                    <th className="current">Current share</th>
                    {report.performance && (
                      <>
                        <th>
                          Errors / scored
                          <br />
                          Baseline → current
                        </th>
                        <th>Error change</th>
                      </>
                    )}
                  </tr>
                </thead>
                <tbody>
                  {groups.map(({ group, before, after, change, spike }) => (
                    <tr key={group}>
                      <td data-title="Group">{group}</td>
                      {[before, after].map((value, i) => (
                        <td key={i} data-title={i ? 'Current share' : 'Baseline share'}>
                          <div className={i ? 'bar current' : 'bar baseline'}>
                            <i style={{ width: pct(value.rows / report.rows[i]) }} />
                          </div>
                          {pct(value.rows / report.rows[i])}
                        </td>
                      ))}
                      {report.performance && (
                        <>
                          <td data-title="Errors / scored">
                            {before.mistakes}/{before.scored} → {after.mistakes}/{after.scored}
                          </td>
                          <td data-title="Error change" className={spike ? 'spike' : ''}>
                            {change === null ? '—' : points(change)}
                          </td>
                        </>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default function Report({ report, back, backLabel, saved, save }) {
  const [search, setSearch] = useState('')
  const [filter, setFilter] = useState('all')
  const { fields, performance, rows, flagged, skipped, status } = report
  const spike = fields
    .flatMap((f) => f.groups.map((g) => ({ ...g, name: f.name })))
    .filter((g) => g.spike)
    .sort((a, b) => b.change - a.change)[0]
  const matching = fields.filter(
    (f) =>
      f.name.toLowerCase().includes(search.trim().toLowerCase()) &&
      (filter === 'all' || (filter === 'flags' ? f.flags.length : f.spikes)),
  )
  const [a, b] = performance || []
  return (
    <>
      <div className="row toolbar">
        <button className="plain" onClick={back}>
          <ArrowLeft />
          {backLabel}
        </button>
        <button onClick={() => exportReport(report)}>
          <Download />
          Export JSON
        </button>
        <button className="primary" disabled={saved} onClick={save}>
          {saved ? (
            <>
              <Check />
              Saved
            </>
          ) : (
            <>
              <Bookmark />
              Save report
            </>
          )}
        </button>
      </div>
      <small>
        {report.example ? 'Synthetic example' : 'Investigation'} ·{' '}
        {new Date(report.date).toLocaleString()}
      </small>
      <h1 className="reportTitle">{report.name}</h1>
      <InlineAssistant
        item={singleFinding(
          'Data comparison',
          status + ' · ' + flagged + ' flagged fields',
          [
            a && 'Accuracy ' + pct(a.accuracy) + ' to ' + pct(b.accuracy),
            report.coverage && 'Coverage ' + report.coverage.map(pct).join(' to '),
            spike && 'Error spike in ' + spike.name,
            ...fields
              .filter((f) => f.flags.length)
              .slice(0, 4)
              .map((f) => f.name + ' · ' + f.flags.join(', ')),
          ]
            .filter(Boolean)
            .join('. ') || 'Review sample size and available evidence.',
          report.lowCoverage
            ? 'Check label and prediction coverage before comparing accuracy.'
            : advice[fields.find((f) => f.flags.length)?.flags[0]] ||
                'Compare cohort error rates and check the affected release.',
        )}
      />
      <div className="metrics">
        <div>
          Status<b className={status}>{status}</b>
        </div>
        <div>
          Rows · baseline → current<b>{rows.join(' → ')}</b>
        </div>
        <div>
          Input flags
          <b>
            {flagged} / {fields.length}
          </b>
        </div>
        <div>
          Accuracy change<b>{performance ? points(b.accuracy - a.accuracy) : 'Unmeasured'}</b>
        </div>
      </div>
      <div className="summary">
        {performance ? (
          <p>
            <b>
              Accuracy {pct(a.accuracy)} → {pct(b.accuracy)}.
            </b>{' '}
            Scored {a.scored} of {rows[0]} and {b.scored} of {rows[1]} rows using {report.prediction} and{' '}
            {report.label}.
          </p>
        ) : (
          <p>Accuracy is unknown. Add predicted and observed classes to measure performance.</p>
        )}
        {(report.lowCoverage || report.coverageDrop) && (
          <p role="alert">
            <b>
              Limited evidence. Scored coverage {pct(report.coverage[0])} → {pct(report.coverage[1])}.
            </b>{' '}
            Check missing predictions, delayed labels and join keys. Accuracy reflects only complete
            pairs.
          </p>
        )}
        {fields[0]?.scale && (
          <p>
            <b>Check the units of {fields[0].name}.</b> The current quartiles are about{' '}
            {fields[0].scale.factor}× the baseline values.
          </p>
        )}
        {spike ? (
          <p>
            {report.spikes} group {report.spikes === 1 ? 'spike' : 'spikes'}. Largest increase in{' '}
            <b>
              {spike.name} · {spike.group}
            </b>{' '}
            ({points(spike.change)}). Groups can overlap. Check the underlying records before attributing
            a cause.
          </p>
        ) : (
          report.regression && (
            <p>
              Check label coverage and model versions. No supported group exceeded the overall error
              increase by 10 points.
            </p>
          )
        )}
        {(report.smallSample || skipped > 0) && (
          <p>
            Limited evidence. {skipped} distribution checks skipped.{' '}
            {report.smallSample && 'Fewer than 30 usable rows in a batch.'}
          </p>
        )}
      </div>
      <div className="row filters">
        <h2>Field comparison</h2>
        <input
          type="search"
          aria-label="Search columns"
          placeholder="Search columns"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
        <select
          className="toggle"
          aria-label="Filter fields"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        >
          <option value="all">All fields</option>
          <option value="flags" disabled={!flagged}>
            Input flags
          </option>
          <option value="spikes" disabled={!report.spikes}>
            Group spikes
          </option>
        </select>
      </div>
      {fields.length ? (
        <>
          <div className="columns labels">
            <span>Column</span>
            <span>Finding</span>
            <span>Blanks · before → after</span>
            <span>Distance</span>
          </div>
          {!matching.length && <p role="status">No columns match this search and filter.</p>}
          {matching.map((f, i) => (
            <Finding key={filter + f.name} field={f} report={report} initial={i === 0} />
          ))}
          <p className="foot">
            Distance excludes blanks. Group shares include all rows.{' '}
            {performance &&
              'Error changes require 20 scored rows per group in each file. Changes are in percentage points (pp).'}
          </p>
        </>
      ) : (
        <p>No feature columns remain after excluding the predicted and actual classes.</p>
      )}
      <p className="foot">
        Saving or exporting includes file and column names, category values and aggregate statistics.
        Review before sharing.
      </p>
    </>
  )
}
