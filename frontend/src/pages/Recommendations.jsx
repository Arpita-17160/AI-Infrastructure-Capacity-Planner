import { useState } from 'react'
import { Link } from 'react-router-dom'
import { CalendarClock, Lightbulb } from 'lucide-react'
import { getRecommendations } from '../api/endpoints'
import { useApi } from '../hooks/useApi'
import { Card, EmptyState, ErrorState, Loading, Notice, PageHeader, Pill, StatusBadge } from '../components/ui'
import { RunForecastLink } from '../components/shared'
import { fmtDateTime } from '../lib/format'

const FILTERS = [['all', 'All'], ['high', 'High'], ['medium', 'Medium'], ['low', 'Low']]

export default function Recommendations() {
  const [filter, setFilter] = useState('all')
  const all = useApi(() => getRecommendations(), [])                       // unfiltered: counts + summary
  const shown = useApi(() => getRecommendations(filter === 'all' ? undefined : filter), [filter])  // server-side filter

  if (all.loading && !all.data) return <><PageHeader title="Recommendations" /><Loading label="Loading recommendations…" /></>
  if (all.error?.kind === 'not_found') {
    return (<><PageHeader title="Recommendations" description="Actions suggested for the most recent forecast." />
      <EmptyState title="No recommendations yet" icon={Lightbulb} action={<RunForecastLink />}>{all.error.message}</EmptyState></>)
  }
  if (all.error && !all.data) return <><PageHeader title="Recommendations" /><ErrorState error={all.error} onRetry={all.reload} /></>

  const counts = all.data.recommendations.reduce((c, r) => ({ ...c, [r.priority]: (c[r.priority] || 0) + 1 }), {})
  const list = shown.data?.recommendations

  return (
    <>
      <PageHeader title="Recommendations" description={`For “${all.data.feature?.feature_name}” · generated ${fmtDateTime(all.data.generated_at)}`}
        actions={<button className="btn-secondary" onClick={() => { all.reload(); shown.reload() }}>Refresh</button>} />
      <Notice tone={all.data.summary.status === 'ok' ? 'ok' : all.data.summary.status === 'warning' ? 'warn' : 'danger'} className="mb-5">{all.data.summary.headline}</Notice>

      <div className="mb-5 flex flex-wrap gap-2" role="tablist" aria-label="Priority filter">
        {FILTERS.map(([k, label]) => {
          const n = k === 'all' ? all.data.recommendations.length : counts[k] || 0
          const active = filter === k
          return (
            <button key={k} role="tab" aria-selected={active} onClick={() => setFilter(k)}
              className={`rounded-full border px-4 py-1.5 text-sm font-medium transition ${active ? 'border-brand-600 bg-brand-600 text-white' : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'}`}>
              {label} <span className={`ml-1 text-xs ${active ? 'text-indigo-100' : 'text-slate-400'}`}>{n}</span>
            </button>
          )
        })}
      </div>

      {shown.loading && !shown.data ? <Loading />
        : shown.error ? <ErrorState error={shown.error} onRetry={shown.reload} />
        : !list?.length ? <EmptyState title={filter === 'all' ? 'No recommendations' : `No ${filter}-priority recommendations`}>
            {filter === 'all' ? 'The latest forecast did not trigger any recommendation rules.' : 'Try another priority filter.'}</EmptyState>
        : (
          <ul className="space-y-3">
            {list.map((r) => (
              <li key={r.id}><Card bodyClass="p-4">
                <div className="flex flex-wrap items-center gap-2">
                  <StatusBadge status={r.priority} label={`${r.priority} priority`} />
                  <Pill tone="slate">{r.category}</Pill>
                  {r.resource && <Pill tone="indigo">{r.resource}</Pill>}
                </div>
                <p className="mt-2 text-sm font-semibold text-slate-900">{r.action}</p>
                <p className="mt-1 text-sm text-slate-600">{r.reason}</p>
                {(r.start_by_month != null || r.deadline_month != null) && (
                  <p className="mt-2 flex items-center gap-1.5 text-xs text-slate-500"><CalendarClock className="h-3.5 w-3.5" />
                    {r.start_by_month != null && <>start by month <b>{r.start_by_month}</b></>}
                    {r.start_by_month != null && r.deadline_month != null && ' · '}
                    {r.deadline_month != null && <>needed by month <b>{r.deadline_month}</b></>}
                  </p>)}
              </Card></li>
            ))}
          </ul>
        )}
      <p className="mt-6 text-xs text-slate-500">Recommendations are rule-based and tied to the latest forecast. <Link to="/forecasting" className="text-brand-600 underline">Run a new forecast</Link> to update them.</p>
    </>
  )
}
