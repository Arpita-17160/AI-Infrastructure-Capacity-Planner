import { getCapacity } from '../api/endpoints'
import { useApi } from '../hooks/useApi'
import { Async, Card, EmptyState, ErrorState, Loading, Notice, PageHeader, Pill, StatusBadge, Table, UtilBar } from '../components/ui'
import { BottleneckList, RunForecastLink, useConfig } from '../components/shared'
import { CapacityTimelineChart } from '../components/charts'
import { RESOURCE_KEYS, RESOURCE_LABELS, fmtDateTime, num, statusStyle } from '../lib/format'

export default function CapacityPlanning() {
  const cap = useApi(getCapacity, [])
  const config = useConfig()
  const t = config.data?.thresholds

  if (cap.loading && !cap.data) return <><PageHeader title="Capacity Planning" /><Loading label="Loading capacity analysis…" /></>
  if (cap.error?.kind === 'not_found') {
    return (
      <>
        <PageHeader title="Capacity Planning" description="Capacity utilization, limits, bottlenecks and warnings from the most recent forecast." />
        <EmptyState title="No capacity analysis yet" action={<RunForecastLink />}>GET /capacity returns the result of the latest <code>POST /forecast</code>. {cap.error.message}</EmptyState>
      </>
    )
  }
  if (cap.error && !cap.data) return <><PageHeader title="Capacity Planning" /><ErrorState error={cap.error} onRetry={cap.reload} /></>

  const d = cap.data
  const infra = d.current_infrastructure
  const status = d.summary.status

  return (
    <>
      <PageHeader title="Capacity Planning" description={`Latest forecast: “${d.feature?.feature_name}” · generated ${fmtDateTime(d.generated_at)}`}
        actions={<button className="btn-secondary" onClick={cap.reload}>Refresh</button>} />

      <Notice tone={status === 'ok' ? 'ok' : status === 'warning' ? 'warn' : 'danger'} title={`Overall status: ${status}`} className="mb-6">{d.summary.headline}</Notice>

      <div className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {RESOURCE_KEYS.filter((k) => infra[k]).map((k) => {
          const r = infra[k]
          return (
            <div key={k} className="card p-4">
              <div className="flex items-center justify-between"><p className="text-sm font-medium text-slate-900">{r.label}</p><StatusBadge status={r.severity} label={`worst: ${r.severity}`} /></div>
              <dl className="mt-3 space-y-1 text-xs text-slate-600">
                <div className="flex justify-between"><dt>Capacity limit</dt><dd className="font-medium text-slate-900">{num(r.capacity, 0)} {r.unit}</dd></div>
                <div className="flex justify-between"><dt>Usage today</dt><dd>{num(r.current_usage, 2)} {r.unit} ({num(r.current_utilization_pct)}%)</dd></div>
                <div className="flex justify-between"><dt>Peak in forecast</dt><dd className="font-medium text-slate-900">{num(r.peak_utilization_pct)}% (month {r.peak_month})</dd></div>
              </dl>
              <div className="mt-3"><UtilBar value={r.current_utilization_pct} status={r.current_status} warning={t?.[k]?.warning} critical={t?.[k]?.critical} /></div>
              <p className="mt-1.5 text-[11px] text-slate-400">today · {t?.[k] ? `warning ${t[k].warning}% · critical ${t[k].critical}%` : ''}</p>
              {r.upgrade_steps?.length > 0 && (
                <div className="mt-3 border-t border-slate-100 pt-3 text-xs text-slate-600">
                  <p className="mb-1 font-medium text-slate-800">Upgrade plan</p>
                  <ul className="space-y-0.5">{r.upgrade_steps.map((s, i) => (
                    <li key={i}>Month {s.month}: {num(s.from_capacity, 0)} → <b>{num(s.to_capacity, 0)}</b> {r.unit}{s.beyond_largest_tier && <span className="text-red-600"> (beyond largest tier)</span>}</li>))}</ul>
                </div>
              )}
            </div>
          )
        })}
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-5">
        <Card className="xl:col-span-3" title="Capacity utilization over 12 months" subtitle="% of today's configured capacity; month 0 is today. Above 100% means predicted demand exceeds what you have.">
          <CapacityTimelineChart timeline={d.capacity_timeline} height={320} />
        </Card>
        <Card className="xl:col-span-2" title="Bottlenecks & capacity warnings" subtitle="Resources that reach their warning level within the horizon">
          {d.bottlenecks.length ? <BottleneckList items={d.bottlenecks} /> : <Notice tone="ok">No resource reaches its warning threshold within the forecast horizon.</Notice>}
        </Card>
      </div>

      <Card className="mt-6" title="Month-by-month status" subtitle="Utilization % of capacity and status per month (colored by status)">
        <div className="overflow-x-auto">
          <table className="min-w-full text-sm">
            <thead><tr><th className="th">Month</th>{RESOURCE_KEYS.map((k) => <th key={k} className="th text-right">{RESOURCE_LABELS[k]}</th>)}<th className="th">Overall</th></tr></thead>
            <tbody className="divide-y divide-slate-100">
              {d.capacity_timeline.map((r) => (
                <tr key={r.month}>
                  <td className="td font-medium">{r.month === 0 ? 'Today' : `M${r.month}`}</td>
                  {RESOURCE_KEYS.map((k) => <td key={k} className={`td text-right tabular-nums ${statusStyle(r[`${k}_status`]).cell}`} title={`${num(r[`${k}_amount`], 2)} ${infra[k]?.unit || ''}`}>{num(r[`${k}_util_pct`])}%</td>)}
                  <td className="td"><StatusBadge status={r.overall_status} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-slate-500">Hover a cell to see the absolute amount. Forecasts are demand, not clipped to capacity: 180% means 1.8× what exists today.</p>
      </Card>

      <Card className="mt-6" title="Configured limits and thresholds">
        {config.error ? <Pill tone="amber">thresholds unavailable: {config.error.message}</Pill> : (
          <Table rows={RESOURCE_KEYS.map((k) => ({ k, cap: infra[k], t: t?.[k] }))} rowKey={(r) => r.k} columns={[
            { key: 'l', header: 'Resource', render: (r) => RESOURCE_LABELS[r.k] },
            { key: 'c', header: 'Capacity', align: 'right', render: (r) => (r.cap ? `${num(r.cap.capacity, 0)} ${r.cap.unit}` : '—') },
            { key: 'w', header: 'Warning ≥', align: 'right', render: (r) => (r.t ? `${r.t.warning}%` : '—') },
            { key: 'cr', header: 'Critical ≥', align: 'right', render: (r) => (r.t ? `${r.t.critical}%` : '—') },
          ]} />
        )}
      </Card>
    </>
  )
}
