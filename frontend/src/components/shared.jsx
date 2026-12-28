import { Link } from 'react-router-dom'
import { AlertTriangle } from 'lucide-react'
import { getConfig } from '../api/endpoints'
import { useApi } from '../hooks/useApi'
import { RESOURCE_LABELS, num } from '../lib/format'
import { Pill, StatusBadge, UtilBar } from './ui'

export const useConfig = () => useApi(getConfig, [])

/** Says plainly whether the planning data is synthetic, real, or mixed, using the backend's own label. */
export function DataSourceBadge({ config }) {
  const label = config?.history?.data_source
  if (!label) return <Pill tone="slate">data source unknown</Pill>
  const synthetic = /^synthetic/i.test(label)
  return (
    <span title={label}>
      <Pill tone={synthetic ? 'amber' : 'emerald'}>{synthetic ? 'Historical · synthetic dataset' : 'Historical · real data'}</Pill>
    </span>
  )
}

export function ResourceCard({ k, r, thresholds }) {
  const t = thresholds?.[k]
  return (
    <div className="card p-4">
      <div className="flex items-center justify-between">
        <p className="text-sm font-medium text-slate-900">{r.label || RESOURCE_LABELS[k]}</p>
        <StatusBadge status={r.status} />
      </div>
      <p className="mt-3 flex items-baseline gap-1 text-2xl font-semibold text-slate-900">
        {num(r.utilization_pct)}<span className="text-sm font-normal text-slate-500">%</span>
      </p>
      <p className="mb-3 text-xs text-slate-500">{num(r.usage, 2)} of {num(r.capacity, 0)} {r.unit}</p>
      <UtilBar value={r.utilization_pct} status={r.status} warning={t?.warning} critical={t?.critical} />
      {t && <p className="mt-2 text-[11px] text-slate-400">warning ≥ {t.warning}% · critical ≥ {t.critical}%</p>}
    </div>
  )
}

/** List of bottlenecks / alerts. */
export function BottleneckList({ items }) {
  if (!items?.length) return null
  return (
    <ul className="space-y-2">
      {items.map((b) => (
        <li key={b.key} className="flex items-start gap-3 rounded-lg border border-slate-200 p-3">
          <AlertTriangle className={`mt-0.5 h-4 w-4 shrink-0 ${b.severity === 'exceeded' ? 'text-red-600' : b.severity === 'critical' ? 'text-orange-500' : 'text-amber-500'}`} />
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <p className="text-sm font-medium text-slate-900">{b.resource}</p>
              <StatusBadge status={b.severity} />
            </div>
            <p className="mt-0.5 text-sm text-slate-600">{b.message}</p>
            <p className="mt-1 text-xs text-slate-500">
              {b.first_warning_month != null && <>warning M{b.first_warning_month} · </>}
              {b.first_critical_month != null && <>critical M{b.first_critical_month} · </>}
              {b.first_exceeded_month != null && <>exceeded M{b.first_exceeded_month}</>}
            </p>
          </div>
        </li>
      ))}
    </ul>
  )
}

export function RunForecastLink({ children = 'Run a forecast' }) {
  return <Link to="/forecasting" className="btn-primary">{children}</Link>
}
