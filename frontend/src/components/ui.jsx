import { AlertTriangle, CheckCircle2, Info, Inbox, Loader2, RefreshCw, WifiOff, XCircle } from 'lucide-react'
import { num, statusLabel, statusStyle } from '../lib/format'

export function Card({ title, subtitle, action, children, className = '', bodyClass = 'p-4' }) {
  return (
    <section className={`card ${className}`}>
      {(title || action) && (
        <header className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-100 px-4 py-3">
          <div>
            {title && <h3 className="card-title">{title}</h3>}
            {subtitle && <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      <div className={bodyClass}>{children}</div>
    </section>
  )
}

export function PageHeader({ title, description, actions }) {
  return (
    <div className="mb-6 flex flex-wrap items-start justify-between gap-3">
      <div>
        <h1 className="text-xl font-semibold text-slate-900 sm:text-2xl">{title}</h1>
        {description && <p className="mt-1 max-w-3xl text-sm text-slate-500">{description}</p>}
      </div>
      {actions && <div className="flex items-center gap-2">{actions}</div>}
    </div>
  )
}

export function StatusBadge({ status, label, className = '' }) {
  const s = statusStyle(status)
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ring-1 ring-inset ${s.badge} ${className}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${s.dot}`} />
      {label || statusLabel(status)}
    </span>
  )
}

export function Pill({ children, tone = 'slate' }) {
  const tones = {
    slate: 'bg-slate-100 text-slate-700 ring-slate-200',
    indigo: 'bg-indigo-50 text-indigo-700 ring-indigo-200',
    amber: 'bg-amber-50 text-amber-800 ring-amber-200',
    emerald: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
    red: 'bg-red-50 text-red-700 ring-red-200',
  }
  return <span className={`inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium ring-1 ring-inset ${tones[tone]}`}>{children}</span>
}

export function Loading({ label = 'Loading…', className = '' }) {
  return (
    <div role="status" className={`flex items-center justify-center gap-2 py-12 text-sm text-slate-500 ${className}`}>
      <Loader2 className="h-4 w-4 animate-spin" /> {label}
    </div>
  )
}

export function ErrorState({ error, onRetry, title = 'Could not load data' }) {
  const network = error?.kind === 'network' || error?.kind === 'timeout'
  const Icon = network ? WifiOff : XCircle
  return (
    <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
      <div className="flex items-start gap-3">
        <Icon className="mt-0.5 h-4 w-4 shrink-0" />
        <div className="min-w-0 flex-1">
          <p className="font-medium">{network ? 'Backend unreachable' : title}</p>
          <p className="mt-0.5 break-words text-red-700">{error?.message || 'Unknown error'}</p>
          {error?.status && <p className="mt-0.5 text-xs text-red-600">HTTP {error.status}</p>}
          {onRetry && <button onClick={onRetry} className="btn-secondary mt-3 !py-1 text-xs"><RefreshCw className="h-3 w-3" /> Retry</button>}
        </div>
      </div>
    </div>
  )
}

export function EmptyState({ title, children, action, icon: Icon = Inbox }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 bg-slate-50/60 px-6 py-10 text-center">
      <Icon className="mb-3 h-8 w-8 text-slate-400" />
      <p className="text-sm font-medium text-slate-800">{title}</p>
      {children && <div className="mt-1 max-w-md text-sm text-slate-500">{children}</div>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}

export function Notice({ tone = 'info', title, children, className = '' }) {
  const tones = {
    info: ['border-sky-200 bg-sky-50 text-sky-900', Info],
    warn: ['border-amber-200 bg-amber-50 text-amber-900', AlertTriangle],
    danger: ['border-red-200 bg-red-50 text-red-900', XCircle],
    ok: ['border-emerald-200 bg-emerald-50 text-emerald-900', CheckCircle2],
    muted: ['border-slate-300 bg-slate-100 text-slate-800', Info],
  }
  const [cls, Icon] = tones[tone]
  return (
    <div className={`flex gap-3 rounded-lg border p-3 text-sm ${cls} ${className}`}>
      <Icon className="mt-0.5 h-4 w-4 shrink-0" />
      <div className="min-w-0">
        {title && <p className="font-medium">{title}</p>}
        {children && <div className={title ? 'mt-0.5 opacity-90' : ''}>{children}</div>}
      </div>
    </div>
  )
}

/** Loading / error / content in one place so pages stay short. */
export function Async({ state, children, loadingLabel, errorTitle }) {
  if (state.loading && !state.data) return <Loading label={loadingLabel} />
  if (state.error && !state.data) return <ErrorState error={state.error} onRetry={state.reload} title={errorTitle} />
  if (!state.data) return null
  return children(state.data)
}

export function StatCard({ label, value, unit, sub, icon: Icon, status, children }) {
  return (
    <div className="card p-4">
      <div className="flex items-start justify-between">
        <p className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</p>
        {Icon && <Icon className="h-4 w-4 text-slate-400" />}
      </div>
      <p className="mt-2 flex items-baseline gap-1 text-2xl font-semibold text-slate-900">
        {value}
        {unit && <span className="text-sm font-normal text-slate-500">{unit}</span>}
      </p>
      {sub && <p className="mt-1 text-xs text-slate-500">{sub}</p>}
      {status && <div className="mt-2"><StatusBadge status={status} /></div>}
      {children}
    </div>
  )
}

/** Utilisation bar, optionally with warning / critical tick marks. */
export function UtilBar({ value, status, warning, critical }) {
  const v = Math.max(0, Number(value) || 0)
  const width = Math.min(v, 100)
  return (
    <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-slate-100" role="progressbar" aria-valuenow={Math.round(v)} aria-valuemin={0} aria-valuemax={100}>
      <div className={`h-full rounded-full ${statusStyle(status).bar}`} style={{ width: `${width}%` }} />
      {warning != null && <span className="absolute top-0 h-full w-px bg-amber-600/70" style={{ left: `${warning}%` }} title={`warning ${warning}%`} />}
      {critical != null && <span className="absolute top-0 h-full w-px bg-red-600/70" style={{ left: `${critical}%` }} title={`critical ${critical}%`} />}
    </div>
  )
}

export function Table({ columns, rows, empty = 'No rows', rowKey, rowClass }) {
  if (!rows?.length) return <p className="py-6 text-center text-sm text-slate-500">{empty}</p>
  return (
    <div className="overflow-x-auto">
      <table className="min-w-full divide-y divide-slate-100">
        <thead><tr>{columns.map((c) => <th key={c.key} className={`th ${c.align === 'right' ? 'text-right' : ''} ${c.headClass || ''}`}>{c.header}</th>)}</tr></thead>
        <tbody className="divide-y divide-slate-100">
          {rows.map((r, i) => (
            <tr key={rowKey ? rowKey(r, i) : i} className={rowClass ? rowClass(r) : ''}>
              {columns.map((c) => (
                <td key={c.key} className={`td ${c.align === 'right' ? 'text-right tabular-nums' : ''} ${c.cellClass || ''}`}>
                  {c.render ? c.render(r) : r[c.key] ?? '—'}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export const fmtNum = num
