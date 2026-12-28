export const RESOURCE_KEYS = ['cpu', 'ram', 'storage', 'network']
export const RESOURCE_LABELS = { cpu: 'CPU', ram: 'RAM', storage: 'Storage', network: 'Network' }
export const RESOURCE_COLORS = { cpu: '#6366f1', ram: '#0ea5e9', storage: '#f59e0b', network: '#10b981' }

// ML target names -> readable labels, units and the resource they belong to
export const TARGETS = {
  cpu_peak_percent: { label: 'CPU peak', unit: '%' },
  ram_peak_gb: { label: 'RAM peak', unit: 'GB' },
  network_peak_mbps: { label: 'Network peak', unit: 'Mbps' },
  storage_delta_gb: { label: 'Storage growth / day', unit: 'GB' },
  cost_usd: { label: 'Monthly cost', unit: 'USD' },
}
export const targetLabel = (t) => TARGETS[t]?.label || t

export function num(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  const n = Number(v)
  if (!Number.isFinite(n)) return '—'
  if (n !== 0 && Math.abs(n) < 0.01) return n.toExponential(2)
  return n.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: 0 })
}
export const pct = (v, digits = 1) => (v === null || v === undefined ? '—' : `${num(v, digits)}%`)
export const money = (v) => (v === null || v === undefined ? '—' : `$${num(v, 0)}`)

export function fmtDateTime(v) {
  if (!v) return '—'
  const d = new Date(v)
  return Number.isNaN(d.getTime()) ? String(v) : d.toLocaleString()
}

// status -> Tailwind classes (ok < warning < critical < exceeded; drift also uses warning/drift/insufficient_data)
export const STATUS_STYLES = {
  ok: { badge: 'bg-emerald-50 text-emerald-700 ring-emerald-200', bar: 'bg-emerald-500', cell: 'bg-emerald-50 text-emerald-700', dot: 'bg-emerald-500' },
  warning: { badge: 'bg-amber-50 text-amber-700 ring-amber-200', bar: 'bg-amber-500', cell: 'bg-amber-50 text-amber-700', dot: 'bg-amber-500' },
  critical: { badge: 'bg-orange-50 text-orange-700 ring-orange-200', bar: 'bg-orange-500', cell: 'bg-orange-100 text-orange-800', dot: 'bg-orange-500' },
  exceeded: { badge: 'bg-red-50 text-red-700 ring-red-200', bar: 'bg-red-600', cell: 'bg-red-100 text-red-800', dot: 'bg-red-600' },
  drift: { badge: 'bg-red-50 text-red-700 ring-red-200', bar: 'bg-red-600', cell: 'bg-red-100 text-red-800', dot: 'bg-red-600' },
  insufficient_data: { badge: 'bg-slate-100 text-slate-700 ring-slate-300', bar: 'bg-slate-400', cell: 'bg-slate-100 text-slate-600', dot: 'bg-slate-400' },
  degraded: { badge: 'bg-amber-50 text-amber-700 ring-amber-200', bar: 'bg-amber-500', cell: 'bg-amber-50 text-amber-700', dot: 'bg-amber-500' },
  high: { badge: 'bg-red-50 text-red-700 ring-red-200', bar: 'bg-red-500', cell: '', dot: 'bg-red-500' },
  medium: { badge: 'bg-amber-50 text-amber-700 ring-amber-200', bar: 'bg-amber-500', cell: '', dot: 'bg-amber-500' },
  low: { badge: 'bg-sky-50 text-sky-700 ring-sky-200', bar: 'bg-sky-500', cell: '', dot: 'bg-sky-500' },
}
export const statusStyle = (s) => STATUS_STYLES[s] || STATUS_STYLES.insufficient_data
export const statusLabel = (s) => (s || 'unknown').replace(/_/g, ' ')
