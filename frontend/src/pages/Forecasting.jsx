import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Loader2, Play, RotateCcw } from 'lucide-react'
import { postForecast } from '../api/endpoints'
import { normalizeError } from '../api/client'
import { useForecastState } from '../context/ForecastContext'
import { Card, EmptyState, ErrorState, Notice, PageHeader, Pill, StatusBadge, Table } from '../components/ui'
import { BottleneckList, useConfig } from '../components/shared'
import { ForecastChart } from '../components/charts'
import { RESOURCE_COLORS, fmtDateTime, money, num } from '../lib/format'

// Field definitions mirror backend/schemas.py::ForecastRequest (names, bounds, defaults).
const FIELDS = [
  { name: 'feature_name', label: 'Feature name', type: 'text', required: true, max: 100, placeholder: 'Real-time Chat', help: 'Name of the new feature (1–100 characters).' },
  { name: 'user_growth', label: 'Monthly user growth (%)', type: 'number', required: true, min: -50, max: 100, step: 'any', placeholder: '10', help: 'Expected MONTHLY user growth, compounding. 10 = +10% per month. Range −50 to 100.' },
  { name: 'requests_per_day', label: 'Requests per day', type: 'number', required: true, min: 0, max: 1_000_000, step: 'any', placeholder: '1000', help: 'Requests/day the new feature generates (see scope below). 0 to 1,000,000.' },
  { name: 'current_users', label: 'Current users', type: 'number', integer: true, min: 1, max: 1_000_000_000, placeholder: 'default: from historical data', help: 'Optional. Defaults to the user count in the historical data.' },
  { name: 'messages_per_day', label: 'Messages per day (per active user)', type: 'number', min: 0, max: 1_000_000, step: 'any', placeholder: 'optional', help: 'Optional. Estimated from requests if left empty.' },
  { name: 'feature_type', label: 'Feature type', type: 'text', max: 50, placeholder: 'general', help: 'Free text, e.g. Communication. Default “general”.' },
  { name: 'requests_scope', label: 'Requests scope', type: 'select', options: [['per_user', 'per_user — per active user of the feature'], ['total', 'total — feature-wide daily total']], help: 'How to read “requests per day”.' },
  { name: 'feature_request_weight', label: 'Request weight', type: 'number', min: 0, max: 10, step: 'any', placeholder: 'default: config.yaml (1.0)', help: 'Optional. Cost of one new-feature request relative to an existing one (1.0 = same, 0.3 = lighter). Must be > 0 and ≤ 10.' },
]
const INITIAL = { feature_name: '', user_growth: '', requests_per_day: '', current_users: '', messages_per_day: '', feature_type: 'general', requests_scope: 'per_user', feature_request_weight: '' }
const EXAMPLE = { feature_name: 'Real-time Chat', user_growth: '10', requests_per_day: '1000', current_users: '10000', messages_per_day: '', feature_type: 'Communication', requests_scope: 'per_user', feature_request_weight: '' }

function validate(v) {
  const e = {}
  for (const f of FIELDS) {
    const raw = String(v[f.name] ?? '').trim()
    if (!raw) { if (f.required) e[f.name] = 'Required'; continue }
    if (f.type === 'text') { if (raw.length > f.max) e[f.name] = `At most ${f.max} characters`; continue }
    if (f.type === 'number') {
      const n = Number(raw)
      if (!Number.isFinite(n)) { e[f.name] = 'Enter a valid number'; continue }
      if (f.integer && !Number.isInteger(n)) e[f.name] = 'Must be a whole number'
      else if (f.name === 'current_users' && n <= 0) e[f.name] = 'Must be greater than 0'
      else if (f.name === 'feature_request_weight' && n <= 0) e[f.name] = 'Must be greater than 0'
      else if (n < f.min || n > f.max) e[f.name] = `Must be between ${f.min.toLocaleString()} and ${f.max.toLocaleString()}`
    }
  }
  return e
}

/** Build the request body: required fields always, optional ones only when filled (the API rejects unknown fields). */
function toBody(v) {
  const body = {
    feature_name: v.feature_name.trim(),
    user_growth: Number(v.user_growth),
    requests_per_day: Number(v.requests_per_day),
    feature_type: v.feature_type.trim() || 'general',
    requests_scope: v.requests_scope,
  }
  for (const k of ['current_users', 'messages_per_day', 'feature_request_weight']) if (String(v[k]).trim() !== '') body[k] = Number(v[k])
  return body
}

function ForecastForm({ values, setValues, onSubmit, submitting }) {
  const [touched, setTouched] = useState(false)
  const [serverErrors, setServerErrors] = useState({})
  const errors = { ...validate(values), ...serverErrors }
  const set = (name, val) => { setValues((s) => ({ ...s, [name]: val })); setServerErrors((s) => ({ ...s, [name]: undefined })) }
  const submit = async (e) => {
    e.preventDefault()
    setTouched(true)
    if (Object.keys(validate(values)).length) return
    const fieldErrors = await onSubmit(toBody(values))
    if (fieldErrors) setServerErrors(fieldErrors)
  }
  return (
    <form onSubmit={submit} noValidate className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
      {FIELDS.map((f) => {
        const err = touched || serverErrors[f.name] ? errors[f.name] : undefined
        const id = `f_${f.name}`
        return (
          <div key={f.name} className={f.name === 'feature_name' ? 'md:col-span-2' : ''}>
            <label htmlFor={id} className="mb-1 block text-xs font-medium text-slate-700">{f.label}{f.required && <span className="text-red-500"> *</span>}</label>
            {f.type === 'select' ? (
              <select id={id} className="input" value={values[f.name]} onChange={(e) => set(f.name, e.target.value)}>
                {f.options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
              </select>
            ) : (
              <input id={id} className={`input ${err ? '!border-red-400' : ''}`} type={f.type === 'number' ? 'number' : 'text'} step={f.step} inputMode={f.type === 'number' ? 'decimal' : undefined}
                value={values[f.name]} placeholder={f.placeholder} maxLength={f.type === 'text' ? f.max : undefined} aria-invalid={!!err}
                onChange={(e) => set(f.name, e.target.value)} />
            )}
            {err ? <p className="mt-1 text-xs text-red-600">{err}</p> : <p className="mt-1 text-xs text-slate-400">{f.help}</p>}
          </div>
        )
      })}
      <div className="flex flex-wrap items-end gap-2 md:col-span-2 xl:col-span-4">
        <button type="submit" className="btn-primary" disabled={submitting}>
          {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />} {submitting ? 'Forecasting…' : 'Run forecast'}
        </button>
        <button type="button" className="btn-secondary" onClick={() => { setValues(EXAMPLE); setTouched(false); setServerErrors({}) }}>Use documented example</button>
        <button type="button" className="btn-secondary" onClick={() => { setValues(INITIAL); setTouched(false); setServerErrors({}) }}><RotateCcw className="h-4 w-4" /> Reset</button>
      </div>
    </form>
  )
}

const CHARTS = [
  { key: 'cpu', col: 'cpu_peak_percent', title: 'CPU peak', unit: '% of today’s CPU', capacityOf: () => 100, capLabel: 'today’s capacity' },
  { key: 'ram', col: 'ram_peak_gb', title: 'RAM peak', unit: 'GB', capacityOf: (ci) => ci?.ram?.capacity, capLabel: 'capacity' },
  { key: 'storage', col: 'storage_gb', title: 'Storage', unit: 'GB', capacityOf: (ci) => ci?.storage?.capacity, capLabel: 'capacity' },
  { key: 'network', col: 'network_peak_mbps', title: 'Network peak', unit: 'Mbps', capacityOf: (ci) => ci?.network?.capacity, capLabel: 'capacity' },
  { key: 'cost', col: 'cost_usd', title: 'Monthly cost', unit: 'USD', capacityOf: () => null, color: '#8b5cf6' },
]

function Results({ result, coverage }) {
  const rows = result.forecast
  const hasIntervals = rows.some((r) => r.cpu_peak_percent_lower != null)
  const first = result.bottlenecks[0]
  const growth = result.assumptions?.traffic_growth_factor
  const lastW = result.workload[result.workload.length - 1]
  const interval = (r, col, d = 1) => (r[`${col}_lower`] != null ? <span className="block text-[11px] text-slate-400">{num(r[`${col}_lower`], d)} – {num(r[`${col}_upper`], d)}</span> : null)

  return (
    <div className="mt-8 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-lg font-semibold text-slate-900">Forecast for “{result.feature.feature_name}”</h2>
        <span className="text-xs text-slate-500">Generated {fmtDateTime(result.generated_at)}</span>
      </div>

      <Notice tone={result.summary.status === 'ok' ? 'ok' : result.summary.status === 'warning' ? 'warn' : 'danger'} title={`Overall: ${result.summary.status}`}>{result.summary.headline}</Notice>

      <Card title="Forecast-based insights">
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-700">
          {first && <li>First bottleneck: <b>{first.resource}</b> reaches <b>{first.severity}</b> in month {first.month} ({num(first.utilization_pct)}% of capacity).</li>}
          {!result.bottlenecks.length && <li>No resource reaches its warning threshold within the 12-month horizon.</li>}
          <li>Users grow from {num(result.feature.current_users, 0)} to <b>{num(lastW?.users, 0)}</b> by month {lastW?.month}; peak load reaches about {num(lastW?.peak_rps, 0)} requests/s.</li>
          {growth != null && <li>Effective traffic grows <b>{num(growth, 1)}×</b> over the horizon.</li>}
          {result.assumptions?.current_users_defaulted && <li>“Current users” was not given, so the user count from the historical data was used.</li>}
          <li>{result.recommendations.length} recommendation{result.recommendations.length === 1 ? '' : 's'} generated — <Link className="text-brand-600 underline" to="/recommendations">view them</Link>.</li>
        </ul>
        <div className="mt-3 flex flex-wrap gap-1.5 text-xs">
          {Object.entries(result.models_used).map(([t, m]) => <Pill key={t} tone="indigo">{t}: {m}</Pill>)}
        </div>
        {result.assumptions?.data_source && <p className="mt-3 text-xs text-slate-500">Trained on: {result.assumptions.data_source}</p>}
        {result.notes?.length > 0 && (
          <details className="mt-3 text-xs text-slate-500"><summary className="cursor-pointer font-medium text-slate-600">Model notes ({result.notes.length})</summary>
            <ul className="mt-1 list-disc space-y-1 pl-5">{result.notes.map((n, i) => <li key={i}>{n}</li>)}</ul></details>
        )}
      </Card>

      {hasIntervals
        ? <Notice tone="info">Shaded bands are {Math.round((coverage || 0.9) * 100)}% prediction intervals of the model error given the workload. They do not include uncertainty in your growth assumption, and are widened (heuristically) beyond the training range.</Notice>
        : <Notice tone="warn" title="No prediction intervals in this forecast">The saved model has no interval calibration (it predates Phase 2). Retrain with <code>python -m ml.train</code> to get them. Only point forecasts are shown.</Notice>}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {CHARTS.map((c) => (
          <Card key={c.key} title={`${c.title} — 12-month forecast`} subtitle={`${c.unit}${c.capacityOf(result.current_infrastructure) != null ? ' · dashed line = current capacity' : ''}`}>
            <ForecastChart rows={rows} valueKey={c.col} unit={c.unit.split(' ')[0]} color={c.color || RESOURCE_COLORS[c.key]} capacity={c.capacityOf(result.current_infrastructure)} capacityLabel={c.capLabel} />
          </Card>
        ))}
      </div>

      <Card title="Forecast table" subtitle={hasIntervals ? `Second line = ${Math.round((coverage || 0.9) * 100)}% prediction interval` : 'Point forecasts'}>
        <Table rows={rows} rowKey={(r) => r.month} columns={[
          { key: 'month', header: 'Month' },
          { key: 'users', header: 'Users', align: 'right', render: (r) => num(r.users, 0) },
          { key: 'cpu', header: 'CPU peak %', align: 'right', render: (r) => <>{num(r.cpu_peak_percent)}{interval(r, 'cpu_peak_percent')}</> },
          { key: 'ram', header: 'RAM GB', align: 'right', render: (r) => <>{num(r.ram_peak_gb, 2)}{interval(r, 'ram_peak_gb', 2)}</> },
          { key: 'st', header: 'Storage GB', align: 'right', render: (r) => <>{num(r.storage_gb)}{interval(r, 'storage_gb')}</> },
          { key: 'net', header: 'Network Mbps', align: 'right', render: (r) => <>{num(r.network_peak_mbps, 0)}{interval(r, 'network_peak_mbps', 0)}</> },
          { key: 'cost', header: 'Cost / month', align: 'right', render: (r) => <>{money(r.cost_usd)}{r.cost_usd_lower != null && <span className="block text-[11px] text-slate-400">{money(r.cost_usd_lower)} – {money(r.cost_usd_upper)}</span>}</> },
        ]} />
      </Card>

      <Card title="Bottlenecks" action={<Link to="/capacity" className="text-xs text-brand-600 underline">Open capacity planning</Link>}>
        {result.bottlenecks.length ? <BottleneckList items={result.bottlenecks} /> : <p className="text-sm text-slate-500">No bottlenecks within the horizon.</p>}
      </Card>

      <Card title="Workload prediction" subtitle="Traffic derived from the feature input; this drives the resource models">
        <Table rows={result.workload} rowKey={(r) => r.month} columns={[
          { key: 'month', header: 'Month' },
          { key: 'users', header: 'Users', align: 'right', render: (r) => num(r.users, 0) },
          { key: 'adoption', header: 'Adoption', align: 'right', render: (r) => `${num(r.adoption * 100, 0)}%` },
          { key: 'avg_rps', header: 'Avg req/s', align: 'right', render: (r) => num(r.avg_rps) },
          { key: 'peak_rps', header: 'Peak req/s', align: 'right', render: (r) => num(r.peak_rps) },
          { key: 'concurrent_users', header: 'Concurrent users', align: 'right', render: (r) => num(r.concurrent_users, 0) },
          { key: 'messages_per_day', header: 'Messages / day', align: 'right', render: (r) => num(r.messages_per_day, 0) },
        ]} />
      </Card>
    </div>
  )
}

export default function Forecasting() {
  const { result, setResult, request, setRequest } = useForecastState()
  const [values, setValues] = useState(request || INITIAL)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState(null)
  const config = useConfig()

  const onSubmit = async (body) => {
    setSubmitting(true); setError(null)
    try {
      const data = await postForecast(body)
      setResult(data); setRequest(values)
      return null
    } catch (e) {
      const err = normalizeError(e)
      setError(err)
      return err.kind === 'validation' ? err.fields : null
    } finally { setSubmitting(false) }
  }

  return (
    <>
      <PageHeader title="Resource Forecasting" description="Describe a new feature to get a 12-month forecast of CPU, RAM, storage, network and cost, with bottlenecks and insights. The request is sent to POST /forecast." />
      <Card title="New feature analysis" subtitle="Fields and limits match the backend ForecastRequest schema">
        <ForecastForm values={values} setValues={setValues} onSubmit={onSubmit} submitting={submitting} />
      </Card>
      {error && <div className="mt-4"><ErrorState error={error} title="Forecast failed" /></div>}
      {submitting && !result && <p className="mt-6 text-center text-sm text-slate-500">Running the models — this can take a few seconds…</p>}
      {result ? <Results result={result} coverage={config.data?.interval_coverage} />
        : !submitting && !error && <div className="mt-8"><EmptyState title="No forecast yet">Fill in the form above and run a forecast. Results will stay here while you browse other pages.</EmptyState></div>}
    </>
  )
}
