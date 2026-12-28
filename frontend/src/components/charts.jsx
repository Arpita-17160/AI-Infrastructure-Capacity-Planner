import {
  Area, Bar, BarChart, CartesianGrid, Cell, ComposedChart, Legend, Line, LineChart, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { RESOURCE_COLORS, RESOURCE_KEYS, RESOURCE_LABELS, num } from '../lib/format'

const AXIS = { fontSize: 11, fill: '#64748b' }
const GRID = '#e2e8f0'
const STATUS_HEX = { ok: '#10b981', warning: '#f59e0b', critical: '#f97316', exceeded: '#dc2626' }

const tooltipStyle = { borderRadius: 8, border: '1px solid #e2e8f0', fontSize: 12, boxShadow: '0 2px 8px rgba(0,0,0,.08)' }

/** Current utilisation per resource (bars coloured by status) from GET /metrics. */
export function UtilizationBars({ resources, height = 260 }) {
  const data = RESOURCE_KEYS.filter((k) => resources?.[k]).map((k) => ({
    name: RESOURCE_LABELS[k], util: resources[k].utilization_pct, status: resources[k].status,
  }))
  const max = Math.max(100, ...data.map((d) => d.util))
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 8, right: 12, left: -8, bottom: 0 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="name" tick={AXIS} axisLine={false} tickLine={false} />
        <YAxis tick={AXIS} axisLine={false} tickLine={false} domain={[0, Math.ceil(max / 10) * 10]} unit="%" />
        <Tooltip contentStyle={tooltipStyle} formatter={(v) => [`${num(v)}%`, 'Utilization']} cursor={{ fill: '#f1f5f9' }} />
        <ReferenceLine y={100} stroke="#dc2626" strokeDasharray="4 4" label={{ value: 'capacity', position: 'insideTopRight', fontSize: 10, fill: '#dc2626' }} />
        <Bar dataKey="util" radius={[6, 6, 0, 0]} maxBarSize={56}>
          {data.map((d) => <Cell key={d.name} fill={STATUS_HEX[d.status] || '#6366f1'} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

/** Projected utilisation (% of today's capacity) per month from capacity_timeline. Month 0 = today. */
export function CapacityTimelineChart({ timeline, height = 300 }) {
  const data = (timeline || []).map((r) => ({
    month: r.month, cpu: r.cpu_util_pct, ram: r.ram_util_pct, storage: r.storage_util_pct, network: r.network_util_pct,
  }))
  const max = Math.max(100, ...data.flatMap((d) => RESOURCE_KEYS.map((k) => d[k] ?? 0)))
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 16, left: -8, bottom: 0 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="month" tick={AXIS} axisLine={false} tickLine={false} label={{ value: 'Month (0 = today)', position: 'insideBottom', offset: -2, fontSize: 11, fill: '#64748b' }} height={36} />
        <YAxis tick={AXIS} axisLine={false} tickLine={false} unit="%" domain={[0, Math.ceil(max / 20) * 20]} />
        <Tooltip contentStyle={tooltipStyle} formatter={(v, n) => [`${num(v)}%`, RESOURCE_LABELS[n] || n]} labelFormatter={(m) => `Month ${m}`} />
        <Legend formatter={(n) => RESOURCE_LABELS[n] || n} wrapperStyle={{ fontSize: 12 }} />
        <ReferenceLine y={100} stroke="#dc2626" strokeDasharray="4 4" label={{ value: '100% of capacity', position: 'insideTopLeft', fontSize: 10, fill: '#dc2626' }} />
        {RESOURCE_KEYS.map((k) => <Line key={k} type="monotone" dataKey={k} stroke={RESOURCE_COLORS[k]} strokeWidth={2} dot={{ r: 2 }} connectNulls />)}
      </LineChart>
    </ResponsiveContainer>
  )
}

/**
 * One forecast series with an optional prediction-interval band and a capacity line.
 * rows: forecast rows; valueKey e.g. "ram_peak_gb"; the band is drawn only if <valueKey>_lower/_upper exist.
 */
export function ForecastChart({ rows, valueKey, unit, color = '#6366f1', capacity, capacityLabel = 'capacity', height = 240 }) {
  const hasBand = rows?.some((r) => r[`${valueKey}_lower`] != null && r[`${valueKey}_upper`] != null)
  const data = (rows || []).map((r) => ({
    month: r.month, value: r[valueKey],
    band: hasBand ? [r[`${valueKey}_lower`], r[`${valueKey}_upper`]] : undefined,
  }))
  const top = Math.max(...data.map((d) => (hasBand && d.band?.[1] != null ? d.band[1] : d.value) ?? 0), capacity ?? 0)
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={data} margin={{ top: 8, right: 12, left: -4, bottom: 0 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="month" tick={AXIS} axisLine={false} tickLine={false} />
        <YAxis tick={AXIS} axisLine={false} tickLine={false} domain={[0, Math.ceil(top * 1.1)]} tickFormatter={(v) => num(v, 0)} />
        <Tooltip contentStyle={tooltipStyle} labelFormatter={(m) => `Month ${m}`}
          formatter={(v, n) => (n === 'band' ? [`${num(v?.[0])} – ${num(v?.[1])} ${unit}`, 'Interval'] : [`${num(v)} ${unit}`, 'Forecast'])} />
        {capacity != null && <ReferenceLine y={capacity} stroke="#dc2626" strokeDasharray="4 4" label={{ value: `${capacityLabel} ${num(capacity, 0)}`, position: 'insideTopLeft', fontSize: 10, fill: '#dc2626' }} />}
        {hasBand && <Area dataKey="band" stroke="none" fill={color} fillOpacity={0.18} isAnimationActive={false} />}
        <Line type="monotone" dataKey="value" stroke={color} strokeWidth={2.2} dot={{ r: 2.5 }} />
      </ComposedChart>
    </ResponsiveContainer>
  )
}

/** Generic grouped bar chart: rows -> bars for `keys`. */
export function SimpleBars({ rows, xKey, keys, colors, height = 240, unit = '', formatter }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={rows} margin={{ top: 8, right: 12, left: -4, bottom: 0 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey={xKey} tick={AXIS} axisLine={false} tickLine={false} />
        <YAxis tick={AXIS} axisLine={false} tickLine={false} tickFormatter={(v) => num(v, 2)} />
        <Tooltip contentStyle={tooltipStyle} cursor={{ fill: '#f1f5f9' }} formatter={formatter || ((v, n) => [`${num(v, 3)}${unit}`, n])} />
        {keys.length > 1 && <Legend wrapperStyle={{ fontSize: 12 }} />}
        {keys.map((k, i) => <Bar key={k} dataKey={k} fill={colors?.[i] || '#6366f1'} radius={[4, 4, 0, 0]} maxBarSize={40} />)}
      </BarChart>
    </ResponsiveContainer>
  )
}

/** Hold-out actual vs predicted with the interval band when the report has it. */
export function ActualPredictedChart({ rows, height = 300 }) {
  const hasBand = rows?.some((r) => r.lower != null && r.upper != null)
  const data = (rows || []).map((r) => ({
    date: r.date, actual: r.actual, predicted: r.predicted, band: hasBand ? [r.lower, r.upper] : undefined,
  }))
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={data} margin={{ top: 8, right: 12, left: -4, bottom: 0 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="date" tick={AXIS} axisLine={false} tickLine={false} minTickGap={32} />
        <YAxis tick={AXIS} axisLine={false} tickLine={false} domain={['auto', 'auto']} tickFormatter={(v) => num(v, 2)} />
        <Tooltip contentStyle={tooltipStyle} formatter={(v, n) => (n === 'band' ? [`${num(v?.[0], 3)} – ${num(v?.[1], 3)}`, 'Interval'] : [num(v, 4), n])} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {hasBand && <Area dataKey="band" name="Prediction interval" stroke="none" fill="#6366f1" fillOpacity={0.15} isAnimationActive={false} />}
        <Line type="monotone" dataKey="predicted" name="Predicted" stroke="#6366f1" strokeWidth={1.8} dot={false} isAnimationActive={false} />
        <Line type="monotone" dataKey="actual" name="Actual" stroke="#0f172a" strokeWidth={1.6} dot={false} isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer>
  )
}

/** Rolling chart of live host samples collected in the browser (each point = one real GET /metrics poll). */
export function LiveSamplesChart({ samples, height = 220 }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={samples} margin={{ top: 8, right: 12, left: -8, bottom: 0 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="t" tick={AXIS} axisLine={false} tickLine={false} minTickGap={40} />
        <YAxis tick={AXIS} axisLine={false} tickLine={false} unit="%" domain={[0, 100]} />
        <Tooltip contentStyle={tooltipStyle} formatter={(v, n) => [`${num(v)}%`, n]} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <Line type="monotone" dataKey="cpu" name="CPU" stroke={RESOURCE_COLORS.cpu} strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line type="monotone" dataKey="mem" name="Memory" stroke={RESOURCE_COLORS.ram} strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line type="monotone" dataKey="disk" name="Disk" stroke={RESOURCE_COLORS.storage} strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  )
}
