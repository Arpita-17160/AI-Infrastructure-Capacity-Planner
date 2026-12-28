import { Activity, Boxes, Brain, Network, Server, Tag } from 'lucide-react'
import { getCapacity, getHealth, getMetrics } from '../api/endpoints'
import { useApi } from '../hooks/useApi'
import { Async, Card, EmptyState, ErrorState, Loading, Notice, PageHeader, StatCard, StatusBadge } from '../components/ui'
import { BottleneckList, DataSourceBadge, ResourceCard, RunForecastLink, useConfig } from '../components/shared'
import { CapacityTimelineChart, UtilizationBars } from '../components/charts'
import { RESOURCE_KEYS, fmtDateTime, money, num, statusLabel } from '../lib/format'

export default function Overview() {
  const health = useApi(getHealth, [])
  const metrics = useApi(() => getMetrics(true), [])
  const capacity = useApi(getCapacity, [])
  const config = useConfig()
  const m = metrics.data
  const thresholds = config.data?.thresholds

  const currentAlerts = m ? RESOURCE_KEYS.filter((k) => m.resources[k] && m.resources[k].status !== 'ok') : []

  return (
    <>
      <PageHeader title="Overview Dashboard" description="Service health, current resource utilization against configured capacity, and capacity alerts from the latest forecast."
        actions={<button className="btn-secondary" onClick={() => { health.reload(); metrics.reload(); capacity.reload() }}>Refresh</button>} />

      {/* health + readiness */}
      <div className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {health.loading && !health.data ? <div className="card col-span-full"><Loading label="Checking API…" /></div>
          : health.error ? <div className="col-span-full"><ErrorState error={health.error} onRetry={health.reload} title="Health check failed" /></div>
          : (<>
            <StatCard label="API health" icon={Activity} value={health.data.status === 'ok' ? 'Healthy' : 'Degraded'} sub={`Version ${health.data.version}`} status={health.data.status} />
            <StatCard label="Model readiness" icon={Brain} value={health.data.model_loaded ? 'Loaded' : 'Not loaded'}
              sub={health.data.model_loaded ? `Trained through ${health.data.trained_through}` : health.data.detail || 'Forecasting models unavailable'}
              status={health.data.model_loaded ? 'ok' : 'degraded'} />
            <StatCard label="Latest forecast" icon={Boxes} value={health.data.has_forecast ? 'Available' : 'None yet'}
              sub={health.data.has_forecast ? 'Capacity & recommendations can be read' : 'Run a forecast to populate capacity views'} />
            <StatCard label="Planning data" icon={Tag} value={<span className="text-base"><DataSourceBadge config={config.data} /></span>}
              sub={m ? `As of ${m.as_of}` : undefined} />
          </>)}
      </div>

      {/* resource metrics */}
      <h2 className="mb-3 text-sm font-semibold text-slate-900">Current resource utilization</h2>
      <Async state={metrics} loadingLabel="Loading metrics…" errorTitle="Could not load infrastructure metrics">
        {(d) => (
          <>
            <p className="-mt-2 mb-3 text-xs text-slate-500">{d.source}. Capacity is the configured server size, not a live measurement.</p>
            <div className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              {RESOURCE_KEYS.filter((k) => d.resources[k]).map((k) => <ResourceCard key={k} k={k} r={d.resources[k]} thresholds={thresholds} />)}
            </div>
            <div className="mb-6 grid grid-cols-2 gap-4 lg:grid-cols-4">
              <StatCard label="Users" value={num(d.users, 0)} icon={Network} />
              <StatCard label="Avg requests / s" value={num(d.avg_rps, 1)} icon={Server} />
              <StatCard label="Monthly cost" value={money(d.monthly_cost_usd)} sub="usage-based model" />
              <StatCard label="Data as of" value={<span className="text-lg">{d.as_of}</span>} />
            </div>
          </>
        )}
      </Async>

      {/* charts + alerts */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <Card title="Resource utilization" subtitle="Share of configured capacity in use today (bars turn amber/orange/red at the configured thresholds)">
          {metrics.data ? <UtilizationBars resources={metrics.data.resources} /> : metrics.loading ? <Loading /> : <ErrorState error={metrics.error} onRetry={metrics.reload} />}
        </Card>

        <Card title="Projected utilization" subtitle="From the latest forecast — % of today's capacity per month">
          {capacity.loading && !capacity.data ? <Loading />
            : capacity.error?.kind === 'not_found' ? (
              <EmptyState title="No forecast yet" action={<RunForecastLink />}>Capacity projections appear after you run a forecast for a new feature.</EmptyState>)
            : capacity.error ? <ErrorState error={capacity.error} onRetry={capacity.reload} />
            : <CapacityTimelineChart timeline={capacity.data.capacity_timeline} />}
        </Card>
      </div>

      <div className="mt-6 grid grid-cols-1 gap-6 xl:grid-cols-2">
        <Card title="Capacity alerts" subtitle={capacity.data ? `Forecast for “${capacity.data.feature?.feature_name}” · ${fmtDateTime(capacity.data.generated_at)}` : 'From the latest forecast'}
          action={capacity.data && <StatusBadge status={capacity.data.summary.status} />}>
          {capacity.loading && !capacity.data ? <Loading />
            : capacity.error?.kind === 'not_found' ? <EmptyState title="No forecast alerts">Run a forecast to see projected bottlenecks.</EmptyState>
            : capacity.error ? <ErrorState error={capacity.error} onRetry={capacity.reload} />
            : (<div className="space-y-3">
                <Notice tone={capacity.data.summary.status === 'ok' ? 'ok' : capacity.data.summary.status === 'warning' ? 'warn' : 'danger'}>{capacity.data.summary.headline}</Notice>
                {capacity.data.bottlenecks.length ? <BottleneckList items={capacity.data.bottlenecks} /> : <p className="text-sm text-slate-500">No bottlenecks within the forecast horizon.</p>}
              </div>)}
        </Card>

        <Card title="Right now" subtitle="Resources already above their warning threshold today">
          {metrics.loading && !metrics.data ? <Loading />
            : !m ? <ErrorState error={metrics.error} onRetry={metrics.reload} />
            : currentAlerts.length === 0 ? <Notice tone="ok">All four resources are below their warning thresholds today.</Notice>
            : (<ul className="space-y-2">{currentAlerts.map((k) => (
                <li key={k} className="flex items-center justify-between rounded-lg border border-slate-200 p-3 text-sm">
                  <span><b>{m.resources[k].label}</b> at {num(m.resources[k].utilization_pct)}% ({num(m.resources[k].usage, 2)} / {num(m.resources[k].capacity, 0)} {m.resources[k].unit})</span>
                  <StatusBadge status={m.resources[k].status} label={statusLabel(m.resources[k].status)} />
                </li>))}</ul>)}
        </Card>
      </div>
      {config.error && <Notice tone="warn" className="mt-6" title="Thresholds unavailable">{config.error.message}</Notice>}
    </>
  )
}
