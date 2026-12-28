import { useEffect, useRef, useState } from 'react'
import { Cpu, HardDrive, MemoryStick, Network, Radio } from 'lucide-react'
import { getMetrics } from '../api/endpoints'
import { useApi } from '../hooks/useApi'
import { Async, Card, EmptyState, Notice, PageHeader, Pill, StatCard, Table } from '../components/ui'
import { DataSourceBadge, ResourceCard, useConfig } from '../components/shared'
import { LiveSamplesChart } from '../components/charts'
import { RESOURCE_KEYS, fmtDateTime, num } from '../lib/format'

export default function Infrastructure() {
  const poll = Number(import.meta.env.VITE_LIVE_POLL_MS) || 5000
  const metrics = useApi(() => getMetrics(true), [], { pollMs: poll })
  const config = useConfig()
  const [samples, setSamples] = useState([])
  const lastTs = useRef(null)

  // Collect each real live_host sample the API returns (no synthetic points); keep the last 40.
  useEffect(() => {
    const h = metrics.data?.live_host
    if (!h || h.timestamp === lastTs.current) return
    lastTs.current = h.timestamp
    setSamples((s) => [...s, { t: new Date(h.timestamp).toLocaleTimeString(), cpu: h.cpu_usage_percent, mem: h.memory_usage_percent, disk: h.disk_usage_percent }].slice(-40))
  }, [metrics.data])

  const live = metrics.data?.live_host
  const thresholds = config.data?.thresholds
  const infra = config.data?.infrastructure

  return (
    <>
      <PageHeader title="Infrastructure Monitoring"
        description="Two different things are shown here and kept apart: the planning basis (historical data the forecasts use) and a live sample of the machine running the API."
        actions={<span className="text-xs text-slate-500">{metrics.updatedAt ? `Updated ${metrics.updatedAt.toLocaleTimeString()} · every ${Math.round(poll / 1000)} s` : ''}</span>} />

      <Async state={metrics} loadingLabel="Loading infrastructure metrics…" errorTitle="Could not load metrics">
        {(d) => (
          <div className="space-y-8">
            {/* planning basis */}
            <section>
              <div className="mb-3 flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-semibold text-slate-900">Planning basis — utilization vs configured capacity</h2>
                <DataSourceBadge config={config.data} />
                <Pill tone="slate">not live</Pill>
              </div>
              <Notice tone="info" className="mb-4" title="Historical data, not a live reading">
                {d.source}, as of <b>{d.as_of}</b>. {config.data?.history?.data_source && <>Dataset: {config.data.history.data_source}. </>}
                Capacity limits come from <code>config/config.yaml</code>; they describe the server being planned for.
              </Notice>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
                {RESOURCE_KEYS.filter((k) => d.resources[k]).map((k) => <ResourceCard key={k} k={k} r={d.resources[k]} thresholds={thresholds} />)}
              </div>
            </section>

            <Card title="Configured capacity limits" subtitle="Usage on the planning basis against the limits and thresholds the capacity analysis applies">
              <Table rows={RESOURCE_KEYS.filter((k) => d.resources[k]).map((k) => ({ k, ...d.resources[k], t: thresholds?.[k] }))} rowKey={(r) => r.k}
                columns={[
                  { key: 'label', header: 'Resource', render: (r) => <b className="font-medium text-slate-900">{r.label}</b> },
                  { key: 'usage', header: 'Usage', align: 'right', render: (r) => `${num(r.usage, 2)} ${r.unit}` },
                  { key: 'capacity', header: 'Capacity limit', align: 'right', render: (r) => `${num(r.capacity, 0)} ${r.unit}` },
                  { key: 'utilization_pct', header: 'Utilization', align: 'right', render: (r) => `${num(r.utilization_pct)}%` },
                  { key: 'w', header: 'Warning at', align: 'right', render: (r) => (r.t ? `${r.t.warning}%` : '—') },
                  { key: 'c', header: 'Critical at', align: 'right', render: (r) => (r.t ? `${r.t.critical}%` : '—') },
                  { key: 'status', header: 'Status', render: (r) => <span className="capitalize">{r.status}</span> },
                ]} />
              {infra && <p className="mt-3 text-xs text-slate-500">Configured server: {infra.cpu_cores} CPU cores · {infra.ram_gb} GB RAM · {infra.storage_gb} GB storage · {infra.network_mbps} Mbps network. Usage is the average of the last 30 daily peaks (CPU % is converted to cores).</p>}
            </Card>

            {/* live host */}
            <section>
              <div className="mb-3 flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-semibold text-slate-900">Live host metrics</h2>
                <Pill tone="emerald"><Radio className="mr-1 h-3 w-3" />live sample</Pill>
              </div>
              {!live ? (
                <EmptyState title="No live host sample available">The API did not return <code>live_host</code> (the sampler may be unavailable on this machine).</EmptyState>
              ) : (
                <>
                  <Notice tone="warn" className="mb-4" title="This is the machine running the API">
                    Sampled {fmtDateTime(live.timestamp)} with psutil. It is <b>not</b> the planned infrastructure and is not compared with the capacity limits above.
                  </Notice>
                  <div className="mb-4 grid grid-cols-2 gap-4 lg:grid-cols-4">
                    <StatCard label="CPU" icon={Cpu} value={num(live.cpu_usage_percent)} unit="%" />
                    <StatCard label="Memory" icon={MemoryStick} value={num(live.memory_usage_percent)} unit="%" sub={`${num(live.memory_usage_gb, 2)} GB used`} />
                    <StatCard label="Disk" icon={HardDrive} value={num(live.disk_usage_percent)} unit="%" sub={`${num(live.storage_used_gb, 1)} GB used`} />
                    <StatCard label="Network" icon={Network} value={num(live.network_mbps, 2)} unit="Mbps" sub={`in ${num(live.network_in_mb, 3)} MB · out ${num(live.network_out_mb, 3)} MB since last sample`} />
                  </div>
                  <Card title="Live samples this session" subtitle={`Each point is one real sample returned by the API while this page was open (${samples.length} so far). Nothing is simulated.`}>
                    {samples.length < 2 ? <p className="py-8 text-center text-sm text-slate-500">Collecting samples… the chart appears after the second refresh.</p> : <LiveSamplesChart samples={samples} />}
                  </Card>
                </>
              )}
            </section>
          </div>
        )}
      </Async>
    </>
  )
}
