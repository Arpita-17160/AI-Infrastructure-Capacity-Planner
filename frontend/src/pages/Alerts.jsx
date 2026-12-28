import { useState } from 'react'
import { BellRing, CheckCheck } from 'lucide-react'
import { acknowledgeAlert, getAlertSummary, getAlerts } from '../api/endpoints'
import { useApi } from '../hooks/useApi'
import { Async, Card, EmptyState, ErrorState, Notice, PageHeader, Pill, StatCard, Table } from '../components/ui'
import { fmtDateTime } from '../lib/format'

const SEVERITIES = ['critical', 'high', 'medium', 'low']
const SEV_BADGE = {
  critical: 'bg-red-100 text-red-800 ring-red-300',
  high: 'bg-orange-50 text-orange-700 ring-orange-200',
  medium: 'bg-amber-50 text-amber-700 ring-amber-200',
  low: 'bg-sky-50 text-sky-700 ring-sky-200',
}
// Two-line date so timestamps stay narrow and never run into the next column
function When({ value }) {
  if (!value) return <span className="text-slate-400">—</span>
  const d = new Date(value)
  if (Number.isNaN(d.getTime())) return <span>{String(value)}</span>
  return (
    <span className="block leading-tight">
      <span className="block text-slate-800">{d.toLocaleDateString()}</span>
      <span className="block text-xs text-slate-500">{d.toLocaleTimeString()}</span>
    </span>
  )
}

const STATUS_TONE = { open: 'red', acknowledged: 'amber', resolved: 'emerald' }

function SeverityBadge({ severity }) {
  return <span className={`inline-flex rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ring-1 ring-inset ${SEV_BADGE[severity] || SEV_BADGE.low}`}>{severity}</span>
}

function AckControl({ alert, onDone }) {
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(null)
  if (alert.status !== 'open') {
    return alert.status === 'acknowledged'
      ? <span className="text-xs text-slate-500">by {alert.acknowledged_by || '—'}<br />{fmtDateTime(alert.acknowledged_at)}</span>
      : <span className="text-xs text-slate-400">—</span>
  }
  const ack = async () => {
    setBusy(true); setErr(null)
    try { await acknowledgeAlert(alert.id, { by: 'dashboard' }); onDone() } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }
  return (
    <div>
      <button className="btn-secondary" disabled={busy} onClick={ack} aria-label={`Acknowledge alert ${alert.id}`}>
        <CheckCheck className="mr-1 h-4 w-4" />{busy ? 'Saving…' : 'Acknowledge'}
      </button>
      {err && <p className="mt-1 text-xs text-red-600">{err}</p>}
    </div>
  )
}

export default function Alerts() {
  const [view, setView] = useState('active')            // active | history
  const [severity, setSeverity] = useState('')           // '' = all
  const params = { limit: 500, ...(view === 'active' ? { status: 'active' } : {}), ...(severity ? { severity } : {}) }
  const list = useApi(() => getAlerts(params), [view, severity], { pollMs: 30000 })
  const summary = useApi(getAlertSummary, [], { pollMs: 30000 })
  const refresh = () => { list.reload(); summary.reload() }

  // `td` is nowrap by default, so wide text columns opt back in to wrapping (cellClass) and every column
  // has a minimum width; the table scrolls horizontally instead of letting cells overlap.
  const columns = [
    { key: 'severity', header: 'Severity', cellClass: 'min-w-[6rem] align-top', render: (a) => <SeverityBadge severity={a.severity} /> },
    { key: 'title', header: 'Alert', headClass: 'min-w-[20rem]', cellClass: 'min-w-[20rem] max-w-[32rem] whitespace-normal break-words align-top', render: (a) => (
      <div>
        <p className="font-medium text-slate-900">{a.title}</p>
        <p className="mt-0.5 text-xs leading-relaxed text-slate-600">{a.message}</p>
        <p className="mt-1 text-xs text-slate-400">{a.category}{a.resource ? ` · ${a.resource}` : ''}</p>
      </div>) },
    { key: 'status', header: 'Status', cellClass: 'min-w-[7rem] align-top', render: (a) => <Pill tone={STATUS_TONE[a.status] || 'slate'}>{a.status}</Pill> },
    { key: 'first_seen', header: 'First seen', cellClass: 'min-w-[8rem] align-top', render: (a) => <When value={a.first_seen} /> },
    { key: 'last_seen', header: 'Last seen', cellClass: 'min-w-[8rem] align-top', render: (a) => <When value={a.last_seen} /> },
    { key: 'occurrences', header: 'Occurrences', align: 'right', cellClass: 'min-w-[6.5rem] align-top', render: (a) => a.occurrences },
    { key: 'resolved_at', header: 'Resolved', cellClass: 'min-w-[8rem] align-top', render: (a) => <When value={a.resolved_at} /> },
    { key: 'ack', header: 'Acknowledge', cellClass: 'min-w-[10rem] whitespace-normal align-top', render: (a) => <AckControl alert={a} onDone={refresh} /> },
  ]

  const s = summary.data
  return (
    <>
      <PageHeader title="Alerts" description="Alerts raised by the automation service (thresholds, capacity exhaustion, ingestion and dependency failures). Identical alerts are merged: repeats raise the occurrence count."
        actions={<button className="btn-secondary" onClick={refresh}>Refresh</button>} />

      {summary.error && !s && <ErrorState error={summary.error} onRetry={summary.reload} title="Could not load alert summary" />}
      {s && (
        <div className="mb-6 grid grid-cols-2 gap-4 lg:grid-cols-5">
          <StatCard label="Active alerts" value={s.active} sub={`${s.unacknowledged} unacknowledged`} icon={BellRing} />
          {SEVERITIES.map((sev) => <StatCard key={sev} label={`Active ${sev}`} value={s.by_severity?.[sev] ?? 0} />)}
        </div>
      )}

      <Card bodyClass="p-0"
        title={view === 'active' ? 'Active alerts' : 'Alert history'}
        subtitle={view === 'active' ? 'Open and acknowledged alerts' : 'All alerts including resolved ones'}
        action={
          <div className="flex flex-wrap items-center gap-2">
            <div role="group" aria-label="View" className="inline-flex overflow-hidden rounded-lg ring-1 ring-slate-300">
              {[['active', 'Active'], ['history', 'History']].map(([k, l]) => (
                <button key={k} aria-pressed={view === k} onClick={() => setView(k)}
                  className={`px-3 py-1.5 text-sm ${view === k ? 'bg-indigo-600 text-white' : 'bg-white text-slate-700 hover:bg-slate-50'}`}>{l}</button>
              ))}
            </div>
            <label className="sr-only" htmlFor="sev">Severity filter</label>
            <select id="sev" className="rounded-lg border-slate-300 text-sm" value={severity} onChange={(e) => setSeverity(e.target.value)}>
              <option value="">All severities</option>
              {SEVERITIES.map((sev) => <option key={sev} value={sev}>{sev}</option>)}
            </select>
          </div>
        }>
        <Async state={list} loadingLabel="Loading alerts…" errorTitle="Could not load alerts">
          {(d) => d.alerts.length === 0
            ? <EmptyState title={view === 'active' ? 'No active alerts' : 'No alerts recorded yet'}>
                {view === 'active' ? 'Nothing is currently raised. This reflects the last evaluation by the automation service, which may not be running.' : 'The automation service has not raised any alert so far.'}
              </EmptyState>
            : <Table columns={columns} rows={d.alerts} rowKey={(a) => a.id} />}
        </Async>
      </Card>
      <Notice tone="info" title="About this page" className="mt-6">
        Data comes from the API&apos;s alert store, refreshed every 30 s. An empty list means no alert has been raised, not that the system was verified healthy.
      </Notice>
    </>
  )
}
