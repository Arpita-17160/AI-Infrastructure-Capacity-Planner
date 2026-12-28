import { useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import { BellRing, BarChart3, Brain, Gauge, LayoutDashboard, Lightbulb, LineChart, Menu, Server, X } from 'lucide-react'
import { getHealth } from '../api/endpoints'
import { API_BASE_URL } from '../api/client'
import { useApi } from '../hooks/useApi'

const NAV = [
  { to: '/', label: 'Overview Dashboard', icon: LayoutDashboard, end: true },
  { to: '/infrastructure', label: 'Infrastructure Monitoring', icon: Server },
  { to: '/forecasting', label: 'Resource Forecasting', icon: LineChart },
  { to: '/capacity', label: 'Capacity Planning', icon: Gauge },
  { to: '/recommendations', label: 'Recommendations', icon: Lightbulb },
  { to: '/models', label: 'ML Model Performance', icon: Brain },
  { to: '/alerts', label: 'Alerts', icon: BellRing },
]

export function useConnection() {
  const poll = Number(import.meta.env.VITE_HEALTH_POLL_MS) || 15000
  const h = useApi(getHealth, [], { pollMs: poll })
  let state = 'checking'
  if (h.data) state = h.data.status === 'ok' ? 'online' : 'degraded'
  else if (h.error) state = 'offline'
  return { ...h, state }
}

const CONN = {
  checking: { dot: 'bg-slate-400 animate-pulse', text: 'Checking API…' },
  online: { dot: 'bg-emerald-500', text: 'API connected' },
  degraded: { dot: 'bg-amber-500', text: 'API up, models not loaded' },
  offline: { dot: 'bg-red-500', text: 'API unreachable' },
}

export function ConnectionPill({ conn }) {
  const c = CONN[conn.state]
  return (
    <span title={conn.error?.message || `${API_BASE_URL}${conn.data ? ` · v${conn.data.version}` : ''}`}
      className="inline-flex items-center gap-2 rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-medium text-slate-700">
      <span className={`h-2 w-2 rounded-full ${c.dot}`} /> {c.text}
    </span>
  )
}

function SidebarContent({ onNavigate, conn }) {
  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-2.5 px-5 py-5">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-brand-600 text-white"><BarChart3 className="h-4 w-4" /></div>
        <div className="leading-tight">
          <p className="text-sm font-semibold text-white">Capacity Planner</p>
          <p className="text-[11px] text-slate-400">AI Infrastructure</p>
        </div>
      </div>
      <nav className="flex-1 space-y-0.5 px-3" aria-label="Main">
        {NAV.map(({ to, label, icon: Icon, end }) => (
          <NavLink key={to} to={to} end={end} onClick={onNavigate}
            className={({ isActive }) => `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition ${isActive ? 'bg-white/10 text-white' : 'text-slate-300 hover:bg-white/5 hover:text-white'}`}>
            <Icon className="h-4 w-4 shrink-0" /> {label}
          </NavLink>
        ))}
      </nav>
      <div className="border-t border-white/10 px-5 py-4 text-xs text-slate-400">
        <div className="flex items-center gap-2"><span className={`h-2 w-2 rounded-full ${CONN[conn.state].dot}`} />{CONN[conn.state].text}</div>
        <p className="mt-1 truncate" title={API_BASE_URL}>{API_BASE_URL}</p>
        {conn.data && <p className="mt-0.5">API v{conn.data.version}</p>}
      </div>
    </div>
  )
}

export default function Layout() {
  const [open, setOpen] = useState(false)
  const conn = useConnection()
  return (
    <div className="min-h-screen lg:flex">
      <aside className="hidden w-64 shrink-0 bg-slate-900 lg:block"><div className="sticky top-0 h-screen"><SidebarContent conn={conn} /></div></aside>

      {open && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-slate-900/50" onClick={() => setOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-72 bg-slate-900">
            <button className="absolute right-3 top-4 text-slate-300" onClick={() => setOpen(false)} aria-label="Close menu"><X className="h-5 w-5" /></button>
            <SidebarContent conn={conn} onNavigate={() => setOpen(false)} />
          </aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center justify-between gap-3 border-b border-slate-200 bg-white/90 px-4 py-3 backdrop-blur sm:px-6">
          <button className="btn-secondary !px-2 lg:hidden" onClick={() => setOpen(true)} aria-label="Open menu"><Menu className="h-4 w-4" /></button>
          <p className="hidden text-sm text-slate-500 sm:block">New-feature capacity planning · 12-month outlook</p>
          <ConnectionPill conn={conn} />
        </header>
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
          {conn.state === 'offline' && (
            <div role="alert" className="mb-5 flex items-start gap-3 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800">
              <span className="mt-1 h-2 w-2 shrink-0 rounded-full bg-red-500" />
              <p><b>The backend is not reachable at {API_BASE_URL}.</b> Start it with <code className="rounded bg-red-100 px-1">python -m backend.main</code> from the project root. Pages will retry automatically when you reload them.</p>
            </div>
          )}
          {conn.state === 'degraded' && (
            <div role="alert" className="mb-5 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
              <b>API is up but the forecasting models are not loaded.</b> {conn.data?.detail}
            </div>
          )}
          <Outlet />
        </main>
      </div>
    </div>
  )
}
