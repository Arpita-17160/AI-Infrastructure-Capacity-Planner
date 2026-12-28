import { useMemo, useState } from 'react'
import { Award, CheckCircle2, XCircle } from 'lucide-react'
import { getActualVsPredicted, getBaselines, getIntervalCoverage, getModels, getTrainingSummary } from '../api/endpoints'
import { useApi } from '../hooks/useApi'
import { Async, Card, EmptyState, ErrorState, Loading, Notice, PageHeader, Pill, Table } from '../components/ui'
import { DataSourceBadge, useConfig } from '../components/shared'
import { ActualPredictedChart, SimpleBars } from '../components/charts'
import { TARGETS, num, pct, targetLabel } from '../lib/format'

function ReportMissing({ report, name }) {
  return (
    <Notice tone="warn" title={`${name} not available`}>
      {report?.hint || 'The report file could not be read.'} <span className="block text-xs opacity-80">File: models/{report?.file}</span>
    </Notice>
  )
}

/** Wraps a report request: loading / transport error / file missing / content. */
function ReportBlock({ state, name, children }) {
  if (state.loading && !state.data) return <Loading />
  if (state.error) return <ErrorState error={state.error} onRetry={state.reload} />
  if (!state.data?.available) return <ReportMissing report={state.data} name={name} />
  return children(state.data.rows ?? state.data)
}

export default function ModelPerformance() {
  const models = useApi(getModels, [])
  const baselines = useApi(getBaselines, [])
  const avp = useApi(() => getActualVsPredicted(), [])
  const coverage = useApi(getIntervalCoverage, [])
  const summary = useApi(getTrainingSummary, [])
  const config = useConfig()
  const [target, setTarget] = useState(null)

  const targets = useMemo(() => (models.data ? Object.keys(models.data.best_model_per_target) : []), [models.data])
  const sel = target && targets.includes(target) ? target : targets[0]

  return (
    <>
      <PageHeader title="ML Model Performance" description="How each forecasting model scored on the chronological hold-out (the last 30% of days, never used for fitting), against naive baselines." />
      <Notice tone="muted" className="mb-6" title="Read these numbers with the data source in mind">
        <span className="mr-2 inline-block"><DataSourceBadge config={config.data} /></span>
        On synthetic data, accuracy shows that the pipeline works, not real-world accuracy.
      </Notice>

      <Async state={models} loadingLabel="Loading model comparison…" errorTitle="Could not load GET /models">
        {(m) => {
          const rows = m.evaluation.filter((r) => r.target === sel)
          const ranked = [...rows].sort((a, b) => (a.rmse ?? Infinity) - (b.rmse ?? Infinity))
          const best = m.best_model_per_target[sel]
          return (
            <div className="space-y-6">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-5">
                {targets.map((t) => {
                  const row = m.evaluation.find((r) => r.target === t && r.model === m.best_model_per_target[t])
                  return (
                    <button key={t} onClick={() => setTarget(t)} className={`card p-4 text-left transition hover:border-brand-500 ${t === sel ? 'ring-2 ring-brand-500' : ''}`}>
                      <p className="text-xs font-medium uppercase tracking-wide text-slate-500">{targetLabel(t)}</p>
                      <p className="mt-1 flex items-center gap-1.5 text-lg font-semibold capitalize text-slate-900"><Award className="h-4 w-4 text-amber-500" />{m.best_model_per_target[t]}</p>
                      <p className="mt-1 text-xs text-slate-500">RMSE {num(row?.rmse, 4)} · MAPE {pct(row?.mape, 2)}</p>
                    </button>
                  )
                })}
              </div>
              <p className="text-xs text-slate-500">Trained through <b>{m.trained_through}</b>. Best model = lowest hold-out RMSE per resource. Click a card to inspect that resource below.</p>

              <Card title={`Model comparison — ${targetLabel(sel)}`} subtitle={`Sorted by RMSE (lower is better) · unit: ${TARGETS[sel]?.unit || ''}`}>
                <Table rows={ranked} rowKey={(r) => r.model} rowClass={(r) => (r.model === best ? 'bg-emerald-50/50' : '')} columns={[
                  { key: 'model', header: 'Model', render: (r) => <span className="flex items-center gap-2 font-medium capitalize text-slate-900">{r.model}{r.model === best && <Pill tone="emerald">best</Pill>}</span> },
                  { key: 'mae', header: 'MAE', align: 'right', render: (r) => num(r.mae, 4) },
                  { key: 'rmse', header: 'RMSE', align: 'right', render: (r) => num(r.rmse, 4) },
                  { key: 'mape', header: 'MAPE', align: 'right', render: (r) => pct(r.mape, 2) },
                  { key: 'extrapolates', header: 'Extrapolates', render: (r) => (r.extrapolates ? 'yes' : <span title="Skipped automatically when the forecast leaves the training range">no</span>) },
                  { key: 'seconds', header: 'Fit time', align: 'right', render: (r) => `${num(r.seconds, 2)} s` },
                  { key: 'error', header: 'Error', render: (r) => (r.error ? <span className="text-red-600">{r.error}</span> : '') },
                ]} />
                <div className="mt-4 grid grid-cols-1 gap-6 md:grid-cols-3">
                  {[['mae', 'MAE'], ['rmse', 'RMSE'], ['mape', 'MAPE (%)']].map(([k, label]) => (
                    <div key={k}><p className="mb-1 text-xs font-medium text-slate-600">{label}</p>
                      <SimpleBars rows={ranked.filter((r) => r[k] != null)} xKey="model" keys={[k]} colors={['#6366f1']} height={200} formatter={(v) => [num(v, 4), label]} /></div>
                  ))}
                </div>
              </Card>

              {/* baselines */}
              <Card title={`Baseline performance — ${targetLabel(sel)}`} subtitle="Each model vs the best driver-free baseline (last value, mean, or straight-line trend). skill = 1 − model RMSE / baseline RMSE; above 0 beats the baseline.">
                <ReportBlock state={baselines} name="Baseline comparison">
                  {(all) => {
                    const g = all.filter((r) => r.target === sel)
                    if (!g.length) return <p className="text-sm text-slate-500">No baseline rows for this resource.</p>
                    const notBeating = g.filter((r) => !r.beats_baseline)
                    return (
                      <>
                        <p className="mb-3 text-sm text-slate-600">Best baseline: <b>{g[0].best_baseline}</b> (RMSE {num(g[0].baseline_rmse, 4)}). {notBeating.length ? <span className="text-amber-700">{notBeating.length} model(s) do not beat it.</span> : 'Every model beats it.'}</p>
                        <Table rows={g} rowKey={(r) => r.model} columns={[
                          { key: 'rank', header: 'Rank', render: (r) => `#${r.rank}` },
                          { key: 'model', header: 'Model', render: (r) => <span className="capitalize">{r.model}</span> },
                          { key: 'rmse', header: 'Model RMSE', align: 'right', render: (r) => num(r.rmse, 4) },
                          { key: 'baseline_rmse', header: 'Baseline RMSE', align: 'right', render: (r) => num(r.baseline_rmse, 4) },
                          { key: 'skill', header: 'Skill', align: 'right', render: (r) => num(r.skill, 2) },
                          { key: 'beats', header: 'Beats baseline', render: (r) => (r.beats_baseline
                            ? <span className="inline-flex items-center gap-1 text-emerald-700"><CheckCircle2 className="h-4 w-4" />yes</span>
                            : <span className="inline-flex items-center gap-1 text-red-600"><XCircle className="h-4 w-4" />no</span>) },
                        ]} />
                      </>
                    )
                  }}
                </ReportBlock>
              </Card>

              {/* actual vs predicted */}
              <Card title={`Actual vs predicted — ${targetLabel(sel)}`} subtitle="Hold-out days, best model for this resource. Shaded band = prediction interval where the report has one.">
                <ReportBlock state={avp} name="Actual vs predicted report">
                  {(all) => {
                    const g = all.filter((r) => r.target === sel).sort((a, b) => String(a.date).localeCompare(String(b.date)))
                    if (!g.length) return <p className="text-sm text-slate-500">No hold-out rows for this resource.</p>
                    const n = g.length
                    const mae = g.reduce((s, r) => s + Math.abs(r.error), 0) / n
                    const rmse = Math.sqrt(g.reduce((s, r) => s + r.error ** 2, 0) / n)
                    const mape = g.reduce((s, r) => s + (r.abs_pct_error ?? 0), 0) / n
                    const withInt = g.filter((r) => r.inside_interval != null)
                    const inside = withInt.length ? withInt.filter((r) => r.inside_interval === true || r.inside_interval === 'True').length / withInt.length : null
                    return (
                      <>
                        <div className="mb-3 flex flex-wrap gap-2 text-xs">
                          <Pill tone="indigo">model: {g[0].model}</Pill><Pill>{n} hold-out days</Pill><Pill>MAE {num(mae, 4)}</Pill><Pill>RMSE {num(rmse, 4)}</Pill><Pill>MAPE {pct(mape, 2)}</Pill>
                          {inside != null && <Pill tone="emerald">{pct(inside * 100, 0)} of actuals inside the interval</Pill>}
                        </div>
                        <ActualPredictedChart rows={g} />
                      </>
                    )
                  }}
                </ReportBlock>
              </Card>

              {/* interval coverage */}
              <Card title="Prediction interval coverage" subtitle="Calibrated on the first half of the hold-out, scored on the second half. Empirical well below nominal = intervals too narrow.">
                <ReportBlock state={coverage} name="Interval coverage report">
                  {(rows) => (
                    <>
                      <Table rows={rows} rowKey={(r) => r.target} columns={[
                        { key: 'target', header: 'Resource', render: (r) => targetLabel(r.target) },
                        { key: 'model', header: 'Model', render: (r) => <span className="capitalize">{r.model}</span> },
                        { key: 'nominal', header: 'Nominal', align: 'right', render: (r) => pct(r.nominal * 100, 0) },
                        { key: 'empirical', header: 'Empirical', align: 'right', render: (r) => <span className={r.empirical < r.nominal - 0.1 ? 'font-semibold text-amber-700' : ''}>{pct(r.empirical * 100, 0)}</span> },
                        { key: 'gap', header: 'Gap', align: 'right', render: (r) => `${num((r.empirical - r.nominal) * 100, 0)} pts` },
                        { key: 'n_test', header: 'Test days', align: 'right' },
                        { key: 'mean_half_width', header: 'Mean half-width', align: 'right', render: (r) => num(r.mean_half_width, 4) },
                      ]} />
                      <p className="mt-3 text-xs text-slate-500">Intervals cover model error given the workload, not uncertainty in your growth assumption. Beyond the training range they are widened by a heuristic factor.</p>
                    </>
                  )}
                </ReportBlock>
              </Card>

              <Card title="Training summary" subtitle="models/training_summary.json">
                <ReportBlock state={summary} name="Training summary">
                  {(s) => (
                    <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
                      <div>
                        <p className="mb-2 text-xs font-semibold uppercase text-slate-500">Training data ranges (what the models have seen)</p>
                        <Table rows={Object.entries(s.data?.feature_ranges || {}).map(([k, v]) => ({ k, lo: v[0], hi: v[1] }))} rowKey={(r) => r.k}
                          columns={[{ key: 'k', header: 'Feature' }, { key: 'lo', header: 'Min', align: 'right', render: (r) => num(r.lo, 1) }, { key: 'hi', header: 'Max', align: 'right', render: (r) => num(r.hi, 1) }]} />
                      </div>
                      <div>
                        <p className="mb-2 text-xs font-semibold uppercase text-slate-500">State at training time</p>
                        <Table rows={Object.entries(s.data?.current_state || {}).map(([k, v]) => ({ k, v }))} rowKey={(r) => r.k}
                          columns={[{ key: 'k', header: 'Metric' }, { key: 'v', header: 'Value', align: 'right', render: (r) => num(r.v, 2) }]} />
                      </div>
                    </div>
                  )}
                </ReportBlock>
              </Card>
            </div>
          )
        }}
      </Async>
      {models.data && !targets.length && <EmptyState title="No models reported">GET /models returned no evaluation rows. Run <code>python -m ml.train</code>.</EmptyState>}
    </>
  )
}
