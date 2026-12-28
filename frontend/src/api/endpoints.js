import { request } from './client'

// Existing backend endpoints
export const getHealth = () => request({ url: '/health' })
export const getMetrics = (includeLive = true) => request({ url: '/metrics', params: { include_live: includeLive } })
export const postForecast = (body) => request({ url: '/forecast', method: 'post', data: body })
export const getCapacity = () => request({ url: '/capacity' })
export const getRecommendations = (priority) => request({ url: '/recommendations', params: priority ? { priority } : undefined })
export const getModels = () => request({ url: '/models' })

// Read-only endpoints added in Phase 3 (backend/reports.py)
export const getConfig = () => request({ url: '/config' })
export const getReportStatus = () => request({ url: '/reports/status' })
export const getTrainingSummary = () => request({ url: '/reports/training-summary' })
export const getBaselines = () => request({ url: '/reports/baselines' })
export const getActualVsPredicted = (target) => request({ url: '/reports/actual-vs-predicted', params: target ? { target } : undefined })
export const getIntervalCoverage = () => request({ url: '/reports/interval-coverage' })

// Phase 4 operations endpoints (backend/ops_api.py)
export const getAlerts = (params) => request({ url: '/alerts', params })
export const getAlertSummary = () => request({ url: '/alerts/summary' })
export const acknowledgeAlert = (id, body) => request({ url: `/alerts/${id}/acknowledge`, method: 'post', data: body })
