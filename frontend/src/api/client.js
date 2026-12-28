import axios from 'axios'

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8080').replace(/\/+$/, '')
const TIMEOUT = Number(import.meta.env.VITE_API_TIMEOUT_MS) || 60000

export const http = axios.create({ baseURL: API_BASE_URL, timeout: TIMEOUT, headers: { Accept: 'application/json' } })

/** Turn any axios failure into { status, message, kind, fields } the UI can show. */
export function normalizeError(err) {
  if (err?.normalized) return err
  const out = { status: null, message: 'Unexpected error', kind: 'unknown', fields: {}, raw: err }
  if (err?.response) {
    const { status, data } = err.response
    out.status = status
    out.kind = status === 404 ? 'not_found' : status === 422 ? 'validation' : status === 503 ? 'unavailable' : 'server'
    const detail = data?.detail
    if (Array.isArray(detail)) {
      // FastAPI validation errors: [{loc:[body, field], msg, type}]
      detail.forEach((d) => { const f = d.loc?.[d.loc.length - 1]; if (f) out.fields[f] = d.msg })
      out.message = detail.map((d) => `${(d.loc || []).slice(1).join('.') || 'request'}: ${d.msg}`).join('; ')
    } else if (typeof detail === 'string') out.message = detail
    else out.message = `Request failed with status ${status}`
  } else if (err?.code === 'ECONNABORTED') {
    out.kind = 'timeout'
    out.message = `The API did not answer within ${Math.round(TIMEOUT / 1000)} s.`
  } else if (err?.request) {
    out.kind = 'network'
    out.message = `Cannot reach the API at ${API_BASE_URL}. Is the backend running (python -m backend.main)?`
  } else if (err?.message) out.message = err.message
  out.normalized = true
  return out
}

/** GET/POST wrapper that always rejects with a normalized error. */
export async function request(config) {
  try {
    const res = await http.request(config)
    return res.data
  } catch (e) {
    throw normalizeError(e)
  }
}
