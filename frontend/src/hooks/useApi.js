import { useCallback, useEffect, useRef, useState } from 'react'
import { normalizeError } from '../api/client'

/**
 * Run an async API function and track { data, error, loading }.
 * - deps: re-run when they change
 * - pollMs: optional auto-refresh (keeps showing the previous data while refreshing)
 * - enabled: set false to skip
 */
export function useApi(fn, deps = [], { pollMs = 0, enabled = true } = {}) {
  const [state, setState] = useState({ data: null, error: null, loading: enabled, updatedAt: null })
  const seq = useRef(0)
  const fnRef = useRef(fn)
  fnRef.current = fn

  const run = useCallback(async (silent = false) => {
    const id = ++seq.current
    if (!silent) setState((s) => ({ ...s, loading: true, error: null }))
    try {
      const data = await fnRef.current()
      if (id === seq.current) setState({ data, error: null, loading: false, updatedAt: new Date() })
    } catch (e) {
      if (id === seq.current) setState((s) => ({ data: silent ? s.data : null, error: normalizeError(e), loading: false, updatedAt: s.updatedAt }))
    }
  }, [])

  useEffect(() => {
    if (!enabled) { setState((s) => ({ ...s, loading: false })); return undefined }
    run(false)
    let timer
    if (pollMs > 0) timer = setInterval(() => run(true), pollMs)
    return () => { seq.current++; if (timer) clearInterval(timer) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enabled, pollMs, ...deps])

  return { ...state, reload: () => run(false) }
}
