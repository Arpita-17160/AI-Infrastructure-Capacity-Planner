import { createContext, useContext, useState } from 'react'

// Keeps the latest POST /forecast result (and the request that produced it) while the user moves between pages.
const Ctx = createContext(null)

export function ForecastProvider({ children }) {
  const [result, setResult] = useState(null)
  const [request, setRequest] = useState(null)
  return <Ctx.Provider value={{ result, request, setResult, setRequest }}>{children}</Ctx.Provider>
}

export const useForecastState = () => useContext(Ctx)
