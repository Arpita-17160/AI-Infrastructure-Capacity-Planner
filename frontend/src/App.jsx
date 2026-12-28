import { Navigate, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import { ForecastProvider } from './context/ForecastContext'
import Overview from './pages/Overview'
import Infrastructure from './pages/Infrastructure'
import Forecasting from './pages/Forecasting'
import CapacityPlanning from './pages/CapacityPlanning'
import Recommendations from './pages/Recommendations'
import ModelPerformance from './pages/ModelPerformance'
import Alerts from './pages/Alerts'

export default function App() {
  return (
    <ForecastProvider>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Overview />} />
          <Route path="infrastructure" element={<Infrastructure />} />
          <Route path="forecasting" element={<Forecasting />} />
          <Route path="capacity" element={<CapacityPlanning />} />
          <Route path="recommendations" element={<Recommendations />} />
          <Route path="models" element={<ModelPerformance />} />
          <Route path="alerts" element={<Alerts />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </ForecastProvider>
  )
}
