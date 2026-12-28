import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Dev server on 5173 (already allowed by the backend's CORS list in config/config.yaml).
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, host: 'localhost' },
  preview: { port: 4173, host: 'localhost' },
  build: {
    rollupOptions: { output: { manualChunks: { react: ['react', 'react-dom', 'react-router-dom'], charts: ['recharts'] } } },
  },
})
