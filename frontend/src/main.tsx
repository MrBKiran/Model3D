import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App.tsx'
import { detectServer, serverBackend } from './backends/server.ts'
import './index.css'
import type { Backend } from './types.ts'

/** Served by the Python app: use it. Served as a static site, or with ?engine=browser: run here. */
async function chooseBackend(): Promise<Backend> {
  const forced = new URLSearchParams(location.search).get('engine')
  if (forced !== 'browser' && (await detectServer())) return serverBackend
  return (await import('./backends/browser.ts')).browserBackend
}

const chosen = chooseBackend()

function Root() {
  const [backend, setBackend] = useState<Backend | null>(null)
  useEffect(() => {
    void chosen.then(setBackend)
  }, [])
  return backend ? <App backend={backend} /> : <p className="p-6 text-muted">Starting…</p>
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Root />
  </StrictMode>,
)
