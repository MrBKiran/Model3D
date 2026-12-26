import { Spinner } from '@astryxdesign/core/Spinner'
import { Theme } from '@astryxdesign/core/theme'
import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App.tsx'
import { detectServer, serverBackend } from './backends/server.ts'
import './index.css'
import { studioTheme } from './theme/studio.js'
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
  if (backend) return <App backend={backend} />
  return (
    <div className="grid h-full place-items-center">
      <Spinner size="lg" label="Starting…" />
    </div>
  )
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Theme theme={studioTheme} mode="dark">
      <Root />
    </Theme>
  </StrictMode>,
)
