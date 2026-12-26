import { useEffect, useRef, useState } from 'react'
import { STAGE_LABELS, type Job } from '../types.ts'
import { ViewerScene, type Counts, type ViewMode } from '../viewer/scene.ts'

interface Props {
  job: Job | undefined
  /** Fetches the selected model's GLB. */
  loadModel: (id: string) => Promise<Blob>
}

export default function ViewportPanel({ job, loadModel }: Props) {
  const frame = useRef<HTMLDivElement>(null)
  const holder = useRef<HTMLDivElement>(null)
  const scene = useRef<ViewerScene | null>(null)
  const [mode, setMode] = useState<ViewMode>('colour')
  const [grid, setGrid] = useState(true)
  const [counts, setCounts] = useState<Counts | null>(null)
  const [problem, setProblem] = useState('')

  useEffect(() => {
    try {
      scene.current = new ViewerScene(holder.current!)
    } catch {
      setProblem('This browser could not start WebGL, so models cannot be shown.')
    }
    return () => {
      scene.current?.dispose()
      scene.current = null
    }
  }, [])

  const readyId = job?.state === 'ready' ? job.id : null
  useEffect(() => {
    const viewer = scene.current
    if (!viewer) return
    viewer.cancel()
    setCounts(null)
    setProblem('')
    if (!readyId) return
    let stale = false
    loadModel(readyId)
      .then((blob) => blob.arrayBuffer())
      .then((data) => (stale ? null : viewer.load(data)))
      .then((loaded) => loaded && !stale && setCounts(loaded))
      .catch((error: Error) => !stale && setProblem(`Could not open this model: ${error.message}`))
    return () => {
      stale = true
    }
  }, [readyId, loadModel])

  useEffect(() => scene.current?.setMode(mode), [mode])
  useEffect(() => scene.current?.setGrid(grid), [grid])

  const working = job && (job.state === 'queued' || job.state === 'running')
  const button = 'rounded-md bg-ink/80 px-2.5 py-1.5 text-xs backdrop-blur'
  return (
    <div ref={frame} className="relative h-full min-h-0 bg-panel">
      <div ref={holder} className="absolute inset-0" />

      <div className="pointer-events-none absolute inset-x-2 top-2 flex flex-wrap items-start justify-between gap-1">
      <div className="pointer-events-auto flex gap-1" role="group" aria-label="Preview mode">
        {(['colour', 'clay', 'wireframe'] as const).map((value) => (
          <button
            key={value}
            type="button"
            aria-pressed={mode === value}
            onClick={() => setMode(value)}
            className={`${button} capitalize ${mode === value ? 'ring-1 ring-accent' : 'text-muted'}`}
          >
            {value}
          </button>
        ))}
      </div>
      <div className="pointer-events-auto flex gap-1">
        <button type="button" className={button} aria-pressed={grid} onClick={() => setGrid((v) => !v)}>
          Grid
        </button>
        <button type="button" className={button} onClick={() => scene.current?.reset()}>
          Reset view
        </button>
        <button
          type="button"
          className={button}
          onClick={() => void (document.fullscreenElement ? document.exitFullscreen() : frame.current?.requestFullscreen())}
        >
          Fullscreen
        </button>
      </div>
      </div>

      {working && (
        <div className="pointer-events-none absolute inset-0 grid place-items-center" aria-live="polite">
          <div className="w-64 rounded-xl bg-ink/90 p-4 text-center">
            <p className="text-sm font-semibold">
              {job.state === 'queued' && job.queuePosition
                ? `Queued · #${job.queuePosition}`
                : (STAGE_LABELS[job.stage] ?? job.stage)}
            </p>
            <div
              role="progressbar"
              aria-label="Progress"
              aria-valuenow={job.progress === null ? undefined : Math.round(job.progress * 100)}
              className="mt-3 h-1.5 overflow-hidden rounded bg-line"
            >
              {job.progress === null ? (
                <div className="indeterminate h-full w-1/3 bg-accent" />
              ) : (
                <div className="h-full bg-accent" style={{ width: `${job.progress * 100}%` }} />
              )}
            </div>
          </div>
        </div>
      )}

      {(problem || job?.state === 'failed' || !job) && (
        <div className="pointer-events-none absolute inset-0 grid place-items-center p-6 text-center">
          <p className="max-w-sm rounded-xl bg-ink/90 p-4 text-sm text-muted">
            {problem || job?.error || 'Add a photo to make your first model.'}
          </p>
        </div>
      )}

      <div className="pointer-events-none absolute inset-x-2 bottom-2 flex flex-wrap items-end justify-between gap-2 text-xs">
        <p className="rounded-md bg-ink/80 px-2 py-1 text-muted">
          {counts
            ? `${counts.triangles.toLocaleString()} triangles · ${counts.vertices.toLocaleString()} vertices`
            : ' '}
        </p>
        {job?.state === 'ready' && (
          <p className="rounded-md bg-ink/80 px-2 py-1 text-muted">
            {job.sample
              ? 'Sample: a hand-built toy truck, not made from a photo.'
              : `Colour is stored per vertex · ${job.presetUsed === 'draft' ? 'Draft' : 'Standard'} preset${
                  job.preset !== job.presetUsed ? ' (retried after running out of memory)' : ''
                }`}
          </p>
        )}
      </div>
    </div>
  )
}
