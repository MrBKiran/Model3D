import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Card } from '@astryxdesign/core/Card'
import { ProgressBar } from '@astryxdesign/core/ProgressBar'
import { SegmentedControl, SegmentedControlItem } from '@astryxdesign/core/SegmentedControl'
import { Text } from '@astryxdesign/core/Text'
import { ToggleButton } from '@astryxdesign/core/ToggleButton'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { STAGE_LABELS, type Job } from '../types.ts'
import { ViewerScene, type Counts, type ViewMode } from '../viewer/scene.ts'

interface Props {
  job: Job | undefined
  /** Fetches the selected model's GLB. */
  loadModel: (id: string) => Promise<Blob>
}

/** A small line of text that stays readable over the model. */
function Chip({ children }: { children: ReactNode }) {
  return (
    <p className="rounded-md bg-popover px-2 py-1">
      <Text type="supporting" color="secondary">
        {children}
      </Text>
    </p>
  )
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
  const toolbar = 'pointer-events-auto flex gap-1 rounded-lg bg-popover p-1 shadow-sm'
  const failure = problem || (job?.state === 'failed' ? job.error : null)
  return (
    <div ref={frame} className="relative h-full min-h-0 bg-body">
      <div ref={holder} className="absolute inset-0" />

      <div className="pointer-events-none absolute inset-x-2 top-2 flex flex-wrap items-start justify-between gap-1">
        <div className={toolbar}>
          <SegmentedControl label="Preview mode" value={mode} onChange={(value) => setMode(value as ViewMode)}>
            <SegmentedControlItem value="colour" label="Colour" />
            <SegmentedControlItem value="clay" label="Clay" />
            <SegmentedControlItem value="wireframe" label="Wireframe" />
          </SegmentedControl>
        </div>
        <div className={toolbar}>
          <ToggleButton label="Grid" isPressed={grid} onPressedChange={setGrid} />
          <Button variant="ghost" label="Reset view" onClick={() => scene.current?.reset()} />
          <Button
            variant="ghost"
            label="Fullscreen"
            onClick={() => void (document.fullscreenElement ? document.exitFullscreen() : frame.current?.requestFullscreen())}
          />
        </div>
      </div>

      {working && (
        <div className="pointer-events-none absolute inset-0 grid place-items-center" aria-live="polite">
          <Card width={256} padding={4}>
            <div className="space-y-3 text-center">
              <Text as="p" display="block" type="label">
                {job.state === 'queued' && job.queuePosition
                  ? `Queued · #${job.queuePosition}`
                  : (STAGE_LABELS[job.stage] ?? job.stage)}
              </Text>
              <ProgressBar
                label="Progress"
                isLabelHidden
                isIndeterminate={job.progress === null}
                value={Math.round((job.progress ?? 0) * 100)}
              />
            </div>
          </Card>
        </div>
      )}

      {(failure || !job) && (
        <div className="pointer-events-none absolute inset-0 grid place-items-center p-6">
          <div className="max-w-sm">
            {failure ? (
              <Banner status="error" title={failure} />
            ) : (
              <Card padding={4}>
                <Text type="body" color="secondary">
                  Add a photo to make your first model.
                </Text>
              </Card>
            )}
          </div>
        </div>
      )}

      <div className="pointer-events-none absolute inset-x-2 bottom-2 flex flex-wrap items-end justify-between gap-2">
        <Chip>
          {counts
            ? `${counts.triangles.toLocaleString()} triangles · ${counts.vertices.toLocaleString()} vertices`
            : ' '}
        </Chip>
        {job?.state === 'ready' && (
          <Chip>
            {job.sample
              ? 'Sample: a hand-built toy truck, not made from a photo.'
              : job.presetUsed === 'full'
                ? 'Full 3D · the sides the photo does not show are made up by the model'
                : job.presetUsed === 'figure'
                  ? 'Figure · the colours of the sides the picture does not show are estimated'
                  : `Colour is stored per vertex · ${job.presetUsed === 'draft' ? 'Draft' : 'Standard'} preset${
                  job.preset !== job.presetUsed ? ' (retried after running out of memory)' : ''
                }`}
          </Chip>
        )}
      </div>
    </div>
  )
}
