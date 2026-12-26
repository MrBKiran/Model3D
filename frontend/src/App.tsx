import { AlertDialog } from '@astryxdesign/core/AlertDialog'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { StatusDot } from '@astryxdesign/core/StatusDot'
import { Tab, TabList } from '@astryxdesign/core/TabList'
import { Text } from '@astryxdesign/core/Text'
import { TextInput } from '@astryxdesign/core/TextInput'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import CreatePanel from './components/CreatePanel.tsx'
import Library from './components/Library.tsx'
import ViewportPanel from './components/ViewportPanel.tsx'
import type { Backend, Job, Status } from './types.ts'
import { SAMPLE_ID, sampleGlb, sampleJob } from './viewer/sample.ts'
import { renderThumbnail } from './viewer/scene.ts'

type Tab = 'create' | 'viewer' | 'library'
const SELECTED = 'model3d.selected'
const SAMPLE_HIDDEN = 'model3d.sampleHidden'

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

const STATUS_VARIANT = { ok: 'success', busy: 'warning', warn: 'error' } as const

/** The selected model's name, editable in place. Remounted when the selection or its name changes. */
function NameField({ job, onRename }: { job: Job | undefined; onRename: (name: string) => void }) {
  const [draft, setDraft] = useState(job?.name ?? '')
  return (
    <TextInput
      label="Selected model name"
      isLabelHidden
      size="sm"
      width="100%"
      value={draft}
      onChange={(value) => setDraft(value.slice(0, 80))}
      isDisabled={!job || job.sample}
      onKeyDown={(event) => event.key === 'Enter' && event.currentTarget.blur()}
      onBlur={() => {
        const name = draft.trim()
        if (job && name && name !== job.name) onRename(name)
      }}
    />
  )
}

export default function App({ backend }: { backend: Backend }) {
  const [jobs, setJobs] = useState<Job[]>([])
  const [loadedOnce, setLoadedOnce] = useState(false)
  const [status, setStatus] = useState<Status>({ label: 'Checking…', tone: 'busy', detail: '' })
  const [search, setSearch] = useState('')
  const [selectedId, setSelectedId] = useState<string | null>(() => localStorage.getItem(SELECTED))
  const [tab, setTab] = useState<Tab>('create')
  const [libraryOpen, setLibraryOpen] = useState(true)
  const [sampleHidden, setSampleHidden] = useState(() => localStorage.getItem(SAMPLE_HIDDEN) === '1')
  const [sampleThumbnail, setSampleThumbnail] = useState<string | null>(null)
  const [doomed, setDoomed] = useState<Job | null>(null)
  const [notice, setNotice] = useState('')
  const sample = useMemo(() => sampleGlb(), [])

  useEffect(() => {
    let url = ''
    renderThumbnail(sample)
      .then((png) => setSampleThumbnail((url = URL.createObjectURL(png))))
      .catch(console.warn)
    return () => URL.revokeObjectURL(url)
  }, [sample])

  const refresh = useCallback(async () => {
    const [next, state] = await Promise.all([backend.list(search).catch(() => null), backend.status()])
    if (next) {
      setJobs((current) => (same(current, next) ? current : next))
      setLoadedOnce(true)
    }
    setStatus((current) => (same(current, state) ? current : state))
  }, [backend, search])

  useEffect(() => {
    let stopped = false
    let timer = 0
    const poll = async () => {
      await refresh().catch(console.warn)
      if (!stopped) timer = window.setTimeout(poll, 800)
    }
    void poll()
    return () => {
      stopped = true
      clearTimeout(timer)
    }
  }, [refresh])

  const showSample = !sampleHidden && 'sample toy truck'.includes(search.trim().toLowerCase())
  const cards = useMemo(
    () => (showSample ? [...jobs, sampleJob(sampleThumbnail)] : jobs),
    [jobs, showSample, sampleThumbnail],
  )

  // The selected job stays selected even while a search hides its card.
  const found = cards.find((job) => job.id === selectedId)
  const remembered = useRef<Job | undefined>(undefined)
  if (found) remembered.current = found
  const selected =
    found ?? (search && remembered.current?.id === selectedId ? remembered.current : undefined) ?? cards[0]

  const select = useCallback((id: string) => {
    setSelectedId(id)
    localStorage.setItem(SELECTED, id)
  }, [])

  const loadModel = useCallback(
    (id: string) => (id === SAMPLE_ID ? Promise.resolve(sample) : backend.model(id)),
    [backend, sample],
  )

  const attempt = (work: Promise<unknown>) => {
    setNotice('')
    work.then(refresh).catch((error: Error) => setNotice(error.message))
  }

  async function download(job: Job) {
    const blob = await loadModel(job.id)
    const link = document.createElement('a')
    link.href = URL.createObjectURL(blob)
    link.download = `${job.name.replace(/[^\w-]+/g, '-').replace(/^-+|-+$/g, '') || 'model'}.glb`
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 10_000)
  }

  function confirmDelete(job: Job) {
    if (job.sample) {
      setSampleHidden(true)
      localStorage.setItem(SAMPLE_HIDDEN, '1')
      return
    }
    setDoomed(job)
  }

  const visible = (name: Tab) => (tab === name ? 'block' : 'hidden')

  return (
    <div className="flex h-full flex-col">
      <header className="flex items-center gap-3 border-b border-border bg-surface px-3 py-2">
        <Text as="h1" type="label" weight="bold" textWrap="nowrap">
          <span className="text-accent" aria-hidden>
            ◆
          </span>{' '}
          Model3D Studio
        </Text>
        <div className="min-w-0 flex-1">
          <div className="max-w-xs">
            <NameField
              key={`${selected?.id}:${selected?.name}`}
              job={selected}
              onRename={(name) => selected && attempt(backend.rename(selected.id, name))}
            />
          </div>
        </div>
        <p className="flex shrink-0 items-center gap-2" title={status.detail} aria-live="polite">
          <StatusDot variant={STATUS_VARIANT[status.tone]} label={status.label} aria-hidden />
          <Text type="supporting" color="primary">
            {status.label}
          </Text>
        </p>
        <div className="hidden shrink-0 lg:block">
          <Button
            size="sm"
            label={libraryOpen ? 'Hide library' : 'My models'}
            aria-expanded={libraryOpen}
            onClick={() => setLibraryOpen((open) => !open)}
          />
        </div>
      </header>

      {(status.tone === 'warn' && status.detail) || notice ? (
        <Banner status="warning" container="section" title={notice || status.detail} />
      ) : null}

      <nav className="bg-surface lg:hidden" aria-label="Sections">
        <TabList value={tab} onChange={(value) => setTab(value as Tab)} layout="fill" hasDivider>
          <Tab value="create" label="Create" />
          <Tab value="viewer" label="Viewer" />
          <Tab value="library" label="Library" />
        </TabList>
      </nav>

      <main className="flex min-h-0 flex-1">
        <section aria-label="Create" className={`${visible('create')} w-full min-h-0 border-border bg-surface lg:block lg:w-[300px] lg:shrink-0 lg:border-r`}>
          <CreatePanel
            backend={backend}
            fullAvailable={status.fullAvailable}
            figureAvailable={status.figureAvailable}
            onCreated={(id) => {
              select(id)
              setSearch('')
              setTab('viewer')
              void refresh()
            }}
          />
        </section>
        <section aria-label="Viewer" className={`${visible('viewer')} min-h-0 w-full min-w-0 lg:block lg:flex-1`}>
          <ViewportPanel job={loadedOnce ? selected : undefined} loadModel={loadModel} />
        </section>
        <section
          aria-label="My models"
          className={`${visible('library')} min-h-0 w-full border-border bg-surface ${libraryOpen ? 'lg:block' : 'lg:hidden'} lg:w-[300px] lg:shrink-0 lg:border-l`}
        >
          <Library
            jobs={cards}
            selectedId={selected?.id ?? null}
            search={search}
            onSearch={setSearch}
            onSelect={(id) => {
              select(id)
              setTab('viewer')
            }}
            onRename={(id, name) => attempt(backend.rename(id, name))}
            onDownload={(job) => void download(job).catch((error: Error) => setNotice(error.message))}
            onDelete={confirmDelete}
          />
        </section>
      </main>

      <AlertDialog
        isOpen={doomed !== null}
        onOpenChange={(open) => !open && setDoomed(null)}
        title="Delete this model?"
        description={`Delete ${doomed?.name ?? ''} and its files? This cannot be undone.`}
        cancelLabel="Keep"
        actionLabel="Delete"
        onAction={() => {
          if (doomed) attempt(backend.remove(doomed.id))
          setDoomed(null)
        }}
      />
    </div>
  )
}
