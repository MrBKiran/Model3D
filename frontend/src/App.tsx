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
  const dialog = useRef<HTMLDialogElement>(null)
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
    dialog.current?.showModal()
  }

  const tone = { ok: 'bg-ok', busy: 'bg-warn', warn: 'bg-bad' }[status.tone]
  const visible = (name: Tab) => (tab === name ? 'block' : 'hidden')

  return (
    <div className="flex h-full flex-col">
      <header className="flex items-center gap-3 border-b border-line px-3 py-2">
        <h1 className="shrink-0 text-sm font-bold tracking-tight">
          <span className="text-accent">◆</span> Model3D Studio
        </h1>
        <input
          key={`${selected?.id}:${selected?.name}`}
          defaultValue={selected?.name ?? ''}
          disabled={!selected || selected.sample}
          aria-label="Selected model name"
          maxLength={80}
          onKeyDown={(event) => event.key === 'Enter' && event.currentTarget.blur()}
          onBlur={(event) => {
            const name = event.currentTarget.value.trim()
            if (selected && name && name !== selected.name) attempt(backend.rename(selected.id, name))
          }}
          className="min-w-0 flex-1 rounded-md border border-transparent bg-transparent px-2 py-1 text-sm enabled:hover:border-line disabled:text-muted"
        />
        <p className="flex shrink-0 items-center gap-2 text-xs" title={status.detail} aria-live="polite">
          <span className={`h-2 w-2 rounded-full ${tone}`} aria-hidden />
          {status.label}
        </p>
        <button
          type="button"
          className="hidden shrink-0 rounded-md border border-line px-2 py-1 text-xs lg:block"
          aria-expanded={libraryOpen}
          onClick={() => setLibraryOpen((open) => !open)}
        >
          {libraryOpen ? 'Hide library' : 'My models'}
        </button>
      </header>

      {(status.tone === 'warn' && status.detail) || notice ? (
        <p role="alert" className="border-b border-line bg-raised px-3 py-1.5 text-xs text-warn">
          {notice || status.detail}
        </p>
      ) : null}

      <nav className="grid grid-cols-3 border-b border-line text-sm lg:hidden" aria-label="Sections">
        {(['create', 'viewer', 'library'] as const).map((name) => (
          <button
            key={name}
            type="button"
            aria-current={tab === name}
            onClick={() => setTab(name)}
            className={`py-2 capitalize ${tab === name ? 'border-b-2 border-accent font-semibold' : 'text-muted'}`}
          >
            {name}
          </button>
        ))}
      </nav>

      <main className="flex min-h-0 flex-1">
        <section aria-label="Create" className={`${visible('create')} w-full min-h-0 border-line lg:block lg:w-[300px] lg:shrink-0 lg:border-r`}>
          <CreatePanel
            backend={backend}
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
          className={`${visible('library')} min-h-0 w-full border-line ${libraryOpen ? 'lg:block' : 'lg:hidden'} lg:w-[280px] lg:shrink-0 lg:border-l`}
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

      <dialog ref={dialog} className="w-80 rounded-xl border border-line bg-panel p-4" onClose={() => setDoomed(null)}>
        <form method="dialog" className="space-y-3">
          <p className="text-sm">
            Delete <strong>{doomed?.name}</strong> and its files? This cannot be undone.
          </p>
          <div className="flex justify-end gap-2 text-sm">
            <button className="rounded-md border border-line px-3 py-1.5">Keep</button>
            <button
              className="rounded-md bg-bad px-3 py-1.5 font-semibold text-ink"
              onClick={() => doomed && attempt(backend.remove(doomed.id))}
            >
              Delete
            </button>
          </div>
        </form>
      </dialog>
    </div>
  )
}
