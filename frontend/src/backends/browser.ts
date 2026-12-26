// The static-site mode: the model runs in this browser and nothing is uploaded.

import { DOWNLOAD_BYTES } from '../engine/models.ts'
import type { FromWorker, ToWorker } from '../engine/protocol.ts'
import type { Backend, Job, NewJob, PresetId, Status } from '../types.ts'
import { renderThumbnail } from '../viewer/scene.ts'
import { idb } from './idb.ts'

const QUEUE_LOCK = 'model3d-queue'
const MAX_PENDING = 10
const FILES = ['input', 'model', 'thumbnail']

type Record = Omit<Job, 'thumbnailUrl' | 'queuePosition' | 'progress'> & {
  removeBackground: boolean
  requestKey: string
}

const records = new Map<string, Record>()
const progress = new Map<string, number | null>()
const thumbnails = new Map<string, string>()
const mine = new Set<string>() // jobs queued by this tab
const waiting = new Map<string, (message: FromWorker) => void>()
let worker: Worker | null = null
let pumping = false

const save = (record: Record) => {
  records.set(record.id, record)
  return idb.put('jobs', record)
}

function engine(): Worker {
  if (worker) return worker
  worker = new Worker(new URL('../engine/worker.ts', import.meta.url), { type: 'module' })
  worker.onmessage = (event: MessageEvent<FromWorker>) => waiting.get(event.data.id)?.(event.data)
  worker.onerror = () => {
    // The worker died (usually out of memory): fail whatever it was doing and start fresh next time.
    worker?.terminate()
    worker = null
    for (const [id, listener] of waiting) {
      listener({ type: 'error', id, message: 'The engine stopped unexpectedly. Try the Draft preset.' })
    }
  }
  worker.postMessage({ type: 'init', base: document.baseURI } satisfies ToWorker)
  return worker
}

function call(message: Exclude<ToWorker, { type: 'init' }>, onStage?: (stage: string, p: number | null) => void) {
  return new Promise<FromWorker>((resolve) => {
    waiting.set(message.id, (reply) => {
      if (reply.type === 'stage') return onStage?.(reply.stage, reply.progress)
      waiting.delete(message.id)
      resolve(reply)
    })
    engine().postMessage(message)
  })
}

const loaded = (async () => {
  for (const record of await idb.all<Record>('jobs')) records.set(record.id, record)
  // A reload stops the engine. Say so instead of silently starting the work again.
  const interrupt = async (lock: unknown) => {
    if (!lock) return // another tab is generating right now
    for (const record of records.values()) {
      if (record.state === 'queued' || record.state === 'running') {
        await save({ ...record, state: 'failed', stage: 'failed', error: 'Interrupted when the page closed.' })
      }
    }
  }
  if (navigator.locks) await navigator.locks.request(QUEUE_LOCK, { ifAvailable: true }, interrupt)
  else await interrupt(true)
})()

async function run(id: string) {
  let record = records.get(id)
  const image = await idb.get<Blob>('files', `${id}/input`)
  if (!record || !image) return
  await save((record = { ...record, state: 'running', stage: 'queued' }))
  const reply = await call(
    { type: 'generate', id, image, preset: record.preset, removeBackground: record.removeBackground },
    (stage, p) => {
      progress.set(id, p)
      const current = records.get(id)
      if (current) records.set(id, { ...current, stage })
    },
  )
  progress.delete(id)
  record = records.get(id)
  if (!record) return // deleted while it ran
  if (reply.type === 'done') {
    const model = new Blob([reply.glb], { type: 'model/gltf-binary' })
    await idb.put('files', model, `${id}/model`)
    await renderThumbnail(model)
      .then((png) => idb.put('files', png, `${id}/thumbnail`))
      .catch(console.warn)
    await save({
      ...record,
      state: 'ready',
      stage: 'ready',
      presetUsed: reply.presetUsed,
      vertices: reply.vertices,
      triangles: reply.triangles,
    })
  } else if (reply.type === 'error') {
    await save({ ...record, state: 'failed', stage: 'failed', error: reply.message })
  }
}

async function pump() {
  if (pumping) return
  pumping = true
  try {
    for (;;) {
      const next = [...records.values()]
        .filter((r) => r.state === 'queued' && mine.has(r.id))
        .sort((a, b) => a.createdAt - b.createdAt)[0]
      if (!next) break
      const work = () =>
        run(next.id).catch(async (error) => {
          console.error(error)
          await save({ ...next, state: 'failed', stage: 'failed', error: 'Could not save this model.' })
        })
      if (navigator.locks) await navigator.locks.request(QUEUE_LOCK, work)
      else await work()
    }
  } finally {
    pumping = false
  }
}

addEventListener('beforeunload', (event) => {
  if ([...records.values()].some((r) => mine.has(r.id) && (r.state === 'queued' || r.state === 'running'))) {
    event.preventDefault()
  }
})

async function webgpuAvailable() {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu
  return Boolean(gpu && (await gpu.requestAdapter().catch(() => null)))
}

let webgpu: Promise<boolean> | null = null

export const browserBackend: Backend = {
  kind: 'browser',
  where: `Runs in this browser; photos are not uploaded. The first model downloads about ${Math.round(
    DOWNLOAD_BYTES / 1e6,
  )} MB.`,
  presets: [
    { id: 'draft', label: 'Draft', hint: 'Coarser mesh, faster' },
    { id: 'standard', label: 'Standard', hint: 'Finer mesh' },
  ] satisfies { id: PresetId; label: string; hint: string }[],

  async status(): Promise<Status> {
    webgpu ??= webgpuAvailable()
    const busy = [...records.values()].some((r) => mine.has(r.id) && r.state === 'running')
    if (busy) return { label: 'Busy', tone: 'busy', detail: 'Generating in this browser' }
    return (await webgpu)
      ? { label: 'In-browser ready', tone: 'ok', detail: 'WebGPU' }
      : { label: 'No WebGPU: very slow', tone: 'warn', detail: 'Try a current Chrome or Edge on a computer with a GPU.' }
  },

  async cutout(image: Blob) {
    const reply = await call({ type: 'cutout', id: crypto.randomUUID(), image })
    if (reply.type === 'cutout') return reply.image
    throw new Error(reply.type === 'error' ? reply.message : 'Background removal failed.')
  },

  async create(job: NewJob) {
    await loaded
    const existing = [...records.values()].find((r) => r.requestKey === job.requestKey)
    if (existing) return existing.id
    const pending = [...records.values()].filter((r) => r.state === 'queued' || r.state === 'running')
    if (pending.length >= MAX_PENDING) throw new Error('The queue is full. Wait for a model to finish.')
    const id = crypto.randomUUID()
    await idb.put('files', job.image, `${id}/input`)
    mine.add(id)
    await save({
      id,
      name: job.name || 'Untitled model',
      state: 'queued',
      stage: 'queued',
      error: null,
      preset: job.preset,
      presetUsed: null,
      createdAt: Date.now(),
      vertices: null,
      triangles: null,
      removeBackground: job.removeBackground,
      requestKey: job.requestKey,
    })
    void pump()
    return id
  },

  async list(search: string) {
    await loaded
    const all = [...records.values()]
    const queued = all.filter((r) => r.state === 'queued').sort((a, b) => a.createdAt - b.createdAt)
    const needle = search.trim().toLowerCase()
    const matching = all.filter((r) => r.name.toLowerCase().includes(needle)).sort((a, b) => b.createdAt - a.createdAt)
    return Promise.all(
      matching.map(async (record): Promise<Job> => {
        if (record.state === 'ready' && !thumbnails.has(record.id)) {
          const png = await idb.get<Blob>('files', `${record.id}/thumbnail`)
          if (png) thumbnails.set(record.id, URL.createObjectURL(png))
        }
        return {
          ...record,
          progress: progress.get(record.id) ?? null,
          queuePosition: record.state === 'queued' ? queued.findIndex((q) => q.id === record.id) + 1 : null,
          thumbnailUrl: thumbnails.get(record.id) ?? null,
        }
      }),
    )
  },

  async rename(id: string, name: string) {
    const record = records.get(id)
    const clean = name.trim().slice(0, 80)
    if (record && clean) await save({ ...record, name: clean })
  },

  async remove(id: string) {
    records.delete(id)
    mine.delete(id)
    const url = thumbnails.get(id)
    if (url) URL.revokeObjectURL(url)
    thumbnails.delete(id)
    await idb.delete('jobs', id)
    for (const file of FILES) await idb.delete('files', `${id}/${file}`)
  },

  async model(id: string) {
    const blob = await idb.get<Blob>('files', `${id}/model`)
    if (!blob) throw new Error('That model is not stored in this browser.')
    return blob
  },
}
