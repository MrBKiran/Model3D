// The local app: FastAPI on this computer, TripoSR in its GPU worker.

import type { Backend, Job, NewJob, PresetId, Status } from '../types.ts'

interface ApiJob {
  id: string
  name: string
  state: Job['state']
  stage: string
  queue_position: number | null
  error: string | null
  preset: PresetId
  preset_used: PresetId | null
  created_at: number
  vertices: number | null
  triangles: number | null
  assets: Partial<Record<'input' | 'cutout' | 'thumbnail' | 'model', string>>
}

interface Health {
  app: string
  full_3d?: boolean
  figure?: boolean
  worker: { state: string; detail?: string; gpu?: string | null }
}

const url = (path: string) => new URL(`.${path}`, document.baseURI).href

async function request(path: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(url(path), init).catch(() => {
    throw new Error('The local server is not responding.')
  })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Request failed (${response.status}).`)
  }
  return response
}

/** True when this page is served by the Python app rather than a static host. */
export async function detectServer(): Promise<boolean> {
  try {
    const body = (await (await request('/api/health')).json()) as Health
    return body.app === 'model3d-studio'
  } catch {
    return false
  }
}

export const serverBackend: Backend = {
  kind: 'server',
  where: 'Photos and models stay on this computer.',
  presets: [
    { id: 'draft', label: 'Draft', hint: 'Coarser mesh, needs less GPU memory' },
    { id: 'standard', label: 'Standard', hint: 'Finer mesh' },
    { id: 'full', label: 'Full 3D', hint: 'Builds every side, not only what the photo shows. Takes a few minutes.' },
    { id: 'figure', label: 'Figure', hint: 'For people, drawings and characters. Unseen sides get estimated colours.' },
  ],

  async status(): Promise<Status> {
    let health: Health
    try {
      health = await (await request('/api/health')).json()
    } catch (error) {
      return { label: 'Server offline', tone: 'warn', detail: (error as Error).message }
    }
    const { state, detail = '', gpu } = health.worker
    if (state === 'ready' || state === 'busy') {
      // Without a GPU the worker only runs when CPU mode was asked for; say so.
      const label = state === 'busy' ? 'Busy' : gpu ? 'Local GPU ready' : 'Ready on CPU (slow)'
      const detail = gpu ?? 'No GPU: generation runs on the CPU and is slow.'
      return { label, tone: state === 'busy' ? 'busy' : gpu ? 'ok' : 'warn', detail, fullAvailable: health.full_3d, figureAvailable: health.figure }
    }
    if (state === 'loading') return { label: 'Loading model', tone: 'busy', detail }
    if (state === 'setup_required') return { label: 'Setup required', tone: 'warn', detail }
    return { label: 'Worker offline', tone: 'warn', detail }
  },

  async cutout(image: Blob) {
    const form = new FormData()
    form.append('image', image, 'photo')
    return (await request('/api/cutout', { method: 'POST', body: form })).blob()
  },

  async create(job: NewJob) {
    const form = new FormData()
    form.append('image', job.image, 'photo')
    form.append('name', job.name)
    form.append('preset', job.preset)
    form.append('remove_background', String(job.removeBackground))
    form.append('request_key', job.requestKey)
    return ((await (await request('/api/jobs', { method: 'POST', body: form })).json()) as { id: string }).id
  },

  async list(search: string): Promise<Job[]> {
    const body = await (await request(`/api/models?q=${encodeURIComponent(search)}`)).json()
    return (body.items as ApiJob[]).map((job) => ({
      id: job.id,
      name: job.name,
      state: job.state,
      stage: job.stage,
      progress: null,
      queuePosition: job.queue_position,
      error: job.error,
      preset: job.preset,
      presetUsed: job.preset_used,
      createdAt: job.created_at * 1000,
      vertices: job.vertices,
      triangles: job.triangles,
      thumbnailUrl: job.assets.thumbnail ? url(job.assets.thumbnail) : null,
    }))
  },

  async rename(id: string, name: string) {
    await request(`/api/jobs/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    })
  },

  async remove(id: string) {
    await request(`/api/jobs/${id}`, { method: 'DELETE' })
  },

  async model(id: string) {
    return (await request(`/api/jobs/${id}/model`)).blob()
  },
}
