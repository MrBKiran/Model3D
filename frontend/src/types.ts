export type PresetId = 'draft' | 'standard' | 'full' | 'figure'
export type JobState = 'queued' | 'running' | 'ready' | 'failed'

export interface Job {
  id: string
  name: string
  state: JobState
  stage: string
  /** 0..1, only when a stage really measures it. */
  progress: number | null
  queuePosition: number | null
  error: string | null
  preset: PresetId
  presetUsed: PresetId | null
  createdAt: number
  vertices: number | null
  triangles: number | null
  thumbnailUrl: string | null
  sample?: boolean
}

export interface Status {
  label: string
  tone: 'ok' | 'busy' | 'warn'
  detail: string
  /** The optional Full 3D program is installed. */
  fullAvailable?: boolean
  /** The optional Figure model is installed. */
  figureAvailable?: boolean
}

export interface NewJob {
  image: Blob
  name: string
  preset: PresetId
  removeBackground: boolean
  requestKey: string
}

export interface Backend {
  kind: 'server' | 'browser'
  where: string
  presets: { id: PresetId; label: string; hint: string }[]
  status(): Promise<Status>
  cutout(image: Blob): Promise<Blob>
  create(job: NewJob): Promise<string>
  list(search: string): Promise<Job[]>
  rename(id: string, name: string): Promise<void>
  remove(id: string): Promise<void>
  /** The original coloured GLB. Preview modes never change these bytes. */
  model(id: string): Promise<Blob>
}

export const STAGE_LABELS: Record<string, string> = {
  queued: 'Queued',
  downloading_model: 'Downloading the model',
  loading_model: 'Loading the model',
  removing_background: 'Removing background',
  reconstructing: 'Reconstructing',
  extracting_mesh: 'Extracting mesh',
  generating_all_sides: 'Building every side (takes a few minutes)',
  keeping_detail: 'Keeping the fine detail',
  shaping_figure: 'Shaping the figure (takes a few minutes)',
  colouring: 'Colouring every side',
  adding_photo_detail: 'Adding photo detail',
  exporting: 'Exporting',
  ready: 'Ready',
  failed: 'Failed',
}

export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024
export const MAX_IMAGE_PIXELS = 24_000_000
