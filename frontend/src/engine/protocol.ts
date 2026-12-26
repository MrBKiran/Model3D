import type { PresetId } from '../types.ts'

export type ToWorker =
  | { type: 'init'; base: string }
  | { type: 'cutout'; id: string; image: Blob }
  | { type: 'generate'; id: string; image: Blob; preset: PresetId; removeBackground: boolean }

export type FromWorker =
  | { type: 'stage'; id: string; stage: string; progress: number | null }
  | { type: 'cutout'; id: string; image: Blob }
  | {
      type: 'done'
      id: string
      glb: Uint8Array<ArrayBuffer>
      vertices: number
      triangles: number
      presetUsed: PresetId
    }
  | { type: 'error'; id: string; message: string }
