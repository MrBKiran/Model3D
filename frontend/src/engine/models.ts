// TripoSR (MIT) exported to ONNX for browsers: https://huggingface.co/cgb/triposr-onnx-webgpu
// The revision is pinned so the files cannot change underneath a published site.

export const MODEL_REVISION = '6f63d20348a169e9a2f04bdd8c520816dd3200e0'

export const MODEL_BASE_URL: string =
  import.meta.env.VITE_MODEL_BASE_URL ||
  `https://huggingface.co/cgb/triposr-onnx-webgpu/resolve/${MODEL_REVISION}/`

export const TRIPLANE_GRAPH = 'triplane_q8.onnx'
export const TRIPLANE_WEIGHTS = 'triplane_q8.onnx.data'
export const DECODER_GRAPH = 'decoder.onnx'
export const DOWNLOAD_BYTES = 485_000_000

export const RESOLUTION = { draft: 128, standard: 192 } as const
