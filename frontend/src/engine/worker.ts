// In-browser engine. Runs off the main thread; the photo never leaves this device.

import * as ort from 'onnxruntime-web/webgpu'
import type { PresetId } from '../types.ts'
import { writeGlb } from './glb.ts'
import { extractMesh, type Query } from './mesh.ts'
import {
  DECODER_GRAPH,
  MODEL_BASE_URL,
  RESOLUTION,
  TRIPLANE_GRAPH,
  TRIPLANE_WEIGHTS,
} from './models.ts'
import { alphaBounds, hasTransparency, NETWORK_SIZE, squareSize } from './preprocess.ts'
import type { FromWorker, ToWorker } from './protocol.ts'
import { FEATURES, sampleTriplane } from './triplane.ts'

const CACHE = 'model3d-weights-v1'
const MAX_EDGE = 2048

const send = (message: FromWorker, transfer: Transferable[] = []) =>
  (self as unknown as Worker).postMessage(message, transfer)

async function provider(): Promise<'webgpu' | 'wasm'> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu
  return gpu && (await gpu.requestAdapter().catch(() => null)) ? 'webgpu' : 'wasm'
}

async function fetchCached(url: string, onBytes?: (received: number, total: number) => void): Promise<ArrayBuffer> {
  const cache = await caches.open(CACHE).catch(() => null)
  const cached = await cache?.match(url)
  if (cached) return cached.arrayBuffer()
  const response = await fetch(url)
  if (!response.ok || !response.body) throw new Error(`Could not download the model (${response.status}).`)
  const total = Number(response.headers.get('content-length')) || 0
  const chunks: Uint8Array<ArrayBuffer>[] = []
  const reader = response.body.getReader()
  for (let received = 0; ; ) {
    const { done, value } = await reader.read()
    if (done) break
    chunks.push(value)
    received += value.length
    onBytes?.(received, total)
  }
  const blob = new Blob(chunks)
  // A full disk must not stop generation; it only means downloading again next time.
  await cache?.put(url, new Response(blob)).catch(() => undefined)
  return blob.arrayBuffer()
}

let sessions: Promise<{ triplane: ort.InferenceSession; decoder: ort.InferenceSession }> | null = null

function loadModels(id: string) {
  sessions ??= (async () => {
    const stage = (name: string, progress: number | null = null) =>
      send({ type: 'stage', id, stage: name, progress })
    stage('downloading_model', 0)
    const weights = await fetchCached(MODEL_BASE_URL + TRIPLANE_WEIGHTS, (received, total) =>
      stage('downloading_model', total ? received / total : null),
    )
    const graph = await fetchCached(MODEL_BASE_URL + TRIPLANE_GRAPH)
    const decoderGraph = await fetchCached(MODEL_BASE_URL + DECODER_GRAPH)
    stage('loading_model')
    const executionProviders = [await provider()]
    const triplane = await ort.InferenceSession.create(graph, {
      executionProviders,
      externalData: [{ path: TRIPLANE_WEIGHTS, data: new Uint8Array(weights) }],
    })
    const decoder = await ort.InferenceSession.create(decoderGraph, { executionProviders })
    return { triplane, decoder }
  })()
  // A failed download must not poison the next attempt.
  sessions.catch(() => {
    sessions = null
  })
  return sessions
}

let cutoutSession: Promise<ort.InferenceSession> | null = null
let pageBase = self.location.href

function loadCutout() {
  cutoutSession ??= (async () => {
    // The page sends its own address first, so this also works under a sub-path.
    const response = await fetch(new URL('models/u2netp.onnx', pageBase))
    if (!response.ok) throw new Error('The background-removal model is not part of this build.')
    return ort.InferenceSession.create(await response.arrayBuffer(), { executionProviders: ['wasm'] })
  })()
  cutoutSession.catch(() => {
    cutoutSession = null
  })
  return cutoutSession
}

function context(width: number, height: number) {
  const canvas = new OffscreenCanvas(width, height)
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new Error('This browser cannot process images here.')
  ctx.imageSmoothingQuality = 'high'
  return { canvas, ctx }
}

async function toCanvas(image: Blob) {
  const bitmap = await createImageBitmap(image, { imageOrientation: 'from-image' })
  const scale = Math.min(1, MAX_EDGE / Math.max(bitmap.width, bitmap.height))
  const picture = context(Math.round(bitmap.width * scale), Math.round(bitmap.height * scale))
  picture.ctx.drawImage(bitmap, 0, 0, picture.canvas.width, picture.canvas.height)
  bitmap.close()
  return picture
}

/** U^2-Net-p: returns the same picture with the background made transparent. */
async function cutOut(picture: ReturnType<typeof context>) {
  const session = await loadCutout()
  const size = 320
  const small = context(size, size)
  small.ctx.drawImage(picture.canvas, 0, 0, size, size)
  const pixels = small.ctx.getImageData(0, 0, size, size)
  let peak = 1
  for (let i = 0; i < pixels.data.length; i++) if (i % 4 !== 3 && pixels.data[i] > peak) peak = pixels.data[i]
  const input = new Float32Array(3 * size * size)
  const mean = [0.485, 0.456, 0.406]
  const std = [0.229, 0.224, 0.225]
  for (let i = 0; i < size * size; i++)
    for (let c = 0; c < 3; c++) input[c * size * size + i] = (pixels.data[i * 4 + c] / peak - mean[c]) / std[c]
  const outputs = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, size, size]) })
  const mask = (await outputs[session.outputNames[0]].getData()) as Float32Array
  let low = Infinity
  let high = -Infinity
  for (const value of mask) {
    low = Math.min(low, value)
    high = Math.max(high, value)
  }
  for (let i = 0; i < size * size; i++) pixels.data[i * 4 + 3] = (255 * (mask[i] - low)) / (high - low || 1)
  small.ctx.putImageData(pixels, 0, 0)

  const result = context(picture.canvas.width, picture.canvas.height)
  result.ctx.drawImage(picture.canvas, 0, 0)
  result.ctx.globalCompositeOperation = 'destination-in'
  result.ctx.drawImage(small.canvas, 0, 0, result.canvas.width, result.canvas.height)
  return result
}

/** Crop to the subject, centre it on mid grey, and return the network's [1,3,512,512] input. */
function networkInput(picture: ReturnType<typeof context>): Float32Array {
  const { width, height } = picture.canvas
  const rgba = picture.ctx.getImageData(0, 0, width, height).data
  const isolated = hasTransparency(rgba)
  const box = isolated ? alphaBounds(rgba, width, height) : { x: 0, y: 0, width, height }
  if (!box) throw new Error('No subject was found in the image.')
  const side = squareSize(box, isolated)
  const square = context(side, side)
  square.ctx.fillStyle = 'rgb(128, 128, 128)'
  square.ctx.fillRect(0, 0, side, side)
  square.ctx.drawImage(
    picture.canvas,
    box.x,
    box.y,
    box.width,
    box.height,
    Math.floor((side - box.width) / 2),
    Math.floor((side - box.height) / 2),
    box.width,
    box.height,
  )
  const final = context(NETWORK_SIZE, NETWORK_SIZE)
  final.ctx.drawImage(square.canvas, 0, 0, NETWORK_SIZE, NETWORK_SIZE)
  const data = final.ctx.getImageData(0, 0, NETWORK_SIZE, NETWORK_SIZE).data
  const area = NETWORK_SIZE * NETWORK_SIZE
  const input = new Float32Array(3 * area)
  for (let i = 0; i < area; i++) for (let c = 0; c < 3; c++) input[c * area + i] = data[i * 4 + c] / 255
  return input
}

const outOfMemory = (error: unknown) => /memory|alloc|device.*lost|buffer size/i.test(String(error))

async function generate(id: string, image: Blob, preset: PresetId, removeBackground: boolean) {
  const stage = (name: string, progress: number | null = null) => send({ type: 'stage', id, stage: name, progress })
  let picture = await toCanvas(image)
  const { width, height } = picture.canvas
  if (removeBackground && !hasTransparency(picture.ctx.getImageData(0, 0, width, height).data)) {
    stage('removing_background')
    picture = await cutOut(picture)
  }
  const input = networkInput(picture)

  const { triplane, decoder } = await loadModels(id)
  stage('reconstructing')
  const encoded = await triplane.run({
    [triplane.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, NETWORK_SIZE, NETWORK_SIZE]),
  })
  const planes = (await encoded[triplane.outputNames[0]].getData()) as Float32Array

  const features = new Float32Array(32768 * FEATURES)
  const query: Query = async (points, count) => {
    sampleTriplane(planes, points, count, features)
    const outputs = await decoder.run({
      [decoder.inputNames[0]]: new ort.Tensor('float32', features.subarray(0, count * FEATURES), [count, FEATURES]),
    })
    const named = (name: string, index: number) => outputs[name] ?? outputs[decoder.outputNames[index]]
    return {
      density: (await named('density', 0).getData()) as Float32Array,
      color: (await named('color', 1).getData()) as Float32Array,
    }
  }

  stage('extracting_mesh', 0)
  const meshAt = (p: PresetId) => extractMesh(query, RESOLUTION[p === 'draft' ? 'draft' : 'standard'], (done) => stage('extracting_mesh', done))
  let presetUsed = preset
  const mesh = await meshAt(preset).catch((error) => {
    if (preset === 'draft' || !outOfMemory(error)) throw error
    presetUsed = 'draft'
    return meshAt('draft')
  })

  stage('exporting')
  const glb = writeGlb(mesh.positions, mesh.indices, mesh.colors)
  send(
    { type: 'done', id, glb, vertices: mesh.positions.length / 3, triangles: mesh.indices.length / 3, presetUsed },
    [glb.buffer],
  )
}

// One message at a time, so a cutout preview never competes with a generation for memory.
let chain = Promise.resolve()

function receive(event: MessageEvent<ToWorker>) {
  const message = event.data
  if (message.type === 'init') {
    pageBase = message.base
    return
  }
  chain = chain.then(async () => {
    try {
      if (message.type === 'cutout') {
        const result = await cutOut(await toCanvas(message.image))
        send({ type: 'cutout', id: message.id, image: await result.canvas.convertToBlob({ type: 'image/png' }) })
      } else {
        await generate(message.id, message.image, message.preset, message.removeBackground)
      }
    } catch (error) {
      const text = outOfMemory(error)
        ? 'This device ran out of memory. Close other tabs and try the Draft preset.'
        : error instanceof Error
          ? error.message
          : 'Generation failed.'
      console.error(error)
      send({ type: 'error', id: message.id, message: text })
    }
  })
}

// ONNX Runtime starts its helper threads from this same file. Those must keep the
// runtime's own message handler.
if (!self.name.startsWith('em-pthread')) self.onmessage = receive
