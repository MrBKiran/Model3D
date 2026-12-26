// Turns a triplane into a coloured mesh, asking the decoder network only where it matters.

import { marchingCubes, signedVolume, type Surface } from './marchingCubes.ts'
import { RADIUS } from './triplane.ts'

export const DENSITY_THRESHOLD = 25

/** Runs the decoder for `count` xyz points. */
export type Query = (points: Float32Array, count: number) => Promise<{ density: Float32Array; color: Float32Array }>

const BATCH = 32768
const STEP = 4 // fine cells per coarse cell

async function evaluate(
  query: Query,
  total: number,
  point: (i: number, out: Float32Array, at: number) => void,
  take: (i: number, density: number, color: Float32Array, at: number) => void,
  onProgress?: (done: number) => void,
) {
  const points = new Float32Array(BATCH * 3)
  for (let start = 0; start < total; start += BATCH) {
    const count = Math.min(BATCH, total - start)
    for (let i = 0; i < count; i++) point(start + i, points, i * 3)
    const { density, color } = await query(points, count)
    for (let i = 0; i < count; i++) take(start + i, density[i], color, i * 3)
    onProgress?.((start + count) / total)
  }
}

/**
 * Density over an n*n*n grid. A coarse pass finds the cells the surface can pass through;
 * only those (and their neighbours) are evaluated at full resolution.
 */
export async function densityGrid(query: Query, n: number, onProgress?: (done: number) => void) {
  const m = Math.ceil((n - 1) / STEP) + 1
  const fineIndex = (c: number) => Math.min(c * STEP, n - 1)
  const world = (i: number) => -RADIUS + (2 * RADIUS * i) / (n - 1)

  const coarse = new Float32Array(m * m * m)
  await evaluate(
    query,
    coarse.length,
    (i, out, at) => {
      out[at] = world(fineIndex(Math.floor(i / (m * m))))
      out[at + 1] = world(fineIndex(Math.floor(i / m) % m))
      out[at + 2] = world(fineIndex(i % m))
    },
    (i, density) => {
      coarse[i] = density
    },
  )

  // Mark cells near the surface, with one cell of margin for thin parts.
  const cells = m - 1
  const active = new Uint8Array(cells ** 3)
  for (let x = 0; x < cells; x++) {
    for (let y = 0; y < cells; y++) {
      for (let z = 0; z < cells; z++) {
        let low = Infinity
        let high = -Infinity
        for (let c = 0; c < 8; c++) {
          const value = coarse[((x + (c & 1)) * m + y + ((c >> 1) & 1)) * m + z + (c >> 2)]
          if (value < low) low = value
          if (value > high) high = value
        }
        if (high < DENSITY_THRESHOLD * 0.2 || low >= DENSITY_THRESHOLD) continue
        for (let i = Math.max(0, x - 1); i <= Math.min(cells - 1, x + 1); i++)
          for (let j = Math.max(0, y - 1); j <= Math.min(cells - 1, y + 1); j++)
            for (let k = Math.max(0, z - 1); k <= Math.min(cells - 1, z + 1); k++)
              active[(i * cells + j) * cells + k] = 1
      }
    }
  }

  // Fill everything by interpolating the coarse values, then overwrite the active cells.
  const volume = new Float32Array(n * n * n)
  const wanted = new Uint8Array(n * n * n)
  const span = (c: number) => Math.max(1, fineIndex(c + 1) - fineIndex(c))
  for (let x = 0; x < cells; x++) {
    for (let y = 0; y < cells; y++) {
      for (let z = 0; z < cells; z++) {
        const isActive = active[(x * cells + y) * cells + z]
        for (let i = fineIndex(x); i <= fineIndex(x + 1); i++) {
          const fx = (i - fineIndex(x)) / span(x)
          for (let j = fineIndex(y); j <= fineIndex(y + 1); j++) {
            const fy = (j - fineIndex(y)) / span(y)
            for (let k = fineIndex(z); k <= fineIndex(z + 1); k++) {
              const at = (i * n + j) * n + k
              if (isActive) wanted[at] = 1
              const fz = (k - fineIndex(z)) / span(z)
              let value = 0
              for (let c = 0; c < 8; c++) {
                const weight = (c & 1 ? fx : 1 - fx) * ((c >> 1) & 1 ? fy : 1 - fy) * (c >> 2 ? fz : 1 - fz)
                value += weight * coarse[((x + (c & 1)) * m + y + ((c >> 1) & 1)) * m + z + (c >> 2)]
              }
              volume[at] = value
            }
          }
        }
      }
    }
  }

  let total = 0
  for (let i = 0; i < wanted.length; i++) total += wanted[i]
  const list = new Uint32Array(total)
  for (let i = 0, at = 0; i < wanted.length; i++) if (wanted[i]) list[at++] = i

  await evaluate(
    query,
    total,
    (i, out, at) => {
      const index = list[i]
      out[at] = world(Math.floor(index / (n * n)))
      out[at + 1] = world(Math.floor(index / n) % n)
      out[at + 2] = world(index % n)
    },
    (i, density) => {
      volume[list[i]] = density
    },
    onProgress,
  )
  return { volume, evaluated: total }
}

export interface Mesh {
  positions: Float32Array<ArrayBuffer>
  indices: Uint32Array<ArrayBuffer>
  colors: Float32Array<ArrayBuffer>
}

export async function extractMesh(query: Query, n: number, onProgress?: (done: number) => void): Promise<Mesh> {
  const { volume } = await densityGrid(query, n, onProgress)
  // The network's density is an exponential, so interpolate its logarithm: vertices land
  // closer to the true surface and coarse grids show far less stair-stepping.
  const level = Math.log(DENSITY_THRESHOLD)
  for (let i = 0; i < volume.length; i++) volume[i] = Math.log(Math.max(volume[i], 1e-6)) - level
  const surface: Surface = marchingCubes(volume, n)
  if (!surface.indices.length) throw new Error('The model produced no surface for this image.')
  const count = surface.positions.length / 3

  const world = new Float32Array(count * 3)
  for (let i = 0; i < world.length; i++) world[i] = -RADIUS + (2 * RADIUS * surface.positions[i]) / (n - 1)
  const colors = new Float32Array(count * 3)
  await evaluate(
    query,
    count,
    (i, out, at) => out.set(world.subarray(i * 3, i * 3 + 3), at),
    (i, _density, color, at) => colors.set(color.subarray(at, at + 3), i * 3),
  )

  // TripoSR is Z-up and looks along -X; glTF is Y-up with the front facing +Z.
  const positions = new Float32Array(count * 3)
  for (let i = 0; i < count; i++) {
    positions[i * 3] = world[i * 3 + 1]
    positions[i * 3 + 1] = world[i * 3 + 2]
    positions[i * 3 + 2] = world[i * 3]
  }
  const indices = new Uint32Array(surface.indices)
  if (signedVolume({ positions, indices }) < 0) {
    for (let i = 0; i < indices.length; i += 3) [indices[i + 1], indices[i + 2]] = [indices[i + 2], indices[i + 1]]
  }
  return { positions, indices, colors }
}
