import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import type { Mesh } from 'three'
import { describe, expect, it } from 'vitest'
import { writeGlb } from './glb.ts'
import { marchingCubes, signedVolume } from './marchingCubes.ts'
import { extractMesh, type Query } from './mesh.ts'
import { alphaBounds, hasTransparency, squareSize } from './preprocess.ts'
import { RADIUS, sampleTriplane } from './triplane.ts'

/** A fake decoder: a solid ball of radius 0.4 centred at x = 0.2, coloured by position. */
function ball(counter = { points: 0 }): Query {
  return async (points, count) => {
    counter.points += count
    const density = new Float32Array(count)
    const color = new Float32Array(count * 3)
    for (let i = 0; i < count; i++) {
      const [x, y, z] = points.subarray(i * 3, i * 3 + 3)
      density[i] = 25 * Math.exp((0.4 - Math.hypot(x - 0.2, y, z)) * 20)
      color.set([0.5, 0.25, 1], i * 3)
    }
    return { density, color }
  }
}

describe('sampleTriplane', () => {
  // 2x2 planes, one channel: values 1..4, 5..8, 9..12, stored [plane][channel][y][x].
  const planes = Float32Array.from({ length: 12 }, (_, i) => i + 1)
  const sample = (x: number, y: number, z: number) => {
    const out = new Float32Array(3)
    sampleTriplane(planes, Float32Array.from([x, y, z]), 1, out, 1, 2, 1)
    return [...out]
  }

  it('averages the four texels at the centre', () => {
    expect(sample(0, 0, 0)).toEqual([2.5, 6.5, 10.5])
  })

  it('takes (x,y), (x,z) and (y,z) with x running along the width', () => {
    // Texel centres sit at -0.5 and 0.5 when align_corners is false.
    expect(sample(0.5, -0.5, 0.5)).toEqual([2, 8, 11])
  })

  it('pads with zero outside the plane, like grid_sample', () => {
    expect(sample(1, -0.5, -0.5)[0]).toBeCloseTo(1) // half of texel 2, half of nothing
  })
})

describe('marching cubes', () => {
  it('builds a closed, outward-facing sphere', () => {
    const n = 40
    const volume = new Float32Array(n ** 3)
    for (let x = 0; x < n; x++)
      for (let y = 0; y < n; y++)
        for (let z = 0; z < n; z++) volume[(x * n + y) * n + z] = 12 - Math.hypot(x - 19.5, y - 19.5, z - 19.5)
    const surface = marchingCubes(volume, n)
    expect(signedVolume(surface)).toBeCloseTo((4 / 3) * Math.PI * 12 ** 3, -2)

    const edges = new Map<string, number>()
    for (let i = 0; i < surface.indices.length; i += 3)
      for (let e = 0; e < 3; e++) {
        const pair = [surface.indices[i + e], surface.indices[i + ((e + 1) % 3)]].sort((a, b) => a - b).join()
        edges.set(pair, (edges.get(pair) ?? 0) + 1)
      }
    expect([...edges.values()].every((uses) => uses === 2)).toBe(true)
  })
})

describe('extractMesh', () => {
  it('finds the surface without querying the whole grid, and reorients it for glTF', async () => {
    const counter = { points: 0 }
    const n = 96
    const mesh = await extractMesh(ball(counter), n)
    expect(counter.points).toBeLessThan(n ** 3 * 0.4)

    // Model space (x, y, z) becomes glTF (y, z, x): the offset in x ends up in z.
    const centre = [0, 0, 0]
    const count = mesh.positions.length / 3
    for (let i = 0; i < count; i++) for (let c = 0; c < 3; c++) centre[c] += mesh.positions[i * 3 + c] / count
    expect(centre[0]).toBeCloseTo(0, 2)
    expect(centre[2]).toBeCloseTo(0.2, 2)
    expect(signedVolume(mesh)).toBeCloseTo((4 / 3) * Math.PI * 0.4 ** 3, 2)
    expect(Math.max(...mesh.positions.map(Math.abs))).toBeLessThan(RADIUS)
    expect([...mesh.colors.subarray(0, 3)]).toEqual([0.5, 0.25, 1])
  })
})

describe('writeGlb', () => {
  it('writes a file GLTFLoader can read, with linear vertex colour', async () => {
    const positions = Float32Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0])
    const glb = writeGlb(positions, Uint32Array.from([0, 1, 2]), new Float32Array(9).fill(0.5))
    const gltf = await new GLTFLoader().parseAsync(glb.buffer, '')
    let mesh: Mesh | undefined
    gltf.scene.traverse((child) => {
      if ((child as Mesh).isMesh) mesh = child as Mesh
    })
    expect(mesh!.geometry.index!.count).toBe(3)
    expect(mesh!.geometry.attributes.normal.getZ(0)).toBeCloseTo(1)
    expect(mesh!.geometry.attributes.color.getX(0)).toBeCloseTo(0.214, 3)
  })

  it('refuses an empty mesh', () => {
    expect(() => writeGlb(new Float32Array(), new Uint32Array(), new Float32Array())).toThrow(/no surface/)
  })
})

describe('framing', () => {
  it('finds the subject and leaves a 15% margin when it was cut out', () => {
    const rgba = new Uint8ClampedArray(10 * 10 * 4)
    for (let y = 2; y < 7; y++) for (let x = 1; x < 9; x++) rgba[(y * 10 + x) * 4 + 3] = 255
    expect(hasTransparency(rgba)).toBe(true)
    const box = alphaBounds(rgba, 10, 10)!
    expect(box).toEqual({ x: 1, y: 2, width: 8, height: 5 })
    expect(squareSize(box, true)).toBe(9)
    expect(squareSize(box, false)).toBe(8)
    expect(alphaBounds(new Uint8ClampedArray(16), 2, 2)).toBeNull()
  })
})
