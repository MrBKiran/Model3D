// A hand-built toy truck for the empty state. It is NOT a reconstruction of any photo.

import * as THREE from 'three'
import { writeGlb } from '../engine/glb.ts'
import type { Job } from '../types.ts'

export const SAMPLE_ID = 'sample'

type Part = [geometry: THREE.BufferGeometry, color: number, at: [number, number, number]]

export function sampleGlb(): Blob {
  const wheel = (radius: number, width: number) => new THREE.CylinderGeometry(radius, radius, width, 28).rotateX(Math.PI / 2)
  const box = (x: number, y: number, z: number) => new THREE.BoxGeometry(x, y, z)
  const red = 0xd9482f
  const glass = 0x6fa8c9
  const parts: Part[] = [
    [box(1.5, 0.14, 0.52), 0x33353b, [0, 0.27, 0]], // chassis
    [box(0.92, 0.46, 0.68), 0xf0b443, [-0.3, 0.57, 0]], // cargo box
    [box(0.48, 0.52, 0.66), red, [0.48, 0.6, 0]], // cab
    [box(0.03, 0.2, 0.54), glass, [0.725, 0.7, 0]], // windscreen
    [box(0.24, 0.18, 0.69), glass, [0.5, 0.71, 0]], // side windows
    [box(0.07, 0.12, 0.7), 0xc9ccd1, [0.78, 0.33, 0]], // bumper
    [box(0.03, 0.07, 0.1), 0xfff1b8, [0.73, 0.45, 0.22]],
    [box(0.03, 0.07, 0.1), 0xfff1b8, [0.73, 0.45, -0.22]],
    [box(0.05, 0.14, 0.06), 0x33353b, [0.66, 0.68, 0.41]], // mirrors
    [box(0.05, 0.14, 0.06), 0x33353b, [0.66, 0.68, -0.41]],
  ]
  for (const x of [-0.52, 0.48]) {
    for (const z of [-0.34, 0.34]) {
      parts.push([wheel(0.2, 0.14), 0x1f2024, [x, 0.2, z]])
      parts.push([wheel(0.085, 0.16), 0xc9ccd1, [x, 0.2, z]])
    }
  }

  const positions: number[] = []
  const colors: number[] = []
  const indices: number[] = []
  const color = new THREE.Color()
  for (const [geometry, hex, at] of parts) {
    geometry.translate(...at)
    const offset = positions.length / 3
    const vertices = geometry.attributes.position.array
    color.setHex(hex, THREE.LinearSRGBColorSpace) // keep the raw sRGB values; writeGlb converts
    for (let i = 0; i < vertices.length; i += 3) {
      positions.push(vertices[i], vertices[i + 1], vertices[i + 2])
      colors.push(color.r, color.g, color.b)
    }
    for (const index of geometry.index!.array) indices.push(offset + index)
    geometry.dispose()
  }
  const glb = writeGlb(Float32Array.from(positions), Uint32Array.from(indices), Float32Array.from(colors))
  return new Blob([glb], { type: 'model/gltf-binary' })
}

export const sampleJob = (thumbnailUrl: string | null): Job => ({
  id: SAMPLE_ID,
  name: 'Sample toy truck',
  state: 'ready',
  stage: 'ready',
  progress: null,
  queuePosition: null,
  error: null,
  preset: 'standard',
  presetUsed: null,
  createdAt: 0,
  vertices: null,
  triangles: null,
  thumbnailUrl,
  sample: true,
})
