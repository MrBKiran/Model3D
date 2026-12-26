import { edgeTable, triTable } from 'three/examples/jsm/objects/MarchingCubes.js'

// Corner offsets and edges in the order the lookup tables expect.
const CORNERS = [
  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
]
const EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
]

export interface Surface {
  /** grid index coordinates */
  positions: Float32Array
  indices: Uint32Array
}

/**
 * Indexed marching cubes over an n*n*n volume stored as [x][y][z].
 * Values above zero are inside; triangles wind so their normals point outwards.
 */
export function marchingCubes(volume: Float32Array, n: number): Surface {
  const positions: number[] = []
  const indices: number[] = []
  const edgeVertex = new Map<number, number>()
  const strides = [n * n, n, 1]
  const values = new Float64Array(8)
  const corner = new Int32Array(8)
  const cellVertex = new Int32Array(12)

  for (let x = 0; x < n - 1; x++) {
    for (let y = 0; y < n - 1; y++) {
      for (let z = 0; z < n - 1; z++) {
        const base = (x * n + y) * n + z
        let cube = 0
        for (let c = 0; c < 8; c++) {
          const [dx, dy, dz] = CORNERS[c]
          corner[c] = base + dx * strides[0] + dy * strides[1] + dz
          values[c] = volume[corner[c]]
          if (values[c] < 0) cube |= 1 << c
        }
        const crossed = edgeTable[cube]
        if (!crossed) continue
        for (let e = 0; e < 12; e++) {
          if (!(crossed & (1 << e))) continue
          let [a, b] = EDGES[e]
          if (corner[a] > corner[b]) [a, b] = [b, a]
          const axis = CORNERS[a][0] !== CORNERS[b][0] ? 0 : CORNERS[a][1] !== CORNERS[b][1] ? 1 : 2
          const key = corner[a] * 3 + axis
          let vertex = edgeVertex.get(key)
          if (vertex === undefined) {
            const t = values[a] / (values[a] - values[b])
            const point = [x + CORNERS[a][0], y + CORNERS[a][1], z + CORNERS[a][2]]
            point[axis] += t
            vertex = positions.length / 3
            positions.push(point[0], point[1], point[2])
            edgeVertex.set(key, vertex)
          }
          cellVertex[e] = vertex
        }
        for (let t = cube * 16; triTable[t] !== -1; t += 3) {
          indices.push(cellVertex[triTable[t]], cellVertex[triTable[t + 1]], cellVertex[triTable[t + 2]])
        }
      }
    }
  }
  return { positions: Float32Array.from(positions), indices: Uint32Array.from(indices) }
}

/** Positive when triangles face outwards. */
export function signedVolume({ positions, indices }: Surface): number {
  let total = 0
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3
    const b = indices[i + 1] * 3
    const c = indices[i + 2] * 3
    total +=
      positions[a] * (positions[b + 1] * positions[c + 2] - positions[b + 2] * positions[c + 1]) -
      positions[a + 1] * (positions[b] * positions[c + 2] - positions[b + 2] * positions[c]) +
      positions[a + 2] * (positions[b] * positions[c + 1] - positions[b + 1] * positions[c])
  }
  return total / 6
}
