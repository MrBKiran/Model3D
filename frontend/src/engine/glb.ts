// Same file layout as backend/model3d/meshio.py: one mesh with vertex colour, self-contained.

export function vertexNormals(positions: Float32Array, indices: Uint32Array): Float32Array<ArrayBuffer> {
  const normals = new Float32Array(positions.length)
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3
    const b = indices[i + 1] * 3
    const c = indices[i + 2] * 3
    const ux = positions[b] - positions[a]
    const uy = positions[b + 1] - positions[a + 1]
    const uz = positions[b + 2] - positions[a + 2]
    const vx = positions[c] - positions[a]
    const vy = positions[c + 1] - positions[a + 1]
    const vz = positions[c + 2] - positions[a + 2]
    const nx = uy * vz - uz * vy
    const ny = uz * vx - ux * vz
    const nz = ux * vy - uy * vx
    for (const v of [a, b, c]) {
      normals[v] += nx
      normals[v + 1] += ny
      normals[v + 2] += nz
    }
  }
  for (let i = 0; i < normals.length; i += 3) {
    const length = Math.hypot(normals[i], normals[i + 1], normals[i + 2])
    if (length > 0) {
      normals[i] /= length
      normals[i + 1] /= length
      normals[i + 2] /= length
    } else normals[i + 1] = 1
  }
  return normals
}

const toLinear = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4)

/** @param colors sRGB rgb triples in 0..1; glTF stores vertex colour linearly. */
export function writeGlb(positions: Float32Array, indices: Uint32Array, colors: Float32Array): Uint8Array<ArrayBuffer> {
  const count = positions.length / 3
  if (!count || !indices.length) throw new Error('The model produced no surface for this image.')
  const linear = new Uint16Array(count * 4)
  for (let i = 0; i < count; i++) {
    for (let c = 0; c < 3; c++) {
      linear[i * 4 + c] = Math.round(toLinear(Math.min(1, Math.max(0, colors[i * 3 + c]))) * 65535)
    }
    linear[i * 4 + 3] = 65535
  }
  const min = [Infinity, Infinity, Infinity]
  const max = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < positions.length; i++) {
    min[i % 3] = Math.min(min[i % 3], positions[i])
    max[i % 3] = Math.max(max[i % 3], positions[i])
  }

  const chunks = [positions, vertexNormals(positions, indices), linear, indices]
  let offset = 0
  const bufferViews = chunks.map((chunk, i) => {
    const view = { buffer: 0, byteOffset: offset, byteLength: chunk.byteLength, target: i === 3 ? 34963 : 34962 }
    offset += chunk.byteLength
    return view
  })
  const json = {
    asset: { version: '2.0', generator: 'Model3D Studio' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, name: 'model' }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 }, indices: 3, material: 0 }] }],
    materials: [
      {
        name: 'vertex-colour',
        pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1], metallicFactor: 0, roughnessFactor: 0.85 },
      },
    ],
    buffers: [{ byteLength: offset }],
    bufferViews,
    accessors: [
      { bufferView: 0, componentType: 5126, count, type: 'VEC3', min, max },
      { bufferView: 1, componentType: 5126, count, type: 'VEC3' },
      { bufferView: 2, componentType: 5123, normalized: true, count, type: 'VEC4' },
      { bufferView: 3, componentType: 5125, count: indices.length, type: 'SCALAR' },
    ],
  }
  let header = JSON.stringify(json)
  header += ' '.repeat((4 - (header.length % 4)) % 4) // ASCII only, so length is the byte length
  const headerBytes = new TextEncoder().encode(header)

  const total = 12 + 8 + headerBytes.length + 8 + offset
  const out = new Uint8Array(total)
  const data = new DataView(out.buffer)
  data.setUint32(0, 0x46546c67, true) // "glTF"
  data.setUint32(4, 2, true)
  data.setUint32(8, total, true)
  data.setUint32(12, headerBytes.length, true)
  data.setUint32(16, 0x4e4f534a, true) // "JSON"
  out.set(headerBytes, 20)
  let at = 20 + headerBytes.length
  data.setUint32(at, offset, true)
  data.setUint32(at + 4, 0x004e4942, true) // "BIN"
  at += 8
  for (const chunk of chunks) {
    out.set(new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength), at)
    at += chunk.byteLength
  }
  return out
}
