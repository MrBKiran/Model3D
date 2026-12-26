// The step between TripoSR's two networks: look up each 3D point on three feature planes.
// Same result as torch.nn.functional.grid_sample(mode="bilinear", align_corners=False).

export const RADIUS = 0.87
export const CHANNELS = 40
export const PLANE = 64
export const FEATURES = CHANNELS * 3

// Each plane sees two of the point's coordinates: (x,y), (x,z), (y,z).
const AXES = [
  [0, 1],
  [0, 2],
  [1, 2],
]

/**
 * @param triplane [3][CHANNELS][height][width], flattened
 * @param points xyz triples in [-RADIUS, RADIUS]
 * @param out receives FEATURES values per point
 */
export function sampleTriplane(
  triplane: Float32Array,
  points: Float32Array,
  count: number,
  out: Float32Array,
  channels = CHANNELS,
  size = PLANE,
  radius = RADIUS,
): void {
  const area = size * size
  const stride = channels * 3
  out.fill(0, 0, count * stride)
  for (let plane = 0; plane < 3; plane++) {
    const [u, v] = AXES[plane]
    const planeOffset = plane * channels * area
    for (let n = 0; n < count; n++) {
      const x = ((points[n * 3 + u] / radius + 1) * size - 1) / 2
      const y = ((points[n * 3 + v] / radius + 1) * size - 1) / 2
      const x0 = Math.floor(x)
      const y0 = Math.floor(y)
      const fx = x - x0
      const fy = y - y0
      const target = n * stride + plane * channels
      // Four neighbours; any outside the plane contributes zero.
      for (let corner = 0; corner < 4; corner++) {
        const cx = x0 + (corner & 1)
        const cy = y0 + (corner >> 1)
        if (cx < 0 || cy < 0 || cx >= size || cy >= size) continue
        const weight = (corner & 1 ? fx : 1 - fx) * (corner >> 1 ? fy : 1 - fy)
        let source = planeOffset + cy * size + cx
        for (let c = 0; c < channels; c++, source += area) out[target + c] += weight * triplane[source]
      }
    }
  }
}
