// Mirrors backend/model3d/images.py so both engines feed the network the same picture.

export const FOREGROUND_RATIO = 0.85
export const ALPHA_FLOOR = 12
export const NETWORK_SIZE = 512

export interface Box {
  x: number
  y: number
  width: number
  height: number
}

/** True when more than 1% of pixels are see-through: the image is already isolated. */
export function hasTransparency(rgba: Uint8ClampedArray): boolean {
  let clear = 0
  for (let i = 3; i < rgba.length; i += 4) if (rgba[i] < 250) clear++
  return clear > (rgba.length / 4) * 0.01
}

export function alphaBounds(rgba: Uint8ClampedArray, width: number, height: number): Box | null {
  let minX = width
  let minY = height
  let maxX = -1
  let maxY = -1
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (rgba[(y * width + x) * 4 + 3] > ALPHA_FLOOR) {
        if (x < minX) minX = x
        if (x > maxX) maxX = x
        if (y < minY) minY = y
        if (y > maxY) maxY = y
      }
    }
  }
  return maxX < 0 ? null : { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 }
}

export function squareSize(box: Box, isolated: boolean): number {
  const longest = Math.max(box.width, box.height)
  return isolated ? Math.max(1, Math.round(longest / FOREGROUND_RATIO)) : longest
}
