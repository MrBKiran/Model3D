// Downloads the small background-removal model the in-browser mode serves itself.
// U^2-Net "p" (Apache-2.0), 4.7 MB, from the rembg project's release assets.
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'

const url = 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx'
const sha256 = '309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8'
const target = new URL('../public/models/u2netp.onnx', import.meta.url)

const matches = (bytes) => createHash('sha256').update(bytes).digest('hex') === sha256
const existing = await readFile(target).catch(() => null)
if (existing && matches(existing)) process.exit(0)

const response = await fetch(url).catch((error) => ({ ok: false, statusText: error.message }))
if (!response.ok) {
  console.warn(`Could not download u2netp.onnx (${response.statusText}); in-browser cutout will be unavailable.`)
  process.exit(0)
}
const bytes = Buffer.from(await response.arrayBuffer())
if (!matches(bytes)) throw new Error('u2netp.onnx does not match the pinned checksum')
await mkdir(new URL('.', target), { recursive: true })
await writeFile(target, bytes)
