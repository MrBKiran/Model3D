import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react'
import { hasTransparency } from '../engine/preprocess.ts'
import { MAX_IMAGE_PIXELS, MAX_UPLOAD_BYTES, type Backend, type PresetId } from '../types.ts'

const MAX_BATCH = 5
const ACCEPT = 'image/jpeg,image/png,image/webp'

interface Item {
  key: string
  file: File
  url: string
  isolated: boolean
}

const stem = (name: string) => name.replace(/\.[^.]+$/, '') || 'Untitled model'

/** Check a file before anything is uploaded, and see whether it is already cut out. */
async function inspect(file: File): Promise<Item> {
  if (!ACCEPT.split(',').includes(file.type)) throw new Error(`${file.name}: use a JPEG, PNG or WebP image.`)
  if (file.size > MAX_UPLOAD_BYTES) throw new Error(`${file.name}: the file is over 10 MB.`)
  const bitmap = await createImageBitmap(file).catch(() => {
    throw new Error(`${file.name}: not a readable image.`)
  })
  try {
    if (bitmap.width * bitmap.height > MAX_IMAGE_PIXELS) throw new Error(`${file.name}: over 24 megapixels.`)
    const scale = Math.min(1, 256 / Math.max(bitmap.width, bitmap.height))
    const canvas = new OffscreenCanvas(Math.ceil(bitmap.width * scale), Math.ceil(bitmap.height * scale))
    const context = canvas.getContext('2d')!
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
    const isolated = hasTransparency(context.getImageData(0, 0, canvas.width, canvas.height).data)
    return { key: crypto.randomUUID(), file, url: URL.createObjectURL(file), isolated }
  } finally {
    bitmap.close()
  }
}

type Cutout = { state: 'idle' } | { state: 'working' } | { state: 'ready'; blob: Blob; url: string } | { state: 'failed'; message: string }

export default function CreatePanel({ backend, onCreated }: { backend: Backend; onCreated: (id: string) => void }) {
  const [mode, setMode] = useState<'single' | 'batch'>('single')
  const [items, setItems] = useState<Item[]>([])
  const [cutout, setCutout] = useState<Cutout>({ state: 'idle' })
  const [useOriginal, setUseOriginal] = useState(false)
  const [preset, setPreset] = useState<PresetId>('standard')
  const [errors, setErrors] = useState<string[]>([])
  const [submitting, setSubmitting] = useState(false)
  const [dragging, setDragging] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const itemsRef = useRef(items)
  itemsRef.current = items
  const lock = useRef(false) // blocks a double click before React re-renders

  const add = useCallback(
    async (files: File[]) => {
      if (!files.length) return
      const room = mode === 'single' ? 1 : MAX_BATCH - itemsRef.current.length
      const problems: string[] = []
      if (mode === 'batch' && files.length > room) problems.push(`A batch holds up to ${MAX_BATCH} photos.`)
      const accepted: Item[] = []
      for (const file of files.slice(0, Math.max(0, room))) {
        try {
          accepted.push(await inspect(file))
        } catch (error) {
          problems.push((error as Error).message)
        }
      }
      setErrors(problems)
      if (!accepted.length) return
      if (mode === 'single') {
        itemsRef.current.forEach((item) => URL.revokeObjectURL(item.url))
        setUseOriginal(false)
        setItems(accepted)
      } else setItems((current) => [...current, ...accepted].slice(0, MAX_BATCH))
    },
    [mode],
  )

  useEffect(() => {
    const paste = (event: ClipboardEvent) => {
      const files = [...(event.clipboardData?.files ?? [])].filter((f) => f.type.startsWith('image/'))
      if (files.length) {
        event.preventDefault()
        void add(files)
      }
    }
    addEventListener('paste', paste)
    return () => removeEventListener('paste', paste)
  }, [add])

  // Cut out the single photo as soon as it is chosen, so it can be checked before generating.
  const single = mode === 'single' ? items[0] : undefined
  useEffect(() => {
    if (!single || single.isolated) {
      setCutout({ state: 'idle' })
      return
    }
    let stale = false
    let url = ''
    setCutout({ state: 'working' })
    backend.cutout(single.file).then(
      (blob) => {
        if (stale) return
        url = URL.createObjectURL(blob)
        setCutout({ state: 'ready', blob, url })
      },
      (error: Error) => !stale && setCutout({ state: 'failed', message: error.message }),
    )
    return () => {
      stale = true
      if (url) URL.revokeObjectURL(url)
    }
  }, [backend, single])

  const remove = (key: string) => {
    setItems((current) => current.filter((item) => item.key !== key))
    const gone = items.find((item) => item.key === key)
    if (gone) URL.revokeObjectURL(gone.url)
  }

  const switchMode = (next: 'single' | 'batch') => {
    items.forEach((item) => URL.revokeObjectURL(item.url))
    setItems([])
    setErrors([])
    setMode(next)
  }

  const waitingForCutout = Boolean(single && !single.isolated && !useOriginal && cutout.state !== 'ready')
  const canGenerate = items.length > 0 && !submitting && !waitingForCutout

  async function generate() {
    if (!canGenerate || lock.current) return
    lock.current = true
    setSubmitting(true)
    setErrors([])
    const problems: string[] = []
    const sent = new Set<string>()
    for (const item of items) {
      // The checked cutout is sent as is, so the background is removed exactly once.
      const useCutout = mode === 'single' && !useOriginal && cutout.state === 'ready'
      try {
        const id = await backend.create({
          image: useCutout ? cutout.blob : item.file,
          name: stem(item.file.name),
          preset,
          removeBackground: mode === 'batch' && !item.isolated,
          // Stable until this request succeeds, so a retry cannot make a second job.
          requestKey: item.key,
        })
        sent.add(item.key)
        onCreated(id)
      } catch (error) {
        problems.push(`${item.file.name}: ${(error as Error).message}`)
      }
    }
    // Sent photos get a new key: pressing Generate again is then a deliberate second model.
    setItems((current) =>
      mode === 'single'
        ? current.map((item) => (sent.has(item.key) ? { ...item, key: crypto.randomUUID() } : item))
        : current.filter((item) => !sent.has(item.key)),
    )
    setErrors(problems)
    setSubmitting(false)
    lock.current = false
  }

  const drop = (event: DragEvent) => {
    event.preventDefault()
    setDragging(false)
    void add([...event.dataTransfer.files])
  }

  // A new key after sending must not restart the cutout preview.
  const preview = single && (!single.isolated && !useOriginal && cutout.state === 'ready' ? cutout.url : single.url)

  return (
    <div className="flex h-full flex-col">
      <div className="flex-1 space-y-3 overflow-y-auto p-3">
        <div role="group" aria-label="Mode" className="grid grid-cols-2 gap-1 rounded-lg bg-ink p-1 text-sm">
          {(['single', 'batch'] as const).map((value) => (
            <button
              key={value}
              type="button"
              aria-pressed={mode === value}
              onClick={() => switchMode(value)}
              className={`rounded-md px-2 py-1.5 ${mode === value ? 'bg-raised font-semibold' : 'text-muted'}`}
            >
              {value === 'single' ? 'Single image' : 'Batch'}
            </button>
          ))}
        </div>

        <p className="text-xs leading-relaxed text-muted">
          The AI estimates details it can’t see. For best results, show the whole object against a plain background.
        </p>

        <div
          onDragOver={(event) => {
            event.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={drop}
          className={`rounded-xl border-2 border-dashed ${dragging ? 'border-accent bg-raised' : 'border-line'}`}
        >
          {preview ? (
            <img src={preview} alt="Selected photo" className="checkerboard max-h-64 w-full rounded-[10px] object-contain" />
          ) : (
            <button type="button" onClick={() => input.current?.click()} className="w-full px-3 py-8 text-sm">
              <span className="block font-semibold">
                {mode === 'single' ? 'Add a photo' : `Add up to ${MAX_BATCH} photos`}
              </span>
              <span className="mt-1 block text-xs text-muted">Click, drop or paste · JPEG, PNG, WebP · 10 MB</span>
              <span className="mt-2 block text-xs text-muted">Tip: a three-quarter view works well.</span>
            </button>
          )}
        </div>
        <input
          ref={input}
          type="file"
          accept={ACCEPT}
          multiple={mode === 'batch'}
          className="hidden"
          onChange={(event) => {
            void add([...(event.target.files ?? [])])
            event.target.value = ''
          }}
        />

        {single && (
          <div className="space-y-2 text-xs">
            <div className="flex gap-2">
              <button type="button" className="rounded-md border border-line px-2 py-1" onClick={() => input.current?.click()}>
                Replace
              </button>
              <button type="button" className="rounded-md border border-line px-2 py-1" onClick={() => remove(single.key)}>
                Remove
              </button>
              {!single.isolated && (
                <button
                  type="button"
                  aria-pressed={useOriginal}
                  className="ml-auto rounded-md border border-line px-2 py-1"
                  onClick={() => setUseOriginal((value) => !value)}
                >
                  {useOriginal ? 'Use cutout' : 'Restore original'}
                </button>
              )}
            </div>
            <p aria-live="polite" className="text-muted">
              {single.isolated
                ? 'Already isolated, so no background removal is needed.'
                : useOriginal
                  ? 'The original photo will be used, background included.'
                  : cutout.state === 'working'
                    ? 'Removing the background…'
                    : cutout.state === 'ready'
                      ? 'Check that thin parts survived the cutout.'
                      : ''}
            </p>
            {!useOriginal && cutout.state === 'failed' && (
              <p role="alert" className="text-bad">
                {cutout.message} You can restore the original or upload a PNG with a transparent background.
              </p>
            )}
          </div>
        )}

        {mode === 'batch' && items.length > 0 && (
          <ul className="space-y-1">
            {items.map((item) => (
              <li key={item.key} className="flex items-center gap-2 rounded-lg bg-raised p-1.5 text-xs">
                <img src={item.url} alt="" className="checkerboard h-10 w-10 rounded object-cover" />
                <span className="min-w-0 flex-1 truncate">{item.file.name}</span>
                <button type="button" className="px-2 text-muted" onClick={() => remove(item.key)}>
                  Remove
                </button>
              </li>
            ))}
            {items.length < MAX_BATCH && (
              <li>
                <button type="button" className="text-xs text-muted underline" onClick={() => input.current?.click()}>
                  Add more
                </button>
              </li>
            )}
          </ul>
        )}

        <fieldset className="space-y-1 text-sm">
          <legend className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted">Quality</legend>
          {backend.presets.map((option) => (
            <label key={option.id} className="flex cursor-pointer items-start gap-2 rounded-lg border border-line p-2">
              <input
                type="radio"
                name="preset"
                checked={preset === option.id}
                onChange={() => setPreset(option.id)}
                className="mt-1 accent-accent"
              />
              <span>
                <span className="font-medium">{option.label}</span>
                <span className="block text-xs text-muted">{option.hint}</span>
              </span>
            </label>
          ))}
        </fieldset>

        {errors.map((message) => (
          <p key={message} role="alert" className="text-xs text-bad">
            {message}
          </p>
        ))}
        <p className="text-xs text-muted">{backend.where}</p>
      </div>

      <div className="border-t border-line p-3">
        <button
          type="button"
          disabled={!canGenerate}
          onClick={() => void generate()}
          className="w-full rounded-lg bg-accent px-3 py-2.5 font-semibold text-ink disabled:cursor-not-allowed disabled:opacity-40"
        >
          {submitting ? 'Adding…' : mode === 'batch' && items.length > 1 ? `Generate ${items.length} models` : 'Generate'}
        </button>
      </div>
    </div>
  )
}
