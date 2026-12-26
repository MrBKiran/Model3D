import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { FileInput } from '@astryxdesign/core/FileInput'
import { List, ListItem } from '@astryxdesign/core/List'
import { RadioList, RadioListItem } from '@astryxdesign/core/RadioList'
import { SegmentedControl, SegmentedControlItem } from '@astryxdesign/core/SegmentedControl'
import { Text } from '@astryxdesign/core/Text'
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

interface Props {
  backend: Backend
  fullAvailable?: boolean
  figureAvailable?: boolean
  onCreated: (id: string) => void
}

export default function CreatePanel({ backend, fullAvailable, figureAvailable, onCreated }: Props) {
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

  const addLabel = mode === 'single' ? 'Add a photo' : `Add up to ${MAX_BATCH} photos`

  return (
    <div className="flex h-full flex-col">
      <div className="flex-1 space-y-3 overflow-y-auto p-3">
        <SegmentedControl
          label="Mode"
          value={mode}
          onChange={(value) => switchMode(value as 'single' | 'batch')}
          layout="fill"
        >
          <SegmentedControlItem value="single" label="Single image" />
          <SegmentedControlItem value="batch" label="Batch" />
        </SegmentedControl>

        <Text as="p" display="block" type="supporting" color="secondary">
          The AI estimates details it can’t see. For best results, show the whole object against a plain background.
        </Text>

        {preview ? (
          <div
            onDragOver={(event) => {
              event.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={drop}
            className={`rounded-lg border-2 border-dashed ${dragging ? 'border-accent bg-muted' : 'border-border-strong'}`}
          >
            <img src={preview} alt="Selected photo" className="checkerboard max-h-64 w-full rounded-md object-contain" />
          </div>
        ) : (
          <>
            {/* Controlled and always empty: the chosen photos are checked and held by this panel. */}
            <FileInput
              key={mode}
              mode="dropzone"
              label={addLabel}
              isLabelHidden
              placeholder={addLabel}
              accept={ACCEPT}
              isMultiple={mode === 'batch'}
              value={null}
              onChange={(files) => void add(files ? [files].flat() : [])}
            />
            <Text as="p" display="block" type="supporting" color="secondary">
              Click, drop or paste · JPEG, PNG, WebP · 10 MB. Tip: a three-quarter view works well.
            </Text>
          </>
        )}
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
          <div className="space-y-2">
            <div className="flex flex-wrap gap-2">
              <Button size="sm" label="Replace" onClick={() => input.current?.click()} />
              <Button size="sm" label="Remove" onClick={() => remove(single.key)} />
              {!single.isolated && (
                <Button
                  size="sm"
                  label={useOriginal ? 'Use cutout' : 'Restore original'}
                  aria-pressed={useOriginal}
                  onClick={() => setUseOriginal((value) => !value)}
                />
              )}
            </div>
            <p aria-live="polite">
              <Text type="supporting" color="secondary">
                {single.isolated
                  ? 'Already isolated, so no background removal is needed.'
                  : useOriginal
                    ? 'The original photo will be used, background included.'
                    : cutout.state === 'working'
                      ? 'Removing the background…'
                      : cutout.state === 'ready'
                        ? 'Check that thin parts survived the cutout.'
                        : ''}
              </Text>
            </p>
            {!useOriginal && cutout.state === 'failed' && (
              <Banner
                status="error"
                title={`${cutout.message} You can restore the original or upload a PNG with a transparent background.`}
              />
            )}
          </div>
        )}

        {mode === 'batch' && items.length > 0 && (
          <>
            <List density="compact">
              {items.map((item) => (
                <ListItem
                  key={item.key}
                  label={item.file.name}
                  startContent={<img src={item.url} alt="" className="checkerboard h-10 w-10 rounded-sm object-cover" />}
                  endContent={<Button size="sm" variant="ghost" label="Remove" onClick={() => remove(item.key)} />}
                />
              ))}
            </List>
            {items.length < MAX_BATCH && (
              <Button size="sm" variant="ghost" label="Add more" onClick={() => input.current?.click()} />
            )}
          </>
        )}

        <RadioList label="Quality" value={preset} onChange={(value: string) => setPreset(value as PresetId)}>
          {backend.presets
            .filter((option) => (option.id !== 'full' || fullAvailable) && (option.id !== 'figure' || figureAvailable))
            .map((option) => (
            <RadioListItem key={option.id} value={option.id} label={option.label} description={option.hint} />
          ))}
        </RadioList>

        {errors.map((message) => (
          <Banner key={message} status="error" title={message} />
        ))}
        <Text as="p" display="block" type="supporting" color="secondary">
          {backend.where}
        </Text>
      </div>

      <div className="border-t border-border p-3">
        <Button
          variant="primary"
          size="lg"
          width="100%"
          label={submitting ? 'Adding…' : mode === 'batch' && items.length > 1 ? `Generate ${items.length} models` : 'Generate'}
          isDisabled={!canGenerate}
          isLoading={submitting}
          onClick={() => void generate()}
        />
      </div>
    </div>
  )
}
