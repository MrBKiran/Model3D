import { useState } from 'react'
import { STAGE_LABELS, type Job } from '../types.ts'

export function stateText(job: Job): string {
  if (job.state === 'queued') return job.queuePosition ? `Queued · #${job.queuePosition}` : 'Queued'
  if (job.state === 'running') {
    const label = STAGE_LABELS[job.stage] ?? job.stage
    return job.progress === null ? label : `${label} ${Math.round(job.progress * 100)}%`
  }
  return job.state === 'ready' ? 'Ready' : 'Failed'
}

interface Props {
  jobs: Job[]
  selectedId: string | null
  search: string
  onSearch: (value: string) => void
  onSelect: (id: string) => void
  onRename: (id: string, name: string) => void
  onDownload: (job: Job) => void
  onDelete: (job: Job) => void
}

export default function Library(props: Props) {
  const [editing, setEditing] = useState<string | null>(null)
  const action = 'rounded border border-line px-1.5 py-0.5 text-xs'
  return (
    <div className="flex h-full flex-col">
      <div className="p-3 pb-2">
        <input
          type="search"
          value={props.search}
          onChange={(event) => props.onSearch(event.target.value)}
          placeholder="Search models"
          aria-label="Search models"
          className="w-full rounded-lg border border-line bg-ink px-2 py-1.5 text-sm"
        />
      </div>
      <ul className="flex-1 space-y-2 overflow-y-auto px-3 pb-3">
        {props.jobs.length === 0 && <li className="text-sm text-muted">No models match.</li>}
        {props.jobs.map((job) => (
          <li
            key={job.id}
            className={`rounded-xl border p-2 ${job.id === props.selectedId ? 'border-accent bg-raised' : 'border-line'}`}
          >
            <button type="button" onClick={() => props.onSelect(job.id)} className="flex w-full gap-2 text-left">
              {job.thumbnailUrl ? (
                <img src={job.thumbnailUrl} alt="" className="h-14 w-14 shrink-0 rounded-lg bg-ink object-contain" />
              ) : (
                <span aria-hidden className="h-14 w-14 shrink-0 rounded-lg bg-ink" />
              )}
              <span className="min-w-0">
                <span className="block truncate text-sm font-medium">{job.name}</span>
                <span
                  className={`block text-xs ${job.state === 'failed' ? 'text-bad' : job.state === 'ready' ? 'text-muted' : 'text-warn'}`}
                >
                  {job.sample ? 'Sample · not made from a photo' : stateText(job)}
                </span>
                {!job.sample && (
                  <time className="block text-xs text-muted">{new Date(job.createdAt).toLocaleString()}</time>
                )}
              </span>
            </button>
            {job.error && <p className="mt-1 text-xs text-bad">{job.error}</p>}
            {editing === job.id ? (
              <form
                className="mt-2 flex gap-1"
                onSubmit={(event) => {
                  event.preventDefault()
                  props.onRename(job.id, new FormData(event.currentTarget).get('name') as string)
                  setEditing(null)
                }}
              >
                <input
                  name="name"
                  defaultValue={job.name}
                  maxLength={80}
                  autoFocus
                  aria-label="Model name"
                  onKeyDown={(event) => event.key === 'Escape' && setEditing(null)}
                  className="min-w-0 flex-1 rounded border border-line bg-ink px-1.5 text-xs"
                />
                <button className={action}>Save</button>
              </form>
            ) : (
              <div className="mt-2 flex gap-1">
                {!job.sample && (
                  <button type="button" className={action} onClick={() => setEditing(job.id)}>
                    Rename
                  </button>
                )}
                {job.state === 'ready' && (
                  <button type="button" className={action} onClick={() => props.onDownload(job)}>
                    Download
                  </button>
                )}
                <button type="button" className={`${action} ml-auto`} onClick={() => props.onDelete(job)}>
                  {job.sample ? 'Hide' : job.state === 'queued' ? 'Cancel' : 'Delete'}
                </button>
              </div>
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}
