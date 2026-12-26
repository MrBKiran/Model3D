import { Button } from '@astryxdesign/core/Button'
import { Card } from '@astryxdesign/core/Card'
import { EmptyState } from '@astryxdesign/core/EmptyState'
import { Item } from '@astryxdesign/core/Item'
import { StatusDot } from '@astryxdesign/core/StatusDot'
import { Text } from '@astryxdesign/core/Text'
import { TextInput } from '@astryxdesign/core/TextInput'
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

const STATE_VARIANT = { queued: 'warning', running: 'warning', ready: 'success', failed: 'error' } as const

function RenameForm({ name, onSave, onCancel }: { name: string; onSave: (name: string) => void; onCancel: () => void }) {
  const [draft, setDraft] = useState(name)
  return (
    <form
      className="mt-2 flex gap-1"
      onSubmit={(event) => {
        event.preventDefault()
        onSave(draft)
      }}
    >
      <div className="min-w-0 flex-1">
        <TextInput
          label="Model name"
          isLabelHidden
          size="sm"
          width="100%"
          value={draft}
          onChange={(value) => setDraft(value.slice(0, 80))}
          hasAutoFocus
          onKeyDown={(event) => event.key === 'Escape' && onCancel()}
        />
      </div>
      <Button size="sm" type="submit" label="Save" />
    </form>
  )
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
  return (
    <div className="flex h-full flex-col">
      <div className="p-3 pb-2">
        <TextInput
          type="search"
          label="Search models"
          isLabelHidden
          placeholder="Search models"
          startIcon="search"
          width="100%"
          value={props.search}
          onChange={props.onSearch}
          hasClear
        />
      </div>
      <ul className="flex-1 space-y-2 overflow-y-auto px-3 pb-3">
        {props.jobs.length === 0 && (
          <li>
            <EmptyState isCompact title="No models match." />
          </li>
        )}
        {props.jobs.map((job) => (
          <li key={job.id}>
            <Card padding={1} className={job.id === props.selectedId ? 'border-accent' : undefined}>
              <Item
                onClick={() => props.onSelect(job.id)}
                isSelected={job.id === props.selectedId}
                startContent={
                  job.thumbnailUrl ? (
                    <img src={job.thumbnailUrl} alt="" className="h-14 w-14 rounded-md bg-neutral object-contain" />
                  ) : (
                    <span aria-hidden className="block h-14 w-14 rounded-md bg-neutral" />
                  )
                }
                label={job.name}
                description={
                  <span className="block">
                    <span className="flex items-center gap-1.5">
                      {!job.sample && <StatusDot variant={STATE_VARIANT[job.state]} label={job.state} aria-hidden />}
                      <Text type="supporting" color="secondary">
                        {job.sample ? 'Sample · not made from a photo' : stateText(job)}
                      </Text>
                    </span>
                    {!job.sample && (
                      <Text type="supporting" color="secondary" display="block">
                        <time>{new Date(job.createdAt).toLocaleString()}</time>
                      </Text>
                    )}
                  </span>
                }
              />
              <div className="px-1 pt-1 pb-1">
                {job.error && (
                  <p className="mb-1 px-1">
                    <Text type="supporting" color="inherit">
                      <span className="text-error">{job.error}</span>
                    </Text>
                  </p>
                )}
                {editing === job.id ? (
                  <RenameForm
                    name={job.name}
                    onCancel={() => setEditing(null)}
                    onSave={(name) => {
                      props.onRename(job.id, name)
                      setEditing(null)
                    }}
                  />
                ) : (
                  <div className="flex flex-wrap gap-1">
                    {!job.sample && <Button size="sm" label="Rename" onClick={() => setEditing(job.id)} />}
                    {job.state === 'ready' && (
                      <Button size="sm" label="Download" onClick={() => props.onDownload(job)} />
                    )}
                    <Button
                      size="sm"
                      className="ml-auto"
                      label={job.sample ? 'Hide' : job.state === 'queued' ? 'Cancel' : 'Delete'}
                      onClick={() => props.onDelete(job)}
                    />
                  </div>
                )}
              </div>
            </Card>
          </li>
        ))}
      </ul>
    </div>
  )
}
