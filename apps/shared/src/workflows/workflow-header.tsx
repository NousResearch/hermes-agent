import { useState } from 'react'

import { useWorkflowHost } from './host'
import { type Workflow } from './model'
import { TRAY_LABEL, type TrayPanel } from './tray'

interface WorkflowHeaderProps {
  showTitle: boolean
  options: Workflow[]
  draft: Workflow | null
  saved: boolean
  dirty: boolean
  busy: boolean
  panel: TrayPanel | null
  open: (workflow: Workflow) => void
  create: () => void
  name: (name: string) => void
  save: () => void
  remove: () => void
  toggle: (panel: TrayPanel) => void
}

/** Keep workflow selection and primary actions in the canvas header. */
export function WorkflowHeader({
  showTitle,
  options,
  draft,
  saved,
  dirty,
  busy,
  panel,
  open,
  create,
  name,
  save,
  remove,
  toggle
}: WorkflowHeaderProps) {
  const { Button, Input, Select } = useWorkflowHost()
  return (
    <header className="workflows-actions workflows-header">
      <div className="workflows-actions">
        {showTitle && <h1>Workflows</h1>}
        <Select
          change={id => {
            const picked = options.find(item => item.id === id)
            if (picked) {
              open(picked)
            }
          }}
          disabled={busy}
          label="Saved workflows"
          options={options.map(item => ({ value: item.id, label: item.name }))}
          placeholder="Select workflow"
          value={saved ? (draft?.id ?? '') : ''}
        />
        <Button disabled={busy} onClick={create} type="button">
          New workflow
        </Button>
      </div>
      {draft && (
        <div className="workflows-actions">
          <Input aria-label="Workflow name" onChange={event => name(event.target.value)} value={draft.name} />
          <Button disabled={busy || (!dirty && saved)} onClick={save} tone="primary" type="button">
            Save
          </Button>
          {saved && <DeleteWorkflow busy={busy} key={draft.id} remove={remove} />}
          {(['test', 'history'] as const).map(item => (
            <Button aria-expanded={panel === item} key={item} onClick={() => toggle(item)} type="button">
              {TRAY_LABEL[item]}
            </Button>
          ))}
        </div>
      )}
    </header>
  )
}

/** Keep deletion confirmation scoped to the current saved definition. */
function DeleteWorkflow({ busy, remove }: { busy: boolean; remove: () => void }) {
  const { Button } = useWorkflowHost()
  const [confirming, setConfirming] = useState(false)
  return confirming ? (
    <>
      <Button disabled={busy} onClick={remove} tone="danger" type="button">
        Confirm deletion
      </Button>
      <Button disabled={busy} onClick={() => setConfirming(false)} type="button">
        Cancel deletion
      </Button>
    </>
  ) : (
    <Button disabled={busy} onClick={() => setConfirming(true)} type="button">
      Delete workflow
    </Button>
  )
}
