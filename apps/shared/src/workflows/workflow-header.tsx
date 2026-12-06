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
export function WorkflowHeader({ showTitle, options, draft, saved, dirty, busy, panel, open,
  create, name, save, remove, toggle }: WorkflowHeaderProps) {
  const { Button, Input, Select } = useWorkflowHost()
  return <header className="workflows-actions workflows-header">
    <div className="workflows-actions">
      {showTitle && <h1>Workflows</h1>}
      <Select label="Saved workflows" disabled={busy} value={saved ? draft?.id ?? '' : ''} placeholder="Select workflow"
        options={options.map(item => ({ value: item.id, label: item.name }))} change={id => {
          const picked = options.find(item => item.id === id)
          if (picked) open(picked)
        }} />
      <Button type="button" disabled={busy} onClick={create}>New workflow</Button>
    </div>
    {draft && <div className="workflows-actions">
      <Input aria-label="Workflow name" value={draft.name} onChange={event => name(event.target.value)} />
      <Button tone="primary" type="button" disabled={busy || (!dirty && saved)} onClick={save}>Save</Button>
      {saved && <DeleteWorkflow key={draft.id} busy={busy} remove={remove} />}
      {(['test', 'history'] as const).map(item => <Button key={item} type="button"
        aria-expanded={panel === item} onClick={() => toggle(item)}>{TRAY_LABEL[item]}</Button>)}
    </div>}
  </header>
}

/** Keep deletion confirmation scoped to the current saved definition. */
function DeleteWorkflow({ busy, remove }: { busy: boolean; remove: () => void }) {
  const { Button } = useWorkflowHost()
  const [confirming, setConfirming] = useState(false)
  return confirming ? <>
    <Button tone="danger" type="button" disabled={busy} onClick={remove}>Confirm deletion</Button>
    <Button type="button" disabled={busy} onClick={() => setConfirming(false)}>Cancel deletion</Button>
  </> : <Button type="button" disabled={busy} onClick={() => setConfirming(true)}>Delete workflow</Button>
}
