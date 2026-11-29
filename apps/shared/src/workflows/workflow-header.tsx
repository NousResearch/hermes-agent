import { useState } from 'react'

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
  return <header className="workflows-actions workflows-header">
    <div className="workflows-actions">
      {showTitle && <h1>Workflows</h1>}
      <select aria-label="Saved workflows" disabled={busy} value={saved ? draft?.id : ''}
        onChange={event => {
          const picked = options.find(item => item.id === event.target.value)
          if (picked) open(picked)
        }}>
        <option value="" disabled>Select workflow</option>
        {options.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select>
      <button type="button" disabled={busy} onClick={create}>New workflow</button>
    </div>
    {draft && <div className="workflows-actions">
      <input aria-label="Workflow name" value={draft.name} onChange={event => name(event.target.value)} />
      <button className="workflows-primary" type="button" disabled={busy || (!dirty && saved)} onClick={save}>Save</button>
      {saved && <DeleteWorkflow key={draft.id} busy={busy} remove={remove} />}
      {(['test', 'history'] as const).map(item => <button key={item} type="button"
        aria-expanded={panel === item} onClick={() => toggle(item)}>{TRAY_LABEL[item]}</button>)}
    </div>}
  </header>
}

/** Keep deletion confirmation scoped to the current saved definition. */
function DeleteWorkflow({ busy, remove }: { busy: boolean; remove: () => void }) {
  const [confirming, setConfirming] = useState(false)
  return confirming ? <>
    <button className="workflows-danger" type="button" disabled={busy} onClick={remove}>Confirm deletion</button>
    <button type="button" disabled={busy} onClick={() => setConfirming(false)}>Cancel deletion</button>
  </> : <button type="button" disabled={busy} onClick={() => setConfirming(true)}>Delete workflow</button>
}
