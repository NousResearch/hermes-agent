import { type ReactNode, useRef, useState } from 'react'

import { useWorkflowHost } from './host'

interface ExpandableEditorProps {
  label: string
  title: string
  controls: ReactNode
  action?: ReactNode
  children: ReactNode
  footer?: ReactNode
}

/** Expand the current editor without replacing its buffer or undo history. */
export function ExpandableEditor({ label, title, controls, action, children, footer }: ExpandableEditorProps) {
  const { Button } = useWorkflowHost()
  const dialog = useRef<HTMLDialogElement>(null)
  const toggle = useRef<HTMLButtonElement>(null)
  const [expanded, setExpanded] = useState(false)
  const expandLabel = `Full-screen ${label.toLowerCase()}`

  /** Move the same editor into or out of the browser's modal layer. */
  function setFullScreen(next: boolean) {
    const panel = dialog.current
    if (!panel) {
      return
    }
    panel.close()
    if (next) {
      panel.showModal()
    } else {
      panel.show()
    }
    setExpanded(next)
    toggle.current?.focus()
  }

  return (
    <dialog
      aria-label={label}
      className="workflows-expandable-editor"
      onCancel={event => {
        event.preventDefault()
        setFullScreen(false)
      }}
      onKeyDown={event => {
        if (expanded && event.key === 'Escape') {
          event.stopPropagation()
        }
      }}
      open
      ref={dialog}
    >
      <div className="workflows-actions workflows-editor-toolbar">
        {expanded ? <h2>{title}</h2> : controls}
        {action}
        <Button
          aria-label={expanded ? `Exit ${expandLabel.toLowerCase()}` : expandLabel}
          onClick={() => setFullScreen(!expanded)}
          ref={toggle}
          type="button"
        >
          {expanded ? 'Exit full screen' : 'Full screen'}
        </Button>
      </div>
      <div className="workflows-code">{children}</div>
      {footer}
    </dialog>
  )
}
