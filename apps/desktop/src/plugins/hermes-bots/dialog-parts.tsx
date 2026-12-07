/**
 * The presentation leaves every Bot Mode dialog shares: a labelled control, and
 * the frame the embedded Capabilities surface is rendered into.
 *
 * They sit below the dialogs rather than inside any one of them — the model
 * picker, the advanced editor, Edit Profile, New Bot and the routines dialogs
 * all render the same label-over-control pair, and none of them can own it
 * without the others importing a sibling surface.
 */

import type { CSSProperties, ReactNode } from 'react'

/** New agent and Edit agent open at ONE width, and opening Advanced keeps it:
 *  the disclosure used to swap in a 95vw cap, so the dialog jumped to nearly
 *  the whole window. Advanced still gets the native resize handle, starting
 *  at the same width, for whoever wants more room. */
const AGENT_DIALOG_WIDTH = '28rem'

export const AGENT_DIALOG_CLASS = 'max-w-md'

const ADVANCED_DIALOG_STYLE: CSSProperties = {
  // overflow:auto is what lets CSS resize engage; the caps keep it on screen.
  resize: 'both',
  overflow: 'auto',
  width: AGENT_DIALOG_WIDTH,
  minWidth: 420,
  minHeight: 360,
  maxWidth: '95vw',
  maxHeight: '90vh'
}

export function agentDialogStyle(advanced: boolean): CSSProperties | undefined {
  return advanced ? ADVANCED_DIALOG_STYLE : undefined
}

/** A one-line explanation under a dialog field. */
export function FieldHint({ children }: { children: ReactNode }) {
  return <div className="text-sm leading-5 text-(--ui-text-tertiary)">{children}</div>
}

export function labeled(label: ReactNode, control: ReactNode) {
  return (
    <div className="grid gap-1.5">
      <label className="text-sm font-medium text-(--ui-text-secondary)">{label}</label>
      {control}
    </div>
  )
}

// Module-level so the ref callback is stable and fires on mount only.
const revealOnMount = (el: HTMLDivElement | null) => el?.scrollIntoView?.({ block: 'nearest' })

/** The embedded Capabilities viewport: tall enough for the installed list AND
 *  the Skills Hub picker stacked under it (a fixed few hundred pixels left the
 *  list a sliver), with the native vertical resize handle. Scrolled into view
 *  on mount, since it opens below the dialog's identity fields. */
export function ResizableFrame({ children }: { children: ReactNode }) {
  return (
    <div
      className="resize-y overflow-auto rounded-md border border-(--ui-stroke-secondary)"
      ref={revealOnMount}
      style={{
        height: 'min(85vh, 960px)',
        minHeight: 360
      }}
    >
      {children}
    </div>
  )
}
