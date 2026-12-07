/**
 * The presentation leaves every Bot Mode dialog shares: a labelled control, and
 * the frame the embedded Capabilities surface is rendered into.
 *
 * They sit below the dialogs rather than inside any one of them — the model
 * picker, the advanced editor, Edit Profile, New Bot and the routines dialogs
 * all render the same label-over-control pair, and none of them can own it
 * without the others importing a sibling surface.
 */

import type { ReactNode } from 'react'

/** New agent and Edit agent open at ONE width, and opening Advanced keeps it:
 *  the added rows must never resize the dialog sideways under the pointer.
 *  48rem gives the identity fields, the avatar picker and the embedded
 *  Capabilities surface room to breathe without stretching into a page; the
 *  viewport/UI-scale cap leaves a 2rem gutter on narrow or scaled displays.
 *  This is a plain fixed width — there is no drag-to-resize handle (the native
 *  corner grip was laggy and is gone). */
export const AGENT_DIALOG_CLASS = 'max-w-[min(48rem,calc(100vw/var(--browser-ui-scale,1)-2rem))]'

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
 *  list a sliver). Fixed height with its own scroll — no native resize handle.
 *  Scrolled into view on mount, since it opens below the dialog's identity
 *  fields. */
export function CapabilitiesFrame({ children }: { children: ReactNode }) {
  return (
    <div
      className="capabilities-frame overflow-auto rounded-[var(--portal-radius-card,0.375rem)] border border-(--ui-stroke-secondary)"
      data-slot="capabilities-frame"
      ref={revealOnMount}
      style={{
        // Bounded by the dialog's own visible scroll area (85vh minus the
        // shell's chrome), never the full viewport: at 720p or with the Webapp
        // UI scale raised, the embedded pane must not force the dialog taller.
        height: 'min(calc(var(--dialog-max-h, 85vh) - 10rem), 45rem)',
        minHeight: 360
      }}
    >
      {children}
    </div>
  )
}
