import './status-stack.css'

import { type ReactNode, useEffect, useState } from 'react'

import { DisclosureCaret } from '@/components/ui/disclosure-caret'

interface StatusSectionProps {
  /** Optional right-aligned actions (text links / micro buttons). Pass
   *  `Button` with `size="micro"` + `variant="text"` or `"link"`. */
  accessory?: ReactNode
  children: ReactNode
  /** Right-aligned actions revealed on header hover/focus-within, only while collapsed. They sit
   *  outside the toggle, and their own handlers should still `stopPropagation`. */
  collapsedActions?: ReactNode
  /** Inline one-line preview after the label, faded in on header hover/focus-within, only while
   *  collapsed. Rendered inside the toggle, so clicking it expands the section. */
  collapsedHint?: ReactNode
  /** Optional inline status next to the label (running spinner, etc). */
  collapsedIndicator?: ReactNode
  defaultCollapsed?: boolean
  /** Opens the section and keeps it open while true (content that must stay on screen, e.g. a row
   *  being edited in place). The section stays open once it is released. */
  forceOpen?: boolean
  /** Compact live content stays visible while the full roster is collapsed. */
  preview?: ReactNode
  /** Optional glyph between the caret and the label (e.g. a `Codicon`). */
  icon?: ReactNode
  label: ReactNode
}

/**
 * One collapsible group inside the composer status stack. Pure chrome — header
 * (caret + label) + body — styled to match the queue exactly so every status
 * (queue, subagents, background) reads as one piece. The stack supplies the
 * outer card and the dividers between groups; this owns only its own collapse.
 */
export function StatusSection({
  accessory,
  children,
  collapsedActions,
  collapsedHint,
  collapsedIndicator,
  defaultCollapsed = true,
  forceOpen = false,
  icon,
  label,
  preview
}: StatusSectionProps) {
  const [storedCollapsed, setCollapsed] = useState(defaultCollapsed)
  const collapsed = storedCollapsed && !forceOpen

  useEffect(() => {
    if (forceOpen) {
      setCollapsed(false)
    }
  }, [forceOpen])

  const hint = collapsed ? collapsedHint : undefined
  const actions = collapsed ? collapsedActions : undefined

  return (
    <div data-slot="status-section">
      <div className="status-section-header flex items-center gap-1 pr-1">
        <button
          aria-expanded={!collapsed}
          className="status-section-trigger flex min-w-0 flex-1 items-center gap-1.5 px-2 py-1 text-left text-xs font-normal text-muted-foreground/92 transition-colors hover:text-foreground/90"
          onClick={() => setCollapsed(open => !open)}
          type="button"
        >
          <DisclosureCaret className="shrink-0" open={!collapsed} size="1em" />
          {icon && <span className="status-section-icon flex shrink-0 items-center">{icon}</span>}
          <span className={hint ? 'shrink-0' : 'min-w-0 truncate'}>{label}</span>
          {hint && (
            <span
              aria-hidden
              className="status-section-collapsed-hint min-w-0 flex-1 truncate text-muted-foreground/60"
              data-slot="status-section-collapsed-hint"
            >
              {'— '}
              {hint}
            </span>
          )}
          {collapsedIndicator && <span className="flex shrink-0 items-center">{collapsedIndicator}</span>}
        </button>
        {actions && (
          <div
            className="status-section-collapsed-actions flex h-6 shrink-0 items-center gap-0.5"
            data-slot="status-section-collapsed-actions"
          >
            {actions}
          </div>
        )}
        {accessory && <div className="flex shrink-0 items-center gap-1">{accessory}</div>}
      </div>
      {(!collapsed || preview) && <div className="status-section-body">{collapsed ? preview : children}</div>}
    </div>
  )
}
