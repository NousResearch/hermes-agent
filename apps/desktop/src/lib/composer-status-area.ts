import type { ReactNode } from 'react'

/**
 * COMPOSER STATUS — plugin sections in the status stack above the composer.
 *
 * Core owns the native groups (goal, todos,
 * subagents, background processes). Work a plugin runs outside the agent
 * (a detached worker, a sync, a long classification) had no place there, so it
 * ended up in the status bar, far from where the user watches progress.
 *
 * A contribution supplies an external store whose snapshot is the section
 * LABEL: an empty string hides the section (and, when nothing else is in the
 * stack, the whole card), any text shows it under the native collapsible
 * header with `icon`. `render` draws the rows; it is mounted inside the
 * contribution error boundary, so a throw degrades to an inline error.
 */

export const COMPOSER_STATUS_AREA = 'composer.status'

/** Session the stack belongs to: the runtime id and the durable (state.db) id it resolves to. */
export interface ComposerStatusProps {
  /** Runtime session id of the composer this stack belongs to (null on a fresh draft). */
  sessionId: null | string
  /** Stored (durable) session id; what a process launched in this chat sees as HERMES_SESSION_ID. */
  storedSessionId: null | string
}

/** Minimal external store (useSyncExternalStore contract), scoped per session. */
export interface ComposerStatusStore {
  /** Section label for this session; '' = nothing to show. Must be stable between changes. */
  getSnapshot: (session: ComposerStatusProps) => string
  subscribe: (onChange: () => void) => () => void
}

/** Payload of a `composer.status` contribution's `data`. */
export interface ComposerStatusContribution {
  /** Codicon name for the section header. */
  icon?: string
  /** Start collapsed (default: collapsed, like subagents and background processes). */
  defaultCollapsed?: boolean
  render: (props: ComposerStatusProps) => ReactNode
  store: ComposerStatusStore
}
