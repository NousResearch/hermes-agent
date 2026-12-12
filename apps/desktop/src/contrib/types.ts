import type { ReactNode } from 'react'

/**
 * Where a contribution came from. `'core'` is the app's own default UI;
 * anything else is a plugin/extension id (e.g. `'plugin:kanban'`). This is the
 * provenance tag that drives precedence and, later, the trust/capability gate
 * (WoW-style taint: plugin-sourced contributions can be blocked from privileged
 * actions unless granted).
 */
export type ContributionSource = 'core' | (string & {})

/**
 * Which workspace surface the window is looking at. `'sessions'` is the classic
 * session workspace; `'bots'` means Bot Mode has one exact bot selected,
 * identified by an opaque owner key. Consumers ADAPT to this — it steers where
 * the `+` routes — but it never decides whether a pane renders.
 */
export type WorkspaceMode = 'sessions' | 'bots'

/**
 * The single, uniform primitive every surface consumes. A bar renders these as
 * inline items via `<Slot>`; a dock renders them as stacked/tabbed panes via
 * `<PaneHost>`. Same shape either way -- the host decides how to present them.
 */
export interface Contribution {
  /** Stable id, unique within its area. Re-registering the same id replaces it. */
  id: string
  /** Namespaced area id this contribution targets, e.g. `'secondarySidebar'`. */
  area: string
  /** Provenance; defaults to `'core'` when omitted. */
  source?: ContributionSource
  /** Human label (pane tab / header). Optional for bar items. */
  title?: string
  /** Ascending sort key within the area; ties keep insertion order. */
  order?: number
  /** Dynamic visibility predicate. Omit for always-on.
   *  NOTE: evaluated when the area's snapshot is (re)built — i.e. on a
   *  register/remove in that area, NOT reactively. A `when()` that flips on
   *  external state won't re-resolve on its own; trigger a registry mutation
   *  (or don't rely on it flipping without one). */
  when?: () => boolean
  /** Soft disable without unregistering. `false` hides it. */
  enabled?: boolean
  /** Renders the contribution's content (UI contributions). */
  render?: () => ReactNode
  /**
   * Declarative payload for data contributions (Family B): layout presets,
   * themes, commands — anything consumed by an engine rather than rendered.
   */
  data?: unknown
}

/** `host.openWorkspace` options. */
export interface PluginWorkspaceOptions {
  /** `'per-profile'`: the workspace hosts several independently gated profiles (a group room),
   *  so the statusbar explains per-profile approvals instead of offering the active profile's mode. */
  approvalScope?: 'per-profile'
  dock?: { before?: null | string; pane: string; pos: 'bottom' | 'center' | 'left' | 'right' | 'top' }
  headerVeto?: boolean
  /** Optional sizing hint when `surface === 'tool-panel'`: `'software'` requests a wider default
   *  stage (for canvas editors, web apps, IDEs) instead of the narrow inspector width. */
  layoutHint?: 'inspector' | 'software'
  minWidth?: string
  onClose?: () => void
  /** Optional preferred CSS width for tool-panel plugin panes (overrides default tool-panel width). */
  preferredWidth?: string
  render: () => ReactNode
  /** `'tool-panel'` docks into the redesign's consolidated right-hand side panel beside Overview,
   *  Files, Terminal, and Browser (Classic keeps a main workspace tab). */
  surface?: 'tool-panel' | 'workspace'
  /** A leading icon for the pane's tab in the redesign's side panel (e.g. a Codicon), matching the
   *  built-in tools — whose hover ✕ swaps over that icon instead of covering the label. */
  tabLead?: () => ReactNode
  title?: string
  uncloseable?: boolean
}
