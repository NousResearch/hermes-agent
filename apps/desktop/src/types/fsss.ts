// FSSS (Fallback Server Sticky Session) types.
// Mirrors `agent/fsss.py::status()` and the PUT body of
// `/api/fallback/sticky` (`hermes_cli/web_models.py::FsssStickyConfig`).

/** The identity triple of a fallback-chain entry the sticky window is pinned to. */
export interface FsssStickyRoute {
  base_url?: string
  model: string
  provider: string
}

export interface FsssStatus {
  /** Feature opt-in (`fallback.sticky_session.enabled`). */
  enabled: boolean
  /** Consecutive primary availability failures that arm the window. */
  trigger_failures: number
  /** Hours the fallback stays primary once armed. */
  duration_hours: number
  /** True while an armed window has not expired and the feature is enabled. */
  active: boolean
  consecutive_failures: number
  /** Epoch seconds the window expires at (0 when never armed / cleared). */
  sticky_until: number
  remaining_seconds: number
  /** Epoch seconds the window was armed (null when never armed). */
  armed_at: null | number
  sticky_route: FsssStickyRoute | null
  last_failure_at: null | number
  last_success_at: null | number
  state_file: string
}

/** Partial PUT body — only the fields present are written (`model_fields_set`). */
export interface FsssConfigUpdate {
  duration_hours?: number
  enabled?: boolean
  trigger_failures?: number
}

export interface FsssSaveResponse extends FsssStatus {
  ok: boolean
}

export interface FsssDeactivateResponse extends FsssStatus {
  cleared_streak: number
  cleared_window: boolean
  ok: boolean
}