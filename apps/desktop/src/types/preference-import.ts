/** How the server classified one pasted line (`agent/preference_import.py::Kind`). */
export type PreferenceImportKind = 'action' | 'conflict' | 'duplicate' | 'new' | 'refused'

export interface PreferenceImportCandidate {
  text: string
  kind: PreferenceImportKind
  /** Saved, pending or pasted fact this line matches or conflicts with. */
  existing: null | string
  reason: '' | 'in_paste' | 'pending' | 'too_long' | 'unsafe'
  selected: boolean
  /** At most one fact per group. Absent on older servers. */
  group?: null | string
}

export interface PreferenceImportUsage {
  used: number
  limit: number
}

/** `POST /api/memory/import/preview` — nothing is written. */
export interface PreferenceImportPreviewResponse {
  candidates: PreferenceImportCandidate[]
  usage: PreferenceImportUsage
  user_profile_enabled: boolean
  /** Names this preview; the save echoes it. Backends without it predate the import. */
  preview_token: string
}

export type PreferenceImportResolution = 'add' | 'replace'

/** `POST /api/memory/import/apply` — the selection, re-checked and written (or staged) as one batch. */
export interface PreferenceImportApplyResponse {
  ok: boolean
  added: number
  replaced: number
  skipped: { duplicate: string[]; refused: string[] }
  staged: boolean
  pending_id?: string
  /** The actual queued lines, excluding skipped picks. */
  staged_facts?: string[]
  error?: string
  usage: PreferenceImportUsage
}
