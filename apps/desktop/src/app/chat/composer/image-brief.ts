import { hermesApi } from '@/api/client'

/**
 * Draft-only image brief (`/image brief` in the classic CLI): the user's
 * intended shape, text to keep verbatim, an optional reference and a design
 * starter, kept per profile by the backend (`/api/image-brief`,
 * `agent/image_brief.py`).
 *
 * Nothing here ever generates an image or sends a turn: every call only reads
 * or edits the saved draft. The backend resolves the intent against the
 * ACTIVE image backend's shape table and reports any conversion. Confirming
 * pins exactly what the user was shown (brief + resolved target): the backend
 * answers 409 `stale` with its current state when either moved meanwhile, and
 * the image tool refuses to render while a confirmed brief no longer matches.
 */
export const IMAGE_BRIEF_PATH = '/api/image-brief'

export const IMAGE_BRIEF_SHAPES = ['landscape', 'square', 'portrait'] as const
export const IMAGE_BRIEF_STARTERS = ['poster', 'social-post', 'infographic', 'product-shot', 'banner'] as const

export type ImageBriefStatus = 'confirmed' | 'draft' | 'needs_reconfirm'

export interface ImageBriefTarget {
  model: string
  provider: string
  provider_id?: string
  shape: string
  size: string
}

/** Wire field names, as `PATCH /api/image-brief` takes them. */
export interface ImageBriefDraft {
  preserve_text: string
  reference: string
  shape: string
  starter: string
}

export interface ImageBriefState {
  backend: { model: string; provider: string; shapes: Record<string, string> }
  brief: ImageBriefDraft
  confirmed: ImageBriefTarget | null
  converted: boolean
  exists: boolean
  intent: string
  shapes: readonly string[]
  starters: readonly string[]
  status: ImageBriefStatus
  target: ImageBriefTarget
}

export const EMPTY_DRAFT: ImageBriefDraft = { preserve_text: '', reference: '', shape: '', starter: '' }

const DRAFT_KEYS = Object.keys(EMPTY_DRAFT) as (keyof ImageBriefDraft)[]
const TARGET_KEYS = ['provider_id', 'model', 'shape', 'size'] as const
const STATUSES: readonly ImageBriefStatus[] = ['confirmed', 'draft', 'needs_reconfirm']

const str = (v: unknown) => (typeof v === 'string' ? v : '')

const record = (v: unknown): Record<string, unknown> =>
  v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {}

const strings = (v: unknown, fallback: readonly string[]) =>
  Array.isArray(v) && v.length > 0 && v.every(x => typeof x === 'string') ? (v as string[]) : fallback

function target(v: unknown): ImageBriefTarget {
  const t = record(v)

  return {
    model: str(t.model),
    provider: str(t.provider),
    ...(str(t.provider_id) ? { provider_id: str(t.provider_id) } : {}),
    shape: str(t.shape),
    size: str(t.size)
  }
}

/** Tolerant read of the backend's state payload: unknown fields are ignored, missing ones default. */
export function normalizeImageBrief(raw: unknown): ImageBriefState {
  const root = record(raw)
  const brief = record(root.brief)
  const plan = record(root.plan)
  const backend = record(root.backend)
  const choices = record(root.choices)
  const status = str(plan.status) as ImageBriefStatus

  return {
    backend: {
      model: str(backend.model),
      provider: str(backend.provider),
      shapes: Object.fromEntries(Object.entries(record(backend.shapes)).map(([k, v]) => [k, str(v)]))
    },
    brief: Object.fromEntries(DRAFT_KEYS.map(k => [k, str(brief[k])])) as unknown as ImageBriefDraft,
    confirmed: root.confirmed ? target(root.confirmed) : null,
    converted: plan.converted === true,
    exists: root.exists === true,
    intent: str(plan.intent),
    shapes: strings(choices.shapes, IMAGE_BRIEF_SHAPES),
    starters: strings(choices.starters, IMAGE_BRIEF_STARTERS),
    status: STATUSES.includes(status) ? status : 'draft',
    target: target(plan.target)
  }
}

/** Only the changed fields, as the PATCH body (`""` unsets one). */
export function draftPatch(saved: ImageBriefDraft, edited: ImageBriefDraft): Partial<ImageBriefDraft> {
  return Object.fromEntries(DRAFT_KEYS.filter(k => edited[k] !== saved[k]).map(k => [k, edited[k]]))
}

/** A confirmed brief whose pinned target is not what a confirmation would now pin. */
export function targetChanged(state: ImageBriefState): boolean {
  const pinned = state.confirmed

  if (!pinned) {
    return false
  }
  return (
    (!pinned.provider_id && pinned.provider !== state.target.provider) ||
    TARGET_KEYS.some(k => pinned[k] !== state.target[k])
  )
}

/** The 409 `stale` refusal from confirm, carrying the backend's current state. */
export class ImageBriefStaleError extends Error {
  constructor(
    message: string,
    readonly state: ImageBriefState
  ) {
    super(message)
  }
}

/**
 * The 409 `brief_unreadable` refusal: the saved brief file is damaged, so every route except
 * DELETE answers it. There is no state to show; the only way forward is clearing the brief.
 */
export class ImageBriefUnreadableError extends Error {}

/**
 * The REST bridge rejects with `Error("409: {\"detail\": …}")` (optionally wrapped in Electron's
 * "Error invoking remote method" prefix); pull out the `detail` envelope when there is one.
 */
export function restErrorDetail(error: unknown): { detail: unknown; status: number } | null {
  const raw = error instanceof Error ? error.message : String(error)
  const match = raw.match(/(\d{3}):\s*(\{.*\})\s*$/s)

  if (!match) {
    return null
  }

  try {
    return { detail: (JSON.parse(match[2]) as { detail?: unknown }).detail, status: Number(match[1]) }
  } catch {
    return null
  }
}

export interface ImageBriefScope {
  connectionId?: null | string
  profile: null | string | undefined
}

function request(scope: ImageBriefScope, suffix: string, method: string, body?: unknown) {
  const profile = (scope.profile ?? '').trim() || 'default'

  return hermesApi<unknown>({
    ...(scope.connectionId ? { connectionId: scope.connectionId } : {}),
    ...(body === undefined ? {} : { body }),
    method,
    path: `${IMAGE_BRIEF_PATH}${suffix}?profile=${encodeURIComponent(profile)}`,
    profile
  }).then(normalizeImageBrief, (error: unknown) => {
    const parsed = restErrorDetail(error)

    if (parsed?.status === 409 && record(parsed.detail).code === 'brief_unreadable') {
      throw new ImageBriefUnreadableError(str(record(parsed.detail).message))
    }

    throw error
  })
}

export const imageBriefApi = {
  clear: (scope: ImageBriefScope) => request(scope, '', 'DELETE'),
  /** Confirms exactly what was displayed; a moved brief or target rejects with ImageBriefStaleError. */
  async confirm(scope: ImageBriefScope, shown: ImageBriefState) {
    try {
      return await request(scope, '/confirm', 'POST', { brief: shown.brief, target: shown.target })
    } catch (error) {
      const parsed = restErrorDetail(error)
      const detail = record(parsed?.detail)

      if (parsed?.status === 409 && detail.code === 'stale') {
        throw new ImageBriefStaleError(str(detail.message), normalizeImageBrief(detail.state))
      }

      throw error
    }
  },
  get: (scope: ImageBriefScope) => request(scope, '', 'GET'),
  /** Saves the edited fields; returns the current state unchanged when nothing was edited. */
  save(scope: ImageBriefScope, saved: ImageBriefDraft, edited: ImageBriefDraft) {
    const patch = draftPatch(saved, edited)

    return Object.keys(patch).length ? request(scope, '', 'PATCH', patch) : request(scope, '', 'GET')
  }
}
