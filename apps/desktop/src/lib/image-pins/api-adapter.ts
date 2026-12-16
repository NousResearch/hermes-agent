import { ambientOwnerConnectionId, capabilityScoped, getApiRequestConnection, hermesApi } from '@/api/client'
import { resolveSessionOwner } from '@/app/session/hooks/use-session-actions/utils'
import { filePathFromMediaPath, resolveMediaDisplaySrc } from '@/lib/media'
import { pngToBase64, resolveRemovalMaskSupport } from '@/lib/removal-mask/capability'
import { profileScopeForSessionOwner } from '@/store/session-request-router'

import type {
  ImagePinEditAdapter,
  ImagePinEditCapability,
  ImagePinEditResult,
  ImagePinRemovalBatch,
  ImagePinRemovalMask,
  ImagePinRoute,
  ImagePinSourceRef,
  ImagePinTarget
} from './adapter'

/**
 * Production adapter: `GET /api/image-pins/target`, `POST /api/image-pins/edit` and
 * `POST /api/image-pins/remove` on the
 * gateway that owns the chat the image came from (contract: hermes_cli/web_routers/image_pins.py).
 *
 * - The profile is the chat's AUTHORITATIVE owner (`resolveSessionOwner`, the same ladder every
 *   session-scoped RPC uses), never the window's active profile. It is resolved once in
 *   `capability()` and the confirmed submit reuses that exact route.
 * - The source is the file the tool named (absolute path on the gateway host) plus the SHA-256
 *   of the bytes the pins were placed on. The backend re-hashes the file and refuses a mismatch.
 * - No fallback of any kind: an unknown owner, a non-file source or a backend that cannot edit
 *   reports why and Send stays disabled.
 */

interface TargetResponse {
  notice?: string
  reason?: null | string
  /** Explicit removal-brush support: null/absent = none. */
  removal_mask?: unknown
  supports_edit?: boolean
  target?: ImagePinTarget
}

/** Same `image`/`target` keys for `/edit` and `/remove`. */
interface EditResponse {
  image?: unknown
  notice?: string
  target?: unknown
}

/** `POST /api/image-pins/remove` body (hermes_cli/web_routers/image_pins.py). */
export interface ImagePinRemovalRequest {
  confirmed: true
  height: number
  mask_format: 'alpha-transparent'
  mask_png_base64: string
  source: { path: string; sha256: string }
  space: 'original'
  target: ImagePinTarget
  width: number
}

/** Absolute local path for a tool-named image, or null when the backend could not read it as a file. */
export function imagePinSourcePath(path: string): null | string {
  const raw = path.trim()

  if (!raw || /^(?:https?|data|blob):/i.test(raw)) {
    return null
  }

  const native = filePathFromMediaPath(raw)

  return /^(?:\/|[a-z]:[\\/]|\\\\)/i.test(native) ? native : null
}

/** The machine an untagged request lands on right now ('' = legacy/unknown primary). */
const servingMachine = () => ambientOwnerConnectionId() ?? ''

/**
 * Bind the chat owner to ONE gateway for target, submit and preview. A tagged owner keeps
 * its connection. An untagged owner (bare profile) is the profile on whichever machine was
 * active when it resolved: a registry tag is pinned explicitly; the local pool stays untagged
 * (an explicit 'local' would bypass legacy per-profile overrides) and records `servedBy` so a
 * later machine switch refuses instead of silently landing on another gateway's same-name profile.
 * The draft identity (`resolveImagePinDraftOwner`) reads this same guarded answer.
 */
export async function routeForSession(sessionId: null | string): Promise<ImagePinRoute | null> {
  // A profile-only answer belongs to the machine that began this lookup.
  const startedOn = servingMachine()
  const ambient = getApiRequestConnection()
  const scope = profileScopeForSessionOwner(await resolveSessionOwner(sessionId))
  const profile = (typeof scope === 'string' ? scope : scope?.profile)?.trim()

  if (!profile) {
    return null
  }

  const explicit = (typeof scope === 'object' ? scope?.connectionId : null)?.trim()

  if (explicit) {
    return { connectionId: explicit, profile }
  }

  if (startedOn !== servingMachine() || ambient !== getApiRequestConnection()) {
    return null
  }

  return ambient ? { connectionId: ambient, profile } : { profile, servedBy: startedOn }
}

/** False when an untagged route's machine is no longer the one untagged requests reach. */
export function imagePinRouteIsCurrent(route: ImagePinRoute): boolean {
  return Boolean(route.connectionId) || (getApiRequestConnection() === null && route.servedBy === servingMachine())
}

class ImagePinRouteChanged extends Error {
  constructor() {
    super('The active machine changed since this edit target was confirmed.')
  }
}

function request<T>(
  route: ImagePinRoute,
  path: string,
  init: { body?: unknown; method?: string; timeoutMs?: number } = {}
) {
  if (!imagePinRouteIsCurrent(route)) {
    return Promise.reject(new ImagePinRouteChanged())
  }

  const sep = path.includes('?') ? '&' : '?'

  return hermesApi<T>({
    ...capabilityScoped({ connectionId: route.connectionId ?? null, profile: route.profile }),
    ...init,
    path: `${path}${sep}profile=${encodeURIComponent(route.profile)}`
  })
}

/** Display source for the edited image, read from the gateway the edit ran on. */
export function imagePinResultSrc(image: string, route?: ImagePinRoute): Promise<string> {
  if (route && !imagePinRouteIsCurrent(route)) {
    return Promise.reject(new ImagePinRouteChanged())
  }

  return resolveMediaDisplaySrc(image, route && { connectionId: route.connectionId, profile: route.profile })
}

/** `"409: {...}"` from either transport (an IPC hop may prefix it) → status and `detail`. */
export function readImagePinFailure(error: unknown): {
  detail: Record<string, unknown>
  message: string
  status: number
} {
  const message = error instanceof Error ? error.message : String(error)
  const statusMatch = /(?:^|\s)(\d{3}):/.exec(message)
  const start = message.indexOf('{')
  let detail: Record<string, unknown> = {}

  if (start >= 0) {
    try {
      const body = JSON.parse(message.slice(start)) as Record<string, unknown>
      const inner = body.detail ?? body

      detail = inner && typeof inner === 'object' ? (inner as Record<string, unknown>) : { message: String(inner) }
    } catch {
      detail = {}
    }
  }

  const own = (error as { status?: unknown } | null)?.status

  return { detail, message, status: typeof own === 'number' ? own : statusMatch ? Number(statusMatch[1]) : NaN }
}

function removalMaskFrom(state: TargetResponse): ImagePinRemovalMask | null {
  const support = resolveRemovalMaskSupport(state.removal_mask)

  return support.enabled ? { format: support.format, maxPixels: support.maxPixels } : null
}

async function post(route: ImagePinRoute, path: string, body: unknown): Promise<ImagePinEditResult> {
  try {
    const result = await request<EditResponse>(route, path, { body, method: 'POST', timeoutMs: 300_000 })

    if (typeof result.image !== 'string' || !result.image) {
      return { code: 'not_an_edit', error: 'no edited image returned', ok: false }
    }

    return { image: result.image, notice: result.notice, ok: true, route }
  } catch (error) {
    if (error instanceof ImagePinRouteChanged) {
      return { code: 'stale_target', error: error.message, ok: false }
    }

    const { detail, message } = readImagePinFailure(error)
    const code = typeof detail.code === 'string' ? detail.code : undefined
    const text = [detail.message, detail.error].find(value => typeof value === 'string' && value) as string | undefined

    return { code, error: text ?? code ?? message, ok: false }
  }
}

/** The typed `/remove` body; null when the mask does not match the confirmed contract. */
export function buildImagePinRemovalRequest(batch: ImagePinRemovalBatch): ImagePinRemovalRequest | null {
  const { removalMask, sourcePath, target } = batch.confirmed
  const { mask } = batch

  if (!sourcePath || !target || !removalMask || mask.format !== removalMask.format || mask.space !== 'original') {
    return null
  }

  return {
    confirmed: true,
    height: mask.height,
    mask_format: mask.format,
    mask_png_base64: pngToBase64(mask.png),
    source: { path: sourcePath, sha256: batch.sourceSha256 },
    space: 'original',
    target,
    width: mask.width
  }
}

const REASONS: Record<string, 'provider-cannot-edit' | 'provider-not-registered' | 'recipient-unsupported'> = {
  recipient_unsupported: 'recipient-unsupported',
  edit_unsupported: 'provider-cannot-edit',
  provider_not_registered: 'provider-not-registered'
}

export const imagePinApiAdapter: ImagePinEditAdapter = {
  capability: async (source: ImagePinSourceRef): Promise<ImagePinEditCapability> => {
    const sourcePath = imagePinSourcePath(source.path)

    if (!sourcePath) {
      return { kind: 'unsupported', reason: 'source-not-local' }
    }

    const route = await routeForSession(source.sessionId)

    if (!route) {
      return { kind: 'unsupported', reason: 'no-profile' }
    }

    const state = await request<TargetResponse>(route, '/api/image-pins/target')
    const target = state.target

    if (!target || typeof target.provider !== 'string' || typeof target.model !== 'string') {
      return { detail: 'malformed target', kind: 'error' }
    }

    if (!state.supports_edit) {
      return {
        kind: 'unsupported',
        model: target.model,
        provider: target.provider,
        reason: REASONS[String(state.reason)] ?? 'provider-cannot-edit'
      }
    }

    return {
      kind: 'supported',
      model: target.model,
      notice: state.notice,
      provider: target.recipient ? `${target.provider} · ${target.recipient.origin}` : target.provider,
      removalMask: removalMaskFrom(state),
      route,
      sourcePath,
      target
    }
  },

  submit: async (batch): Promise<ImagePinEditResult> => {
    const { route, sourcePath, target } = batch.confirmed

    if (!route || !sourcePath || !target) {
      return { error: 'missing confirmed target', ok: false }
    }

    return post(route, '/api/image-pins/edit', {
      confirmed: true,
      pins: batch.pins.map(pin => ({ note: pin.note, x: pin.x, y: pin.y })),
      source: { path: sourcePath, sha256: batch.sourceSha256 },
      target
    })
  },

  submitRemoval: async (batch): Promise<ImagePinEditResult> => {
    const route = batch.confirmed.route
    const body = buildImagePinRemovalRequest(batch)

    if (!route || !body) {
      return { error: 'missing confirmed removal target', ok: false }
    }

    return post(route, '/api/image-pins/remove', body)
  }
}
