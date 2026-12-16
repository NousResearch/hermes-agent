import { capabilityScoped, hermesApi } from '@/api/client'
import { resolveSessionOwner } from '@/app/session/hooks/use-session-actions/utils'
import { filePathFromMediaPath } from '@/lib/media'
import { profileScopeForSessionOwner } from '@/store/session-request-router'

import type {
  ImagePinEditAdapter,
  ImagePinEditCapability,
  ImagePinEditResult,
  ImagePinRoute,
  ImagePinSourceRef,
  ImagePinTarget
} from './adapter'

/**
 * Production adapter: `GET /api/image-pins/target` and `POST /api/image-pins/edit` on the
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
  supports_edit?: boolean
  target?: ImagePinTarget
}

interface EditResponse {
  image?: unknown
  notice?: string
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

async function routeForSession(sessionId: null | string): Promise<ImagePinRoute | null> {
  const scope = profileScopeForSessionOwner(await resolveSessionOwner(sessionId))

  if (typeof scope === 'string') {
    return scope.trim() ? { profile: scope.trim() } : null
  }

  const profile = scope?.profile?.trim()

  if (!profile) {
    return null
  }

  const connectionId = scope?.connectionId?.trim()

  return connectionId ? { connectionId, profile } : { profile }
}

function request<T>(route: ImagePinRoute, path: string, init: { body?: unknown; method?: string } = {}) {
  const sep = path.includes('?') ? '&' : '?'

  return hermesApi<T>({
    ...capabilityScoped({ connectionId: route.connectionId ?? null, profile: route.profile }),
    ...init,
    path: `${path}${sep}profile=${encodeURIComponent(route.profile)}`
  })
}

/** `"409: {...}"` from either transport (an IPC hop may prefix it) → status and `detail`. */
export function readImagePinFailure(error: unknown): { detail: Record<string, unknown>; message: string; status: number } {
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

const REASONS: Record<string, 'provider-cannot-edit' | 'provider-not-registered'> = {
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
      provider: target.provider,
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

    try {
      const result = await request<EditResponse>(route, '/api/image-pins/edit', {
        body: {
          confirmed: true,
          pins: batch.pins.map(pin => ({ note: pin.note, x: pin.x, y: pin.y })),
          source: { path: sourcePath, sha256: batch.sourceSha256 },
          target
        },
        method: 'POST'
      })

      if (typeof result.image !== 'string' || !result.image) {
        return { code: 'not_an_edit', error: 'no edited image returned', ok: false }
      }

      return { image: result.image, notice: result.notice, ok: true, route }
    } catch (error) {
      const { detail, message } = readImagePinFailure(error)
      const code = typeof detail.code === 'string' ? detail.code : undefined
      const text = [detail.message, detail.error].find(value => typeof value === 'string' && value) as string | undefined

      return { code, error: text ?? code ?? message, ok: false }
    }
  }
}
