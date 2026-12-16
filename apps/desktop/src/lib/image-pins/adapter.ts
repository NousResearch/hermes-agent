import { atom } from 'nanostores'

import type { MaskExport, MaskFormat } from '../removal-mask/capability'

import type { ImagePin, ImagePinSession } from './pins'

/**
 * Integration seam between the lightbox pin editor and the backend that
 * performs a pinned image edit (WORK-030).
 *
 * The UI never talks to the gateway directly: it asks the adapter which
 * backend (provider + model) would run the edit for this image's owning
 * profile, and hands it one confirmed batch. The production adapter
 * (`api-adapter.ts`) is the default; tests may register another one. There is
 * deliberately no fallback: no text-only regeneration, no mock success, no
 * other backend.
 */

/** Which file the lightbox shows, as the tool/transcript named it, and the chat it came from. */
export interface ImagePinSourceRef {
  /** Path or URL exactly as the producing tool or message named it. */
  path: string
  /** Stored (or live runtime) session id whose owner profile the edit must run on. */
  sessionId: null | string
}

/** The backend the user is shown and confirms; echoed back byte-for-byte on submit. */
export interface ImagePinTarget {
  model: string
  provider: string
  provider_id: string
  recipient?: { binding: string; origin: string } | null
}

/** The (connection, profile) the edit is routed to, resolved once from the session owner. */
export interface ImagePinRoute {
  connectionId?: string
  profile: string
  /** Untagged local-pool route only: the machine it was confirmed on. Never sent; a switch refuses. */
  servedBy?: string
}

export type ImagePinUnsupportedReason =
  | 'no-backend'
  | 'no-profile'
  | 'recipient-unsupported'
  | 'provider-cannot-edit'
  | 'provider-not-registered'
  | 'source-not-local'

/** The target's explicit `removal_mask` declaration; absent/null = no removal brush. */
export interface ImagePinRemovalMask {
  format: MaskFormat
  /** Largest stored image (width x height) the backend accepts a mask for; null = no limit declared. */
  maxPixels: null | number
}

export type ImagePinEditCapability =
  | {
      kind: 'supported'
      model: string
      notice?: string
      provider: string
      /** Set only when the backend declared `removal_mask` AND the adapter can submit one. */
      removalMask?: ImagePinRemovalMask | null
      route?: ImagePinRoute
      sourcePath?: string
      target?: ImagePinTarget
    }
  | { detail?: string; kind: 'unsupported'; model?: string; provider?: string; reason: ImagePinUnsupportedReason }
  | { detail?: string; kind: 'error' }

export interface ImagePinEditBatchPin {
  note: string
  number: number
  x: number
  y: number
}

export interface ImagePinEditBatch {
  /** Coordinates are normalized to the source image (0..1, origin top-left). */
  coordinateSpace: 'normalized'
  pins: ImagePinEditBatchPin[]
  /** SHA-256 (hex) of the exact source bytes the pins were placed on. */
  sourceSha256: string
  sourceUrl: string
}

/** What `submit()` receives: the batch plus the confirmed capability it was confirmed against. */
export interface ImagePinConfirmedBatch extends ImagePinEditBatch {
  confirmed: Extract<ImagePinEditCapability, { kind: 'supported' }>
}

export type ImagePinEditFailureCode = 'source_changed' | 'stale_target' | (string & {})

export type ImagePinEditResult =
  | { image: string; notice?: string; ok: true; route?: ImagePinRoute }
  | { code?: ImagePinEditFailureCode; error: string; ok: false }

/** Who owns an edit and which file it edits: the identity a pin draft is stored under. */
export interface ImagePinDraftOwner {
  /** Gateway connection the owner profile lives on (untagged routes name the serving machine). */
  connectionId: string
  profile: string
  sessionId: string
  /** Gateway-side absolute path of the source file. */
  sourcePath: string
}

/** One confirmed removal: the original-space mask painted on the bytes hashed as `sourceSha256`. */
export interface ImagePinRemovalBatch {
  confirmed: Extract<ImagePinEditCapability, { kind: 'supported' }>
  mask: MaskExport
  sourceSha256: string
}

export interface ImagePinEditAdapter {
  capability: (source: ImagePinSourceRef) => Promise<ImagePinEditCapability>
  /** Draft identity for a source; null when it has no owner or no editable file. Defaults to the session owner. */
  draftOwner?: (source: ImagePinSourceRef) => Promise<ImagePinDraftOwner | null>
  submit: (batch: ImagePinConfirmedBatch) => Promise<ImagePinEditResult>
  /** Masked removal; an adapter without it never offers the brush. */
  submitRemoval?: (batch: ImagePinRemovalBatch) => Promise<ImagePinEditResult>
}

export const $imagePinEditAdapter = atom<ImagePinEditAdapter | null>(null)

export function registerImagePinEditAdapter(adapter: ImagePinEditAdapter | null): void {
  $imagePinEditAdapter.set(adapter)
}

export const NO_BACKEND_CAPABILITY: ImagePinEditCapability = { kind: 'unsupported', reason: 'no-backend' }

export async function resolveImagePinEditCapability(
  adapter: ImagePinEditAdapter | null,
  source: ImagePinSourceRef | null
): Promise<ImagePinEditCapability> {
  if (!adapter) {
    return NO_BACKEND_CAPABILITY
  }

  if (!source) {
    return { kind: 'unsupported', reason: 'source-not-local' }
  }

  try {
    return await adapter.capability(source)
  } catch (error) {
    return { detail: error instanceof Error ? error.message : String(error), kind: 'error' }
  }
}

/** Build the one request a confirmed batch sends; null when nothing is sendable. */
export function buildImagePinEditBatch(session: ImagePinSession, sourceUrl: string): ImagePinEditBatch | null {
  if (session.source.kind !== 'ready') {
    return null
  }

  const pins = session.pins
    .filter((pin: ImagePin) => pin.note.trim().length > 0)
    .map(pin => ({ note: pin.note.trim(), number: pin.number, x: pin.x, y: pin.y }))

  if (pins.length === 0) {
    return null
  }

  return { coordinateSpace: 'normalized', pins, sourceSha256: session.source.sha256, sourceUrl }
}
