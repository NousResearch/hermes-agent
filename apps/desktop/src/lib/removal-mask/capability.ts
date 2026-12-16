// Explicit capability gate for the removal brush. The brush is offered only when
// the backend that owns the image declares `removal_mask` on
// `GET /api/image-pins/target`; nothing is inferred from a provider or model name,
// and this module never selects, switches or suggests another model.

import { type MaskDocument, rasterizeMask } from './mask'
import { encodePng } from './png'

/**
 * The only format the gateway declares: an RGBA PNG the size of the stored image,
 * alpha 0 where the backend should remove, opaque everywhere else (the OpenAI
 * Images edit convention). Any other declared format leaves the brush disabled.
 */
export const MASK_FORMATS = ['alpha-transparent'] as const
export type MaskFormat = (typeof MASK_FORMATS)[number]

export type RemovalMaskSupport =
  | { enabled: true; format: MaskFormat; maxPixels: number | null }
  | { enabled: false; reason: 'not-declared' | 'unknown-format' }

/** `declared` is the target response's top-level `removal_mask` (null/absent = unsupported). */
export function resolveRemovalMaskSupport(declared: unknown): RemovalMaskSupport {
  if (!declared || typeof declared !== 'object') {
    return { enabled: false, reason: 'not-declared' }
  }

  const { format, max_pixels: maxPixels } = declared as { format?: unknown; max_pixels?: unknown }

  if (!MASK_FORMATS.includes(format as MaskFormat)) {
    return { enabled: false, reason: 'unknown-format' }
  }

  return {
    enabled: true,
    format: format as MaskFormat,
    maxPixels: typeof maxPixels === 'number' && Number.isInteger(maxPixels) && maxPixels > 0 ? maxPixels : null
  }
}

export interface MaskExport {
  coveredPixels: number
  format: MaskFormat
  height: number
  /** Orientation the strokes were drawn under (informational; mask is original space). */
  orientation: number
  png: Uint8Array
  space: 'original'
  width: number
}

/** Rasterise in original space and encode losslessly in the declared format. */
export function exportRemovalMask(doc: MaskDocument, format: MaskFormat): MaskExport {
  const { height, width } = doc.original
  const mask = rasterizeMask(doc)
  const rgba = new Uint8Array(mask.length * 4)
  let covered = 0

  for (let i = 0; i < mask.length; i++) {
    covered += mask[i]
    // Opaque black keeps the pixel; fully transparent marks it for removal.
    rgba[i * 4 + 3] = mask[i] ? 0 : 255
  }

  const png = encodePng({ channels: 4, data: rgba, height, width })

  return { coveredPixels: covered, format, height, orientation: doc.orientation, png, space: 'original', width }
}

/** Base64 of the PNG bytes, chunked so a 16 MP mask never overflows the argument stack. */
export function pngToBase64(png: Uint8Array): string {
  let binary = ''

  for (let i = 0; i < png.length; i += 0x8000) {
    binary += String.fromCharCode(...png.subarray(i, i + 0x8000))
  }

  return btoa(binary)
}
