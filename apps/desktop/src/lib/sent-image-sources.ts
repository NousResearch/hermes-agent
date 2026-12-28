import { FALLBACK_PLACEHOLDER } from '@/lib/image-resize'
import { LruCache } from '@/lib/lru-cache'
import type { ComposerAttachment } from '@/store/composer'

/**
 * A sent bubble paints an OS-dropped image through its renderer-local object URL
 * (`![name](blob:…)`, see `optimisticAttachmentRef`), which names no file the gateway
 * can stage. Retry, Regenerate and Edit resend a turn from that bubble's refs, so the
 * submit records the file each object URL stands for (the dropped file, then the
 * gateway-staged copy once uploaded) and the resend restages that file instead of
 * sending the Markdown as prompt text. An entry lives as long as its object URL:
 * revoking the URL forgets it.
 */
interface SentImageSource {
  path: string
  /** Still the file on THIS machine: the upload never staged it (it may have failed). */
  local: boolean
}

const sources = new Map<string, SentImageSource>()

/**
 * The bounded preview this window already has of an image it sent, by each path a
 * sent bubble names it with: the picked file, then the gateway's upload, then the
 * stored turn's copy. On a remote gateway that copy has to be downloaded, so the
 * bubble paints this until it is here.
 */
const previews = new LruCache<string, string>(64)

// The stored turn names its image `native-inputs/<sha256>/<upload's file name>`
// (gateway/session_ingress_media.py). The upload route makes that name unique.
const STORED_INPUT_RE = /[\\/]native-inputs[\\/][0-9a-f]{64}[\\/]([^\\/]+)$/

export function rememberSentImageSource(attachment: ComposerAttachment | null | undefined, staged = false): void {
  const path = attachment?.path || attachment?.detail

  if (attachment?.kind !== 'image' || !path) {
    return
  }

  const url = attachment.previewUrl?.startsWith('blob:') ? attachment.previewUrl : undefined
  const { thumbnailUrl } = attachment
  // A picture that could not be resized has a blank thumbnail.
  const preview = thumbnailUrl && thumbnailUrl !== FALLBACK_PLACEHOLDER ? thumbnailUrl : url

  if (url) {
    sources.set(url, { local: !staged, path })
  }

  if (preview) {
    previews.set(path, preview)

    // Only the upload route returns a MIME type; other paths keep the user's own file name.
    if (staged && attachment.mime) {
      previews.set(path.split(/[\\/]/).pop()!, preview)
    }
  }
}

export function sentImagePreview(path: string): string | undefined {
  return previews.get(path) ?? previews.get(STORED_INPUT_RE.exec(path)?.[1] ?? '')
}

export function sentImageSource(url: string): SentImageSource | undefined {
  return sources.get(url)
}

export function forgetSentImageSource(url: null | string | undefined): void {
  if (!url) {
    return
  }

  sources.delete(url)

  for (const path of [...previews.keys()]) {
    if (previews.get(path) === url) {
      previews.delete(path)
    }
  }
}
