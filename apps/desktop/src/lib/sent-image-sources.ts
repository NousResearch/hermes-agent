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
const sources = new Map<string, string>()

export function rememberSentImageSource(attachment: ComposerAttachment | null | undefined): void {
  const url = attachment?.kind === 'image' ? attachment.previewUrl : undefined
  const path = attachment?.path || attachment?.detail

  if (url?.startsWith('blob:') && path) {
    sources.set(url, path)
  }
}

export function sentImageSource(url: string): string | undefined {
  return sources.get(url)
}

export function forgetSentImageSource(url: null | string | undefined): void {
  if (url) {
    sources.delete(url)
  }
}
