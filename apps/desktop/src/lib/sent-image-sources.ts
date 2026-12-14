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

export function rememberSentImageSource(attachment: ComposerAttachment | null | undefined, staged = false): void {
  const url = attachment?.kind === 'image' ? attachment.previewUrl : undefined
  const path = attachment?.path || attachment?.detail

  if (url?.startsWith('blob:') && path) {
    sources.set(url, { local: !staged, path })
  }
}

export function sentImageSource(url: string): SentImageSource | undefined {
  return sources.get(url)
}

/** A resend source that is a file on this machine, which a remote gateway cannot read by path. */
export function isLocalSentImage(path: string): boolean {
  return [...sources.values()].some(source => source.local && source.path === path)
}

export function forgetSentImageSource(url: null | string | undefined): void {
  if (url) {
    sources.delete(url)
  }
}
