import { formatRefValue } from '@/components/assistant-ui/directive-text'
import { sentImageSource } from '@/lib/sent-image-sources'

// The sent-bubble form of an OS-dropped image (`optimisticAttachmentRef`).
const BLOB_IMAGE_REF_RE = /^!\[[^\]\n]*\]\((blob:[^)\s]+)\)$/

/**
 * A sent bubble's attachment refs as a resend (Retry, Regenerate, Edit) carries them. An
 * OS-dropped image's object-URL preview becomes an `@image:` ref to the file it was sent
 * from, so the resend stages the image again; an inline preview whose source is unknown
 * (`blob:` / `data:`) names nothing the gateway can read and is never sent as prompt text.
 */
export function resendableRefs(refs: readonly string[] | undefined): string[] {
  return (refs ?? []).flatMap(ref => {
    const url = BLOB_IMAGE_REF_RE.exec(ref)?.[1]
    const source = url ? sentImageSource(url) : undefined

    if (source) {
      return [`@image:${formatRefValue(source.path)}`]
    }

    return url || /^(?:blob|data):/i.test(ref) ? [] : [ref]
  })
}

/** The files among this turn's own image previews that never reached the gateway: a resend reads
 *  their bytes on this machine (a remote gateway cannot see the path). */
export function localResendPaths(refs: readonly string[] | undefined): Set<string> {
  return new Set(
    (refs ?? []).flatMap(ref => {
      const url = BLOB_IMAGE_REF_RE.exec(ref)?.[1]
      const source = url ? sentImageSource(url) : undefined

      return source?.local ? [source.path] : []
    })
  )
}
