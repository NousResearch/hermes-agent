import { mediaMime } from '@/lib/media'
import { isMediaAttachmentKind } from '@/lib/media-attachments'
import type { ComposerAttachment } from '@/store/composer'

import type { GatewayRequest } from './utils'

export type SlashAttachmentSync = (
  sessionId: string,
  attachments: ComposerAttachment[],
  options: { updateComposerAttachments: boolean; storedSessionId: string | null; requestGateway: GatewayRequest }
) => Promise<{ attachments: ComposerAttachment[]; sessionId: string }>

/** Stage only the files captured with this invocation, after the command resolved its target. */
export function createSlashMessage(attachments: ComposerAttachment[] | undefined, sync: SlashAttachmentSync) {
  return async (text: string, sessionId: string, storedSessionId: string | null, requestGateway: GatewayRequest) => {
    if (!attachments?.length) {
      return { session_id: sessionId, text }
    }

    const staged = await sync(sessionId, attachments, {
      updateComposerAttachments: false,
      storedSessionId,
      requestGateway
    })
    const refs = staged.attachments
      .map(file => file.refText)
      .filter(Boolean)
      .join('\n')
    const media = staged.attachments.flatMap(file =>
      (file.kind === 'image' || isMediaAttachmentKind(file.kind)) && file.path
        ? [{ path: file.path, mime: file.mime || mediaMime(file.path) }]
        : []
    )

    return {
      session_id: staged.sessionId,
      text: [refs, text].filter(Boolean).join('\n\n'),
      ...(media.length ? { attachments: media } : {})
    }
  }
}
