import { sentAttachmentRefs } from '@/lib/chat-runtime'
import type { ComposerAttachment } from '@/store/composer'

import { createSlashMessage, type SlashAttachmentSync } from './slash-message'
import type { GatewayRequest } from './utils'

interface StageSteerImages {
  images: ComposerAttachment[]
  /** The bubble's refs once the copies are on the agent's machine. */
  onStaged: (refs: string[]) => void
  requestGateway: GatewayRequest
  sessionId: string
  storedSessionId: null | string
  sync: SlashAttachmentSync
  text: string
}

/**
 * The `session.steer` params for words with images, staged on the machine that runs the agent by the
 * same helper a typed `/steer` uses. Null when an image could not be staged: nothing was sent, so the
 * caller keeps the message whole and queues it.
 */
export async function stageSteerImages(steer: StageSteerImages) {
  let staged: ComposerAttachment[] = []

  try {
    const message = await createSlashMessage(steer.images, async (...args) => {
      const result = await steer.sync(...args)
      staged = result.attachments

      return result
    })(steer.text, steer.sessionId, steer.storedSessionId, steer.requestGateway)

    // An image the helper left out must not be dropped in silence.
    if (message.attachments?.length !== steer.images.length) {
      return null
    }

    steer.onStaged(sentAttachmentRefs(staged, true))

    return message
  } catch {
    return null
  }
}
