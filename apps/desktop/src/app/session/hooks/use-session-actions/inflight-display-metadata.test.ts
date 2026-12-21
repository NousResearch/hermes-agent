// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'

import { appendLiveSessionProjection } from './utils'

describe('appendLiveSessionProjection reply metadata', () => {
  it('forwards in-flight display metadata without a display kind', () => {
    // The quote a live turn replied to is `display_metadata.reply_to` with no
    // display_kind; dropping the metadata here lost the header on reconnect.
    const restored = appendLiveSessionProjection([], {
      session_id: 'runtime-1',
      inflight: {
        user: 'my answer',
        display_metadata: {
          reply_to: { author: 'user', excerpt: 'the earlier question', message_id: 'user-1', row_id: 4 }
        },
        assistant: '',
        streaming: true
      }
    })

    expect(restored.find(message => message.id === 'user-inflight-runtime-1')?.replyTo).toEqual({
      author: 'user',
      excerpt: 'the earlier question',
      messageId: 'user-1',
      rowId: 4
    })
  })
})
