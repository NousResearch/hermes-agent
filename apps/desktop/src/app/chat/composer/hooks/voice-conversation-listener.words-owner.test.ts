// The live words belong to the take that heard them: an older take settling late (its call ended,
// a barge capture took over) never blanks the words a newer take is showing.
import { describe, expect, it } from 'vitest'

import { createConversationListener, transcribeListenTake } from './voice-conversation-listener'

const owner = { profile: 'default' } as never

function deferred() {
  let resolve!: (text: string) => void
  const promise = new Promise<string>(done => (resolve = done))

  return { promise, resolve }
}

describe('live words owner', () => {
  it("an ended call's late transcript never clears the next call's words", async () => {
    const listener = createConversationListener(() => false)
    const old = listener.beginTake(owner)
    const batch = deferred()
    let oldCallLive = true

    const settling = transcribeListenTake({
      audio: new Blob(),
      conversation: { owner, warmup: Promise.resolve() },
      listener,
      live: () => oldCallLive,
      onTranscribeAudio: () => batch.promise,
      take: old,
      timing: { mark: () => undefined }
    })

    // End the call mid-transcription, start another, speak.
    oldCallLive = false
    listener.releaseMic()
    const next = listener.beginTake(owner)
    listener.liveTranscript.set('what is the weather')

    batch.resolve('the old turn')
    expect(await settling).toBeNull()
    expect(listener.liveTranscript.get()).toBe('what is the weather')

    // The old turn's caller drops it: the new call's words stay.
    old.release()
    expect(listener.liveTranscript.get()).toBe('what is the weather')

    next.release()
    expect(listener.liveTranscript.get()).toBe('')
  })
})
