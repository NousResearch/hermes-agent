import { useLayoutEffect, useRef } from 'react'

import { type DictationHandle, registerComposerDictation } from '@/lib/composer-dictation'

import type { ComposerTarget } from '../focus'
import { useComposerScope } from '../scope'

import type { useVoiceRecorder } from './use-voice-recorder'

interface Options {
  canTranscribe?: boolean
  target: ComposerTarget
  sessionId: string | null | undefined
  disabled: boolean
  recorder: ReturnType<typeof useVoiceRecorder>
  voiceConversationActive?: boolean
}

/** Routes a plugin comment through the existing recorder without writing into the chat draft. */
export function usePluginDictation(options: Options): void {
  const latest = useRef(options)
  latest.current = options
  const { connectionId, profile } = useComposerScope()

  useLayoutEffect(() => {
    let active: DictationHandle | null = null

    const unregister = registerComposerDictation(options.target, recipient => {
      const current = latest.current

      // Check synchronous recorder ownership (`hasDictation()`) rather than UI status:
      // an ordinary take waiting on microphone permission owns the recorder while
      // `voiceStatus` is still `'idle'`.
      if (
        active ||
        current.disabled ||
        current.voiceConversationActive ||
        current.canTranscribe === false ||
        current.recorder.hasDictation()
      ) {
        return null
      }

      const handle: DictationHandle = {
        stop: () => {
          if (active === handle) {
            void latest.current.recorder.stop()
          }
        },
        cancel: () => {
          if (active !== handle) {
            return
          }

          active = null
          latest.current.recorder.cancel()
          recipient.onState('idle')
        }
      }

      active = handle
      recipient.onState('starting')
      void current.recorder.start({
        allowSend: false,
        focusInput: () => undefined,
        onTranscript: text => {
          if (active === handle) {
            recipient.onTranscript(text)
          }
        },
        onState: status => {
          if (active !== handle) {
            return
          }

          if (status === 'idle') {
            active = null
          }

          recipient.onState(status)
        }
      })

      return active === handle ? handle : null
    })

    return () => {
      unregister()
      active?.cancel()
    }
  }, [options.target, options.sessionId, connectionId, profile])
}
