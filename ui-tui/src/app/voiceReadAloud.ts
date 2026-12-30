import { atom } from 'nanostores'
import type { SetStateAction } from 'react'

/** The TUI's voice bits: voice mode and speech output (the status bar, `/voice tts` and the reply
 *  reader all read this one store). */
export const $voiceOutput = atom({ enabled: false, tts: false })

/** A `useState`-shaped setter for one voice bit, so the setters threaded through the app keep their type. */
const voiceFlagSetter =
  (flag: 'enabled' | 'tts') =>
  (next: SetStateAction<boolean>): void => {
    const current = $voiceOutput.get()
    const value = typeof next === 'function' ? next(current[flag]) : next

    if (value !== current[flag]) {
      $voiceOutput.set({ ...current, [flag]: value })
    }
  }

export const setVoiceEnabled = voiceFlagSetter('enabled')
export const setVoiceTts = voiceFlagSetter('tts')

/** `voice.auto_tts` read the way the CLI reads it: YAML booleans or a quoted "true"/"yes"/"on"/"1". */
export const isAutoTts = (raw: unknown): boolean =>
  raw === true || (typeof raw === 'string' && /^(?:1|true|yes|on)$/i.test(raw.trim()))

/** On the shared gateway the owner never speaks a local session's reply ("a local session's speech
 *  plays in its own client"), so the TUI asks the backend speaker (`voice.tts`, the same host the
 *  microphone records on) to read each finished reply while voice mode and speech output are on. */
export const readReplyAloud = (
  gw: { isCanonical?: boolean },
  rpc: (method: 'voice.tts', params: { text: string }) => Promise<unknown>,
  text: string,
  onError: (e: unknown) => void
) => {
  const { enabled, tts } = $voiceOutput.get()

  if (gw.isCanonical && enabled && tts && text.trim()) {
    void rpc('voice.tts', { text }).catch(onError)
  }
}
