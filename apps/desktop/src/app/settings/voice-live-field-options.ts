import type { QueryClient } from '@tanstack/react-query'

import type { ProfileScope } from '@/hermes'
import { liveEngineStatus } from '@/lib/voice-live'
import { refreshVoiceLiveStatus } from '@/store/voice-live'
import type { HermesConfigRecord } from '@/types/hermes'

import { geminiLiveThinkingOptions, geminiLiveThinkingRejected } from './constants'
import { enumOptionsFor, getNested } from './helpers'
import { useScopedVoiceLiveStatus, VOICE_LIVE_STATUS_QUERY_KEY } from './use-scoped-voice-live-status'

export const VOICE_MODE_KEY = 'voice.voice_chat_mode'
const MODEL_KEY = 'voice.gemini_live.model'
const THINKING_KEY = 'voice.gemini_live.thinking_level'

interface OptionContext {
  config: HermesConfigRecord
  geminiLiveOffered: boolean
  value: unknown
}

type Options = string[] | undefined

// A backend that does not report Gemini Live cannot mint its session, so the edited agent is not
// offered the engine; a value already saved stays listed so the row never shows a blank selection.
const DISABLED_OPTIONS: Record<string, (ctx: OptionContext) => Options> = {
  [VOICE_MODE_KEY]: ({ geminiLiveOffered, value }) => (value === 'gemini-live' && !geminiLiveOffered ? [value] : []),
  [THINKING_KEY]: ({ config, value }) => geminiLiveThinkingRejected(getNested(config, MODEL_KEY), value)
}

const ENUM_OPTIONS: Record<string, (ctx: OptionContext) => Options> = {
  [VOICE_MODE_KEY]: ({ config, geminiLiveOffered, value }) =>
    enumOptionsFor(VOICE_MODE_KEY, value, config)?.filter(
      option => option !== 'gemini-live' || geminiLiveOffered || option === value
    ),
  [THINKING_KEY]: ({ config, value }) => geminiLiveThinkingOptions(getNested(config, MODEL_KEY), value)
}

export function disabledOptionsFor(key: string, config: HermesConfigRecord, geminiLiveOffered: boolean): Options {
  return DISABLED_OPTIONS[key]?.({ config, geminiLiveOffered, value: getNested(config, key) })
}

/** The options a row offers; `dynamicOptions` (e.g. fetched voices) win over the static table. */
export function fieldEnumOptions(
  key: string,
  config: HermesConfigRecord,
  geminiLiveOffered: boolean,
  dynamicOptions?: string[]
): Options {
  const value = getNested(config, key)

  return dynamicOptions
    ? enumOptionsFor(key, value, config, dynamicOptions)
    : (ENUM_OPTIONS[key]?.({ config, geminiLiveOffered, value }) ?? enumOptionsFor(key, value, config))
}

/** Whether the edited agent's backend offers Gemini Live (the app-wide status follows the open chat). */
export function useGeminiLiveOffered(
  writeScope: ProfileScope | undefined,
  requestScope: ProfileScope | undefined,
  enabled: boolean
): boolean {
  const { status } = useScopedVoiceLiveStatus(writeScope ?? requestScope, enabled)

  return liveEngineStatus(status, 'gemini-live') !== null
}

/**
 * Mode, model and thinking level decide what the backend can mint: reread the readiness of every
 * settings owner (the active chat's too), not just after a key save.
 */
export function refreshVoiceReadinessAfterSave(
  patch: object,
  queryClient: QueryClient,
  editsActiveAgent: boolean
): void {
  if (!('voice' in patch)) {
    return
  }

  void queryClient.invalidateQueries({ queryKey: VOICE_LIVE_STATUS_QUERY_KEY })

  if (editsActiveAgent) {
    void refreshVoiceLiveStatus()
  }
}
