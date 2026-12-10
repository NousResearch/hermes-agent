import type { ProfileScope } from '@/hermes'
import type { ConfigFieldSchema } from '@/types/hermes'

import type { SettingsOwner } from './profile-scope'
import { VOICE_MODE_KEY } from './voice-live-field-options'
import { VoiceLiveKeyStatus } from './voice-live-key-status'

interface VoiceLiveKeySlotProps {
  fields: [string, ConfigFieldSchema][]
  owner?: SettingsOwner
  scope: ProfileScope | undefined
}

/** Gemini Live needs its own key, not an OpenAI one: say whether the edited agent has it, where the engine picker lives. */
export function VoiceLiveKeySlot({ fields, owner, scope }: VoiceLiveKeySlotProps) {
  return fields.some(([key]) => key === VOICE_MODE_KEY) ? <VoiceLiveKeyStatus owner={owner} scope={scope} /> : null
}
