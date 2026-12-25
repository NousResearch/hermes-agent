import { asText } from '@/lib/text'

// Mirrors speech/voice/live.py::CHATGPT_LIVE_VOICES.
const CHATGPT_LIVE_VOICES = ['sol', 'arbor', 'breeze', 'cove', 'ember', 'juniper', 'maple', 'spruce', 'vale']

// GPT-Live has one voice catalog per route, and a ChatGPT sign-in call drops voices outside its
// own. `auto` can land on either route, so it offers both, the sign-in's (tried first) leading.
export function gptLiveVoices(configuredAuth: unknown, apiVoices: string[]): string[] {
  const auth = asText(configuredAuth).trim().toLowerCase().replace(/-/g, '_')

  if (auth === 'subscription') {
    return CHATGPT_LIVE_VOICES
  }

  return auth === 'api_key' || auth === 'nous' ? apiVoices : [...CHATGPT_LIVE_VOICES, ...apiVoices]
}
