import type { ProfileScope } from '@/api/client'

// Desktop groups model credentials under Providers and speech credentials under Tools & Keys.
const VOICE_PROVIDER_KEYS = new Set(['GEMINI_API_KEY', 'GOOGLE_API_KEY', 'OPENAI_API_KEY', 'XAI_API_KEY'])
const VOICE_TOOL_KEYS = new Set(['ELEVENLABS_API_KEY', 'FISH_REALTIME_API_KEY', 'VOICE_TOOLS_OPENAI_KEY'])

export function isLiveVoiceKey(key: string): boolean {
  return VOICE_PROVIDER_KEYS.has(key) || VOICE_TOOL_KEYS.has(key)
}

/** Settings → API Keys for the key's owner. A pinned agent page carries its agent and machine, so the
 *  link lands on that agent's keys instead of the window's active agent's. */
export function apiKeysTarget(key: string, owner?: ProfileScope): string {
  const query = new URLSearchParams(
    VOICE_PROVIDER_KEYS.has(key) ? { key, pview: 'keys', tab: 'providers' } : { tab: 'keys', key }
  )

  return settingsTarget(query, owner)
}

/** Voice settings can check a Fish Audio Realtime key before saving it. */
export function fishAccessTarget(owner?: ProfileScope): string {
  const query = new URLSearchParams({ tab: 'config:voice', page: 'conversation', voiceAccess: 'fish-live' })

  return settingsTarget(query, typeof owner === 'string' ? { profile: owner } : owner)
}

function settingsTarget(query: URLSearchParams, owner?: ProfileScope): string {
  if (owner && typeof owner === 'object' && owner.profile) {
    query.set('agentProfile', owner.profile)
    query.set('panel', 'settings')

    if (owner.connectionId) {
      query.set('connection', owner.connectionId)
    }
  }

  return `/settings?${query}`
}
