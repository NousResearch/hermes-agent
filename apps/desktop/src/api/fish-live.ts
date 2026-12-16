import { capabilityScoped, hermesApi, type ProfileScope } from './client'

export type FishAccess =
  | { status: 'classic' | 'invalid' | 'missing' | 'ready' | 'unavailable' }
  | { status: 'permissions'; missing: string[] }

/** Check a draft or a saved key without minting a token. Saved keys stay on the gateway.
 *  Only known permissions and statuses reach the UI, even on an unexpected gateway reply. */
export async function checkFishAccess(scope: ProfileScope, key?: string): Promise<FishAccess> {
  try {
    const result = await hermesApi<{ ok: boolean; status: string; missing?: unknown }>({
      ...capabilityScoped(scope),
      path: '/api/audio/voice-live/fish/check',
      method: 'POST',
      body: key === undefined ? {} : { key }
    })

    if (result?.ok !== true) {
      return { status: 'unavailable' }
    }

    switch (result.status) {
      case 'ready':
      case 'classic':
      case 'invalid':
      case 'missing':
        return { status: result.status }
      case 'permissions': {
        const grants = result.missing
        const missing = ['realtime:write', 'tokens:mint'].filter(name => Array.isArray(grants) && grants.includes(name))
        if (missing.length) {
          return { status: 'permissions', missing }
        }
      }
    }
  } catch {
    // Never copy request/transport errors into the UI. A failed probe leaves saved keys intact.
  }

  return { status: 'unavailable' }
}
