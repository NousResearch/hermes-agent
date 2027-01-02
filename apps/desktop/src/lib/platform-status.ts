import type { StatusTone } from '@/components/status-dot'

// One reading of a messaging platform's runtime state, shared by the Messaging
// page and the gateway menu so the same bot never shows two different tones.
// Anything enabled that isn't connected or failed (connecting, retrying,
// restart needed, gateway stopped, needs setup) is waiting on something: warn.
const STATE_TONE: Record<string, StatusTone> = {
  connected: 'good',
  disabled: 'muted',
  fatal: 'bad',
  startup_failed: 'bad'
}

/** Its plugin did not load, so nothing could say which credentials it needs: `configured` is false and
 *  means nothing here, and neither setup nor a running gateway would help. */
export const platformLoadFailed = (platform: { enabled?: boolean; error_code?: null | string }) =>
  platform.enabled !== false && platform.error_code === 'plugin_load_failed'

/** One of the user's channels: set up, or broken before it could say so. */
export const platformInUse = (platform: { configured: boolean; enabled?: boolean; error_code?: null | string }) =>
  platform.configured || platformLoadFailed(platform)

interface PlatformStatusInput {
  enabled?: boolean
  state?: null | string
}

export function platformStatusTone({ enabled = true, state }: PlatformStatusInput): StatusTone {
  if (!enabled) {
    return 'muted'
  }

  return (state && STATE_TONE[state]) || 'warn'
}
