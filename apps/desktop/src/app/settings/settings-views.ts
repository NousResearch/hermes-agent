import { SECTIONS } from './constants'
import type { SettingsView } from './types'

/** Every `?tab=` the Settings route can render: the config sections plus the standalone pages. */
export const SETTINGS_VIEWS: readonly SettingsView[] = [
  ...SECTIONS.map(s => `config:${s.id}` as SettingsView),
  'providers',
  'gateway',
  'web-access',
  // Legacy alias: the Connections page merged into Gateways. Kept in the enum
  // so saved `?tab=connections` deep links still resolve (redirected in index.tsx).
  'connections',
  'keybinds',
  'keys',
  'vault',
  'notifications',
  'billing',
  'usage',
  'system',
  'sessions',
  'backup',
  'storage',
  'plugins',
  'about'
]

export function isSettingsView(value: string | null): value is SettingsView {
  return value !== null && (SETTINGS_VIEWS as readonly string[]).includes(value)
}

/** Sub-view enums keyed by their owning Settings tab (mirrored by providers/keys/billing). */
export const TAB_SUBVIEWS: Partial<
  Record<SettingsView, { allowed: readonly string[]; key: 'bview' | 'kview' | 'pview' }>
> = {
  billing: { allowed: ['overview', 'plans'], key: 'bview' },
  keys: { allowed: ['tools', 'settings', 'custom'], key: 'kview' },
  providers: { allowed: ['accounts', 'keys', 'custom-endpoints', 'local'], key: 'pview' }
}
