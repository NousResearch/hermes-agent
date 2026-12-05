import type { PluginInstallLegacyHint } from '@/store/plugin-install-request'

export interface DeepLinkPayload {
  kind: string
  name: string
  params: Record<string, string>
}

export type DeepLinkAction =
  | { type: 'plugin-install'; repo: string; enable: boolean; force: boolean; legacyHint: PluginInstallLegacyHint }
  /** `hermes://plugin/install?catalog=<name>` — resolved against the curated
   *  catalog by the caller; the raw name is never treated as a git identifier. */
  | { type: 'plugin-catalog-install'; name: string }
  | { type: 'skill-install'; identifier: string }
  | { type: 'composer-blueprint'; name: string; params: Record<string, string> }
  | { type: 'connection-done'; op: string; status: string }
  /** `hermes://chat/<stored session id>?profile=<name>` — open a saved chat in the app,
   *  on the profile that owns it (an external tracker's "open the agent's session" link). */
  | { type: 'open-session'; sessionId: string; profile: string | null }
  | { type: 'ignore' }

function truthyParam(value: string | undefined, defaultValue = false): boolean {
  if (value === undefined || value === '') {
    return defaultValue
  }

  const normalized = value.trim().toLowerCase()

  return normalized === '1' || normalized === 'true' || normalized === 'yes'
}

// hermes://chat/<session id>?profile=<name>. The id is one path segment (a stored session
// id never contains a slash); the profile is optional and only steers which backend the
// resume dials first — the session's real owner still decides.
function chatDeepLinkAction(payload: DeepLinkPayload): DeepLinkAction {
  const sessionId = (payload.name || '').trim()
  const profile = (payload.params?.profile || '').trim()

  if (!sessionId || sessionId.includes('/')) {
    return { type: 'ignore' }
  }

  return { type: 'open-session', sessionId, profile: profile || null }
}

// hermes://skill/install?identifier=<id>. Any other skill link is ignored, never treated
// as a plugin or navigation link.
function skillDeepLinkAction(payload: DeepLinkPayload): DeepLinkAction {
  const identifier = payload.params?.identifier

  return payload.name === 'install' && identifier && identifier === identifier.trim()
    ? { type: 'skill-install', identifier }
    : { type: 'ignore' }
}

/** Kinds whose whole outcome is decided by one handler. A Map, not an object literal, so a
 *  kind such as `constructor` can never resolve to an inherited property. */
const KIND_HANDLERS = new Map<string, (payload: DeepLinkPayload) => DeepLinkAction>([
  ['chat', chatDeepLinkAction],
  ['skill', skillDeepLinkAction]
])

export function resolveDeepLinkAction(payload: DeepLinkPayload | null | undefined): DeepLinkAction {
  if (!payload?.kind) {
    return { type: 'ignore' }
  }

  if (payload.kind === 'blueprint' && payload.name) {
    return { type: 'composer-blueprint', name: payload.name, params: payload.params || {} }
  }

  const kindHandler = KIND_HANDLERS.get(payload.kind)

  if (kindHandler) {
    return kindHandler(payload)
  }

  // The browser leg of a connection came back (hermes://connections/done?op=…&status=…). The op id
  // names the operation to show; the status is carried but never moves a row, because the link is
  // whatever the user's browser was pointed at.
  if (payload.kind === 'connections' && payload.name === 'done') {
    const op = (payload.params?.op || '').trim()

    return op ? { type: 'connection-done', op, status: (payload.params?.status || '').trim() } : { type: 'ignore' }
  }

  // A `catalog` param claims the link outright: even when a `repo` rides along
  // (or the name is empty/bogus) the outcome is the catalog lookup's verdict,
  // never a git-path install of whatever else the link carried.
  if (payload.kind === 'plugin' && payload.name === 'install' && payload.params?.catalog !== undefined) {
    return { type: 'plugin-catalog-install', name: payload.params.catalog.trim() }
  }

  const repo = (
    payload.params?.repo ||
    payload.params?.identifier ||
    (payload.kind !== 'plugin' ? payload.name : '') ||
    ''
  ).trim()

  if (payload.kind === 'plugin' && payload.name === 'install' && repo) {
    return {
      type: 'plugin-install',
      repo,
      enable: truthyParam(payload.params?.enable, true),
      force: truthyParam(payload.params?.force, false),
      legacyHint: null
    }
  }

  if (payload.kind === 'plugin-agent' && repo) {
    return {
      type: 'plugin-install',
      repo,
      enable: truthyParam(payload.params?.enable, true),
      force: truthyParam(payload.params?.force, false),
      legacyHint: 'agent'
    }
  }

  if (payload.kind === 'plugin-desktop' && repo) {
    return {
      type: 'plugin-install',
      repo,
      enable: truthyParam(payload.params?.enable, true),
      force: truthyParam(payload.params?.force, false),
      legacyHint: 'desktop'
    }
  }

  return { type: 'ignore' }
}
