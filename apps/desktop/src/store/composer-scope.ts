import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { HermesConnection } from '@/global'
import { connectionScopeSuffix } from '@/lib/connection-scoped'
import { modelPickFamilyId } from '@/lib/context-variant'
import { persistString, readJson, storedString } from '@/lib/storage'

// The composer's model/effort/fast is sticky UI state, NOT the profile default
// (that lives in Settings → Model). Persisting it in localStorage makes a pick
// follow across Cmd+N and app restarts instead of snapping back to the default.
// Model/provider/source are scoped to the (connection, profile) owner so a
// provider authenticated on one profile cannot contaminate another profile's
// session.create.
export const COMPOSER_MODEL_KEY = 'hermes.desktop.composer.model'
export const COMPOSER_PROVIDER_KEY = 'hermes.desktop.composer.provider'
export const COMPOSER_MODEL_SOURCE_KEY = 'hermes.desktop.composer.model-source'
export const COMPOSER_EFFORT_PICK_KEY = 'hermes.desktop.composer.reasoning-effort-pick'
const LOCAL_PICK_SETTLED_KEY = 'hermes.desktop.composer.local-pick-settled'

export type ComposerModelSource = '' | 'default' | 'manual'

/** A reasoning level the user chose, and the model it was chosen for. */
export interface ComposerEffortPick {
  effort: string
  model: string
}

export interface ComposerModelSelection {
  effortPick?: ComposerEffortPick | null
  model: string
  provider: string
  source: ComposerModelSource
}

/** The composer scope of the (connection, profile) owner. */
export const composerScopeForOwner = (connectionId: string, profile: string): string =>
  `.registry.${encodeURIComponent(connectionId)}.${encodeURIComponent(profile.trim() || 'default')}`

const LOCAL_SCOPE = `.registry.${LOCAL_CONNECTION_ID}.`
const LOCAL_DEFAULT_SCOPE = `${LOCAL_SCOPE}default`

/** The storage suffix of a scope. This device's default profile is '' until its first agent activation and
 *  its registry scope after it: one owner, so one set of keys, the historical bare ones (#176120). */
export const composerStorageScope = (scope: string): string =>
  scope === LOCAL_DEFAULT_SCOPE && storedString(LOCAL_PICK_SETTLED_KEY) !== null ? '' : scope

export function composerScopeForConnection(connection: HermesConnection | null): string | null {
  if (!connection) {
    return null
  }

  // Electron may infer the sole `local` registry id onto the ordinary primary
  // descriptor. That remains the legacy single-backend path, except for a named
  // profile: the bare keys belong to the default one.
  if (connection.mode !== 'remote' && !connection.registryScoped && (connection.profile || 'default') === 'default') {
    return ''
  }

  if (connection.connectionId) {
    return composerScopeForOwner(connection.connectionId, connection.profile || 'default')
  }

  return connectionScopeSuffix(connection)
}

/** The saved pick of an owner's scope, as storage holds it now; blank for an unknown owner. */
export function savedComposerSelection(scope: string | null): ComposerModelSelection {
  const read = (key: string) => (scope === null ? '' : (storedString(`${key}${composerStorageScope(scope)}`) ?? ''))
  const source = read(COMPOSER_MODEL_SOURCE_KEY)

  return {
    effortPick:
      scope === null ? null : readJson<ComposerEffortPick>(`${COMPOSER_EFFORT_PICK_KEY}${composerStorageScope(scope)}`),
    model: read(COMPOSER_MODEL_KEY),
    provider: read(COMPOSER_PROVIDER_KEY),
    source: source === 'default' || source === 'manual' ? source : ''
  }
}

/** The level a new chat on this selection is pinned to: the one the user chose for that model. '' leaves the
 *  level to the backend, which knows the per-model overrides (#168891). */
export function launchEffort({ effortPick, model, source }: ComposerModelSelection): string {
  if (!effortPick || source !== 'manual') {
    return ''
  }

  return !model || modelPickFamilyId(model) === modelPickFamilyId(effortPick.model) ? effortPick.effort : ''
}

function anyLocalRegistryPick(): boolean {
  try {
    for (let index = 0; index < window.localStorage.length; index += 1) {
      if (window.localStorage.key(index)?.startsWith(`${COMPOSER_MODEL_SOURCE_KEY}${LOCAL_SCOPE}`)) {
        return true
      }
    }
  } catch {
    // Unavailable storage holds no pick.
  }

  return false
}

/** Older builds saved one local agent's pick under both the bare keys and its registry scope. Settle them once,
 *  at the first primary descriptor that names its profile; true when that ran, so the caller repaints. The
 *  registry scope is what every chat but a window's first used, so its pick wins. The bare keys never said
 *  whose they were: they count only for an agent without a pick of its own, and only while no other local
 *  agent has one. */
export function settleLegacyLocalPick(connection: HermesConnection | null): boolean {
  if (
    connection?.connectionId !== LOCAL_CONNECTION_ID ||
    connection.registryScoped ||
    !connection.profile ||
    storedString(LOCAL_PICK_SETTLED_KEY) !== null
  ) {
    return false
  }

  const keys = [COMPOSER_MODEL_KEY, COMPOSER_PROVIDER_KEY, COMPOSER_MODEL_SOURCE_KEY, COMPOSER_EFFORT_PICK_KEY]
  const read = (scope: string) => keys.map(key => storedString(`${key}${scope}`))
  const write = (scope: string, values: (null | string)[]) =>
    keys.forEach((key, i) => persistString(`${key}${scope}`, values[i]))

  const owner = composerScopeForOwner(LOCAL_CONNECTION_ID, connection.profile)
  const bare = read('')
  const own = read(owner)

  const useBare = own[2]
    ? // The same route, chosen by hand in one copy: still a choice.
      bare[2] === 'manual' && bare[0] === own[0] && bare[1] === own[1]
    : !anyLocalRegistryPick()

  write(owner, useBare ? bare : own)
  write('', read(LOCAL_DEFAULT_SCOPE))
  write(LOCAL_DEFAULT_SCOPE, [null, null, null])
  persistString(LOCAL_PICK_SETTLED_KEY, '1')

  return true
}
