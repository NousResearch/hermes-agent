import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { atom } from 'nanostores'

import { $apiRequestScope } from '@/api/client'
import { persistStringRecord, storedStringRecord } from '@/lib/storage'

import { $connection } from './session'
import { $autoSpeakReplies } from './voice-prefs'

// "Read replies aloud" per agent (#163003). Each owner — a profile on ONE connection, since a
// remote gateway's `default` is a different agent from this machine's — keeps its own
// switch, so two agents side by side (windows or tiles) can differ. An owner that was never
// set follows the machine-wide `hermes.desktop.autoSpeakReplies` (now the default), so
// existing installs keep exactly what they had until a profile is given its own value.
export const READ_ALOUD_OWNERS_KEY = 'hermes.desktop.autoSpeakReplies.owners.v1'

/** Whose replies: a session's owner route. Unset fields mean the window's active one. */
export interface ReadAloudOwner {
  connectionId?: null | string
  profile?: null | string
}

export const $readAloudOwners = atom<Record<string, string>>(storedStringRecord(READ_ALOUD_OWNERS_KEY))

const ownerKey = (connection: string, profile: string) =>
  `${encodeURIComponent(connection)}::${encodeURIComponent(profile.trim() || 'default')}`

/** Storage key of an owner. Scope lives in the key (AGENTS.md): the connection id when one
 *  is known, an unnamed remote's base URL, else this machine. Unset fields resolve through the
 *  request authority ($apiRequestScope), i.e. the gateway this window is talking to. */
export function readAloudOwnerKey(owner: ReadAloudOwner = {}): string {
  const ambient = $apiRequestScope.get()
  const profile = (owner.profile ?? '').trim() || (ambient.profile ?? '').trim() || 'default'
  const explicit = (owner.connectionId ?? '').trim()

  if (explicit) {
    return ownerKey(explicit, profile)
  }

  const connection = $connection.get()
  const connectionId = (ambient.connectionId ?? '').trim() || connection?.connectionId

  if (connectionId) {
    return ownerKey(connectionId, profile)
  }

  if (connection?.mode === 'remote') {
    return ownerKey(`remote:${connection.baseUrl || 'remote'}`, profile)
  }

  return ownerKey(LOCAL_CONNECTION_ID, profile)
}

/** Pure read for render paths that subscribed to the inputs themselves. */
export function readAloudValue(key: string, owners: Record<string, string>, fallback: boolean): boolean {
  const own = owners[key]

  return own === undefined ? fallback : own === 'true'
}

export function readAloudEnabledFor(owner?: ReadAloudOwner): boolean {
  return readAloudValue(readAloudOwnerKey(owner), $readAloudOwners.get(), $autoSpeakReplies.get())
}

/** Whether any agent may be reading aloud: drives the shared TTS warm-up lease and the
 *  stream-flush pacing, which are machine/window-wide, not per owner. */
export function anyReadAloudEnabled(
  owners: Record<string, string> = $readAloudOwners.get(),
  fallback: boolean = $autoSpeakReplies.get()
): boolean {
  return fallback || Object.values(owners).includes('true')
}

function writeOwners(next: Record<string, string>) {
  persistStringRecord(READ_ALOUD_OWNERS_KEY, next)
  $readAloudOwners.set(next)
}

/** Set one agent's switch. Other agents (and the machine default) are untouched. */
export function setReadAloudFor(owner: ReadAloudOwner | undefined, enabled: boolean): void {
  writeOwners({ ...$readAloudOwners.get(), [readAloudOwnerKey(owner)]: String(enabled) })
}

/** Rename counterpart (local connection only, like the tiles it joins). The new name never
 *  belongs to a live profile, so whatever it holds was left by a deleted one and is replaced. */
export function migrateReadAloudForProfile(from: string, to: string): void {
  const owners = { ...$readAloudOwners.get() }
  const source = ownerKey(LOCAL_CONNECTION_ID, from)
  const target = ownerKey(LOCAL_CONNECTION_ID, to)

  if (!(source in owners) && !(target in owners)) {
    return
  }

  if (source in owners) {
    owners[target] = owners[source]
  } else {
    delete owners[target]
  }

  delete owners[source]
  writeOwners(owners)
}

/** The deleted profile's switch on the connection it was deleted from ('' is local; omitted,
 *  the active connection). */
export function dropReadAloudForProfile(profile: string, connectionId?: string): void {
  const key =
    connectionId === undefined
      ? readAloudOwnerKey({ profile })
      : ownerKey(connectionId.trim() || LOCAL_CONNECTION_ID, profile)

  if (key in $readAloudOwners.get()) {
    const { [key]: _dropped, ...rest } = $readAloudOwners.get()
    writeOwners(rest)
  }
}

// Another window's change arrives as a `storage` event (the preference sync announces it).
if (typeof window !== 'undefined') {
  window.addEventListener('storage', event => {
    if (event.key === READ_ALOUD_OWNERS_KEY) {
      $readAloudOwners.set(storedStringRecord(READ_ALOUD_OWNERS_KEY))
    }
  })
}
