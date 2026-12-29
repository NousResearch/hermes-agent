import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { atom, type ReadableAtom } from 'nanostores'

import { persistString, storedString } from '@/lib/storage'

import { composerScopeForOwner } from './composer-scope'

/** One option the user picked for new chats, kept per connection and profile; '' is no pick, so a new chat
 *  follows its own profile. Runtime reports and config defaults never enter it. */
export interface ComposerOwnerPick {
  $pick: ReadableAtom<string>
  drop: (profile: string, connectionId?: string) => void
  get: () => string
  /** The pick of the owner a new chat is created for, which need not be the one this composer shows. */
  getForOwner: (ownerScope: string) => string
  getGeneration: () => number
  getScope: () => string | null
  migrate: (from: string, to: string) => void
  rescope: (nextScope: string | null) => void
  set: (value: string) => void
}

export function composerOwnerPick(storageKey: string): ComposerOwnerPick {
  let scope: string | null = composerScopeForOwner(LOCAL_CONNECTION_ID, 'default')
  let generation = 0
  const stored = (of = scope): string => (of === null ? '' : (storedString(storageKey + of) ?? ''))
  const $pick = atom(stored())

  const paint = (value: string): void => {
    generation += 1
    $pick.set(value)
  }

  const rescope = (nextScope: string | null): void => {
    if (scope !== nextScope) {
      scope = nextScope
      paint(stored())
    }
  }

  if (typeof window !== 'undefined') {
    window.addEventListener('storage', event => {
      if (event.key === null || event.key === storageKey + scope) {
        paint(stored())
      }
    })
  }

  return {
    $pick,
    // Persistence is best-effort; Send uses the intent already painted in this window.
    get: () => $pick.get(),
    getForOwner: ownerScope => (ownerScope === scope ? $pick.get() : stored(ownerScope)),
    getGeneration: () => generation,
    getScope: () => scope,
    rescope,
    set: value => {
      if (scope !== null) {
        persistString(storageKey + scope, value || null)
        paint(value)
      }
    },
    migrate: (from, to) => {
      const oldScope = composerScopeForOwner(LOCAL_CONNECTION_ID, from)
      const newScope = composerScopeForOwner(LOCAL_CONNECTION_ID, to)
      const value = storedString(storageKey + oldScope)

      if (value !== null) {
        // Another window can pick under the new name before UI migration finishes.
        if (storedString(storageKey + newScope) === null) {
          persistString(storageKey + newScope, value)
        }

        persistString(storageKey + oldScope, null)
      }

      if (scope === oldScope) {
        rescope(newScope)
      }
    },
    drop: (profile, connectionId) => {
      const removedScope =
        connectionId === undefined && scope !== null
          ? scope.slice(0, scope.lastIndexOf('.') + 1) + encodeURIComponent(profile)
          : composerScopeForOwner(connectionId?.trim() || LOCAL_CONNECTION_ID, profile)

      persistString(storageKey + removedScope, null)

      if (removedScope === scope) {
        paint('')
      }
    }
  }
}
