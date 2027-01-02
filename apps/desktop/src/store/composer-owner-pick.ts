import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { atom, type ReadableAtom } from 'nanostores'

import { persistString, storedString } from '@/lib/storage'
import { UnansweredValues } from '@/lib/unanswered-values'

import { composerScopeForOwner } from './composer-scope'

/** One option the user picked for new chats, kept per connection and profile; '' is no pick, so a new chat
 *  follows its own profile. Runtime reports and config defaults never enter it. Like the model pick, a window does
 *  not take over another window's: that would change a draft already typed there. */
export interface ComposerOwnerPick {
  $pick: ReadableAtom<string>
  drop: (profile: string, connectionId?: string) => void
  get: () => string
  /** The pick of the owner a new chat is created for, which need not be the one this composer shows. */
  getForOwner: (ownerScope: string) => string
  getScope: () => string | null
  migrate: (from: string, to: string) => void
  /** A pick a live chat still has to accept, for that chat's agent. Refusing it restores this owner's last
   *  unrefused pick, whatever is on screen by then. */
  propose: (value: string, ownerScope?: string | null) => { accept: (value?: string) => void; refuse: () => void }
  rescope: (nextScope: string | null) => void
  set: (value: string) => void
}

export function composerOwnerPick(storageKey: string): ComposerOwnerPick {
  let scope: string | null = composerScopeForOwner(LOCAL_CONNECTION_ID, 'default')
  const stored = (of = scope): string => (of === null ? '' : (storedString(storageKey + of) ?? ''))
  const $pick = atom(stored())
  const unanswered = new UnansweredValues()

  const rescope = (nextScope: string | null): void => {
    if (scope !== nextScope) {
      scope = nextScope
      $pick.set(stored())
    }
  }

  // Without a known owner the pick still counts in this window; there is just nobody to save it for.
  // `replaces`: only over this saved value, so a pick another window saved meanwhile stays.
  const write = (of: string | null, value: string, replaces?: string): void => {
    if (of !== null && (replaces === undefined || stored(of) === replaces)) {
      persistString(storageKey + of, value || null)
    }

    if (of === scope) {
      $pick.set(value)
    }
  }

  return {
    $pick,
    // Persistence is best-effort; Send uses the intent already painted in this window.
    get: () => $pick.get(),
    getForOwner: ownerScope => (ownerScope === scope ? $pick.get() : stored(ownerScope)),
    getScope: () => scope,
    rescope,
    set: value => {
      unanswered.forget(String(scope))
      write(scope, value)
    },
    propose: (value, of = scope) => {
      const edit = unanswered.add(String(of), of === scope ? $pick.get() : stored(of), value)
      write(of, value)

      const settle = (left: ReturnType<typeof edit.refuse>): void => {
        if (left?.newest && left.value !== value) {
          write(of, left.value, value)
        }
      }

      return { accept: accepted => settle(edit.accept(accepted)), refuse: () => settle(edit.refuse()) }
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

      unanswered.forget(removedScope)
      write(removedScope, '')
    }
  }
}
