import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { atom } from 'nanostores'

import { persistString, storedString } from '@/lib/storage'

import { composerScopeForOwner } from './composer-scope'

// The old effort cache mixes config and runtime reports with user picks. Its
// provenance is unknowable, so only new deliberate picks enter this store.
const STORAGE_KEY = 'hermes.desktop.composer.reasoning-override.v1'
let scope: string | null = composerScopeForOwner(LOCAL_CONNECTION_ID, 'default')
let generation = 0

export const getComposerReasoningScope = (): string | null => scope
export const getComposerReasoningGeneration = (): number => generation
const storedEffort = (of = scope): string => (of === null ? '' : (storedString(STORAGE_KEY + of) ?? ''))
export const $composerReasoningEffort = atom(storedEffort())
// Persistence is best-effort; Send uses the intent already painted in this window.
export const getComposerReasoningEffort = (): string => $composerReasoningEffort.get()

/** The pick of the owner a new chat is created for, which need not be the one this composer shows. */
export const getOwnerReasoningEffort = (ownerScope: string): string =>
  ownerScope === scope ? getComposerReasoningEffort() : storedEffort(ownerScope)

export function rescopeComposerReasoningEffort(nextScope: string | null): void {
  if (scope === nextScope) {
    return
  }

  scope = nextScope
  generation += 1
  $composerReasoningEffort.set(storedEffort())
}

export function setComposerReasoningEffort(effort: string): void {
  if (scope === null) {
    return
  }

  generation += 1
  persistString(STORAGE_KEY + scope, effort || null)
  $composerReasoningEffort.set(effort)
}

if (typeof window !== 'undefined') {
  window.addEventListener('storage', event => {
    if (event.key === null || event.key === STORAGE_KEY + scope) {
      generation += 1
      $composerReasoningEffort.set(storedEffort())
    }
  })
}

export function migrateComposerReasoningForProfile(from: string, to: string): void {
  const oldScope = composerScopeForOwner(LOCAL_CONNECTION_ID, from)
  const newScope = composerScopeForOwner(LOCAL_CONNECTION_ID, to)
  const effort = storedString(STORAGE_KEY + oldScope)

  if (effort !== null) {
    // Another window can pick an effort under the new name before UI migration finishes.
    if (storedString(STORAGE_KEY + newScope) === null) {
      persistString(STORAGE_KEY + newScope, effort)
    }

    persistString(STORAGE_KEY + oldScope, null)
  }

  if (scope === oldScope) {
    rescopeComposerReasoningEffort(newScope)
  }
}

/** The deleted profile's pick on the connection it was deleted from: `connectionId` names it ('' is local);
 *  without one, the connection this composer is on. */
export function dropComposerReasoningForProfile(profile: string, connectionId?: string): void {
  const removedScope =
    connectionId === undefined && scope !== null
      ? scope.slice(0, scope.lastIndexOf('.') + 1) + encodeURIComponent(profile)
      : composerScopeForOwner(connectionId?.trim() || LOCAL_CONNECTION_ID, profile)

  persistString(STORAGE_KEY + removedScope, null)

  if (removedScope === scope) {
    generation += 1
    $composerReasoningEffort.set('')
  }
}
