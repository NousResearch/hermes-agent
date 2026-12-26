import { modelPickFamilyId } from '@/lib/context-variant'
import { readJson, storedString, writeJson } from '@/lib/storage'

/** A reasoning level the user chose, and the model it was chosen for. */
export interface ComposerEffortPick {
  effort: string
  model: string
}

// The composer's model/effort/fast is sticky UI state, NOT the profile default
// (that lives in Settings → Model). Persisting it in localStorage makes a pick
// follow across Cmd+N and app restarts instead of snapping back to the default.
// Model/provider/source are scoped to the remote (connection, profile) owner so
// a provider authenticated on one profile cannot contaminate another profile's
// session.create. Local/single-backend users retain the historical bare keys.
export const COMPOSER_MODEL_KEY = 'hermes.desktop.composer.model'
export const COMPOSER_PROVIDER_KEY = 'hermes.desktop.composer.provider'
export const COMPOSER_MODEL_SOURCE_KEY = 'hermes.desktop.composer.model-source'
const COMPOSER_EFFORT_PICK_KEY = 'hermes.desktop.composer.reasoning-effort-pick'

// Unlike presentation-oriented $connection, this scope is published from the
// gateway activation coordinate before profile-change effects can reseed the
// composer. null means the exact owner is temporarily unknown: values may still
// paint, but must not be written through the previous backend's storage key.
export let composerSelectionScope: string | null = ''

export function setComposerSelectionScope(scope: string | null): void {
  composerSelectionScope = scope
}

export function composerSelectionKey(base: string): string | null {
  return composerSelectionScope === null ? null : `${base}${composerSelectionScope}`
}

export function storedComposerString(base: string, scope = composerSelectionScope): string | null {
  return scope === null ? null : storedString(`${base}${scope}`)
}

export function getComposerEffortPick(scope = composerSelectionScope): ComposerEffortPick | null {
  return scope === null ? null : readJson<ComposerEffortPick>(`${COMPOSER_EFFORT_PICK_KEY}${scope}`)
}

/** The level a new chat is pinned to: the one the user chose for the model it launches on. '' leaves the
 *  level to the backend, which knows the per-model overrides (#168891). `$currentReasoningEffort` cannot
 *  answer this: it also mirrors whichever chat is open. */
export function getComposerEffort(scope = composerSelectionScope): string {
  const pick = getComposerEffortPick(scope)

  if (!pick || storedComposerString(COMPOSER_MODEL_SOURCE_KEY, scope) !== 'manual') {
    return ''
  }

  const model = storedComposerString(COMPOSER_MODEL_KEY, scope)

  return !model || modelPickFamilyId(model) === modelPickFamilyId(pick.model) ? pick.effort : ''
}

export const setComposerEffortPick = (pick: ComposerEffortPick | null): void => {
  const key = composerSelectionKey(COMPOSER_EFFORT_PICK_KEY)

  if (key !== null) {
    writeJson(key, pick)
  }
}

/** Remember a level the user chose, for new chats on the same model. A choice made in an open chat that
 *  runs another model says nothing about the model new chats launch on. */
export const pickComposerEffort = (model: string, effort: string): void => {
  const selected = storedComposerString(COMPOSER_MODEL_KEY)

  if (!selected || modelPickFamilyId(selected) === modelPickFamilyId(model)) {
    setComposerEffortPick({ effort, model })
  }
}

/** Undo a choice the backend refused, unless a newer one replaced it. */
export const restoreComposerEffortPick = (refused: string, previous: ComposerEffortPick | null): void => {
  if (getComposerEffortPick()?.effort === refused) {
    setComposerEffortPick(previous)
  }
}
