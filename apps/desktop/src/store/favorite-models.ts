import type { ModelOptionProvider } from '@hermes/shared'
import { atom } from 'nanostores'

import { persistStringArray, storedStringArray } from '@/lib/storage'

import { collapseModelFamilies, modelVisibilityKey } from './model-visibility'

const STORAGE_KEY = 'hermes.desktop.favorite-models'

/** Stable `provider::model` key for a favorite. Reuses the visibility-store
 *  format so every model identity in the app is written the same way. */
export const favoriteModelKey = modelVisibilityKey

/**
 * Models the user starred into the Favorites section at the top of the model
 * catalog menu, ordered by when they were starred (first starred = first
 * shown). A renderer-local presentation preference in the same family as the
 * Edit Models shortlist and model presets: favorites only reshape THIS
 * dropdown's ordering, never the backend catalog. A key whose model the
 * current catalog no longer carries is kept, not dropped, so it returns when
 * its provider does.
 */
export const $favoriteModels = atom<string[]>(storedStringArray(STORAGE_KEY))

// Chat windows share localStorage, but each renderer owns its own atom.
// Read the latest value without persisting it again (no cross-window echo).
if (typeof window !== 'undefined') {
  window.addEventListener('storage', event => {
    if (event.storageArea === window.localStorage && (event.key === STORAGE_KEY || event.key === null)) {
      $favoriteModels.set(storedStringArray(STORAGE_KEY))
    }
  })
}

/** Whether a provider/model pair is currently a favorite. */
export function isModelFavorite(provider: string, model: string): boolean {
  return $favoriteModels.get().includes(favoriteModelKey(provider, model))
}

/** Replace the whole favorites list. Deduped, and an empty list clears the key. */
export function setFavoriteModels(keys: readonly string[]): void {
  const next = [...new Set(keys)]

  $favoriteModels.set(next)
  persistStringArray(STORAGE_KEY, next)
}

/** Favorite a provider/model pair (appended to the order) or unfavorite it. `siblings` are ids the same row
 *  stands for (its `…-900k` variant): a star saved on one of them counts as this row's and is cleared with it. */
export function toggleFavoriteModel(provider: string, model: string, siblings: readonly string[] = []): void {
  const key = favoriteModelKey(provider, model)
  const keys = [key, ...siblings.map(sibling => favoriteModelKey(provider, sibling))]
  const current = $favoriteModels.get()
  const rest = current.filter(entry => !keys.includes(entry))

  setFavoriteModels(rest.length < current.length ? rest : [...current, key])
}

/** `keys` with a star saved on a `…-900k` row (starred before it folded into its base row) read as the base's
 *  key, in starred order, deduped: so Favorites paints it and the row's star can clear it. */
export function foldFavoriteKeys(keys: readonly string[], providers: readonly ModelOptionProvider[]): string[] {
  const base = new Map<string, string>()

  for (const provider of providers) {
    for (const family of collapseModelFamilies(provider.models ?? [])) {
      if (family.contextId) {
        base.set(favoriteModelKey(provider.slug, family.contextId), favoriteModelKey(provider.slug, family.id))
      }
    }
  }

  return [...new Set(keys.map(key => base.get(key) ?? key))]
}
