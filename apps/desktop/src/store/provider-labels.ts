/**
 * `display.provider_labels` — the profile's own names for its providers
 * ("Claude API", "Codex account"), so one install can tell an API key from a
 * subscription that share a provider id.
 *
 * The backend already applies them to `model.options` rows and `/api/env`
 * provider cards; this store carries them to the surfaces that name a provider
 * id client-side (`providerDisplayName`: the composer pill, error surfaces).
 * Seeded from the profile's config on every config refresh, so a profile switch
 * re-seeds it. Display-only: nothing routes on a label.
 */

import { atom } from 'nanostores'

export const $providerLabels = atom<Readonly<Record<string, string>>>({})

/** Keys are matched case-insensitively; blank or non-string labels are dropped
 *  (the backend's config check reports them). */
export function setProviderLabelsFromConfig(value: unknown): void {
  const labels: Record<string, string> = {}

  if (value && typeof value === 'object' && !Array.isArray(value)) {
    for (const [key, label] of Object.entries(value)) {
      const id = key.trim().toLowerCase()

      if (id && typeof label === 'string' && label.trim()) {
        labels[id] = label.trim()
      }
    }
  }

  const current = $providerLabels.get()
  const keys = Object.keys(labels)

  if (keys.length === Object.keys(current).length && keys.every(key => current[key] === labels[key])) {
    return
  }

  $providerLabels.set(labels)
}
