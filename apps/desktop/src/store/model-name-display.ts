/**
 * `display.full_model_names` — show a model's whole id, route prefix included.
 *
 * Off by default, so the desktop keeps its pretty short names: `group/claude-max`
 * reads as "Max". On, the id is prettified segment by segment, so a custom route
 * group's own namespace stays visible everywhere the desktop names a model
 * (catalog rows, composer pill, session cards, delegate rows):
 *
 *   group/claude-max              → Group Claude Max
 *   anthropic/claude-opus-4.8     → Anthropic Claude Opus 4.8
 *
 * Display-only: reading or toggling it never mutates model context, so it is
 * prompt-cache safe.
 */

import { atom } from 'nanostores'

export const $fullModelNames = atom<boolean>(false)

let fullModelNamesConfigVersion = 0

export function parseFullModelNames(value: unknown): boolean {
  return value === true || value === 'true' || value === 1
}

export function getFullModelNamesConfigVersion(): number {
  return fullModelNamesConfigVersion
}

export function setFullModelNamesFromConfig(value: unknown, version = fullModelNamesConfigVersion): void {
  if (version === fullModelNamesConfigVersion) {
    $fullModelNames.set(parseFullModelNames(value))
  }
}

export function commitFullModelNames(value: boolean): void {
  // A config refresh started before the save can still return the old value.
  fullModelNamesConfigVersion += 1
  $fullModelNames.set(value)
}
