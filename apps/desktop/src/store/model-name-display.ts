/**
 * `display.full_model_names` shows the exact ID, including route, case and
 * suffixes. Off by default, so `group/claude-max` still reads as "Max".
 * Display-only: toggling it never changes the selected model.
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
