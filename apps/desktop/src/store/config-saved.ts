import { atom } from 'nanostores'

/** Bumped when a surface outside the Settings overlay saves config.yaml, so the shell re-reads the
 *  config its live stores mirror, as closing over Settings' own `onConfigSaved` does. */
export const $configSaved = atom(0)

export function announceConfigSaved(): void {
  $configSaved.set($configSaved.get() + 1)
}
