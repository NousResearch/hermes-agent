import { Codecs, persistentAtom } from '@/lib/persisted'

// About one line of the editor: a smaller limit could hide the line being typed.
const COMPOSER_INPUT_MAX_MIN = 24
/** The largest limit the preference stores; the grip never offers more. */
export const COMPOSER_INPUT_MAX_CEILING = 2000

export function clampComposerInputMax(value: number): number {
  return Math.round(Math.min(COMPOSER_INPUT_MAX_CEILING, Math.max(COMPOSER_INPUT_MAX_MIN, value)))
}

function sanitize(value: unknown): null | number {
  return typeof value === 'number' && Number.isFinite(value) ? clampComposerInputMax(value) : null
}

/** The tallest the composer's editor may grow, in CSS pixels, set with the grip on the card's top
 *  edge (app/redesign/composer-height-handle.tsx). A ceiling, not a height: the editor still starts
 *  small and grows with the draft; past this it scrolls inside. Null keeps the shell's own cap
 *  (portal-composer.css). Stored in this renderer's localStorage, so it is per app/browser origin:
 *  not a machine-wide UI preference (`lib/ui-preferences/keys.ts` does not list it) and not per
 *  Hermes profile. Each card still holds it to the room its own stage leaves. */
export const $composerInputMax = persistentAtom<null | number>(
  'hermes.desktop.composerInputMax',
  null,
  Codecs.json(sanitize)
)
