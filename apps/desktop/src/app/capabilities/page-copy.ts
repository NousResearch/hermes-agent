import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

/** The redesigned Capabilities heading's description (Figma 919:9095). */
// What the page is, then the hand-off to one agent's switches: the sentence is split around the
// inline "Agent settings" link, so each locale supplies what surrounds it.
const DESCRIPTION: { en: readonly [what: string, before: string, after: string] } = {
  en: [
    'Everything Hermes can use: what exists, what’s allowed, and what’s signed in.',
    ' To turn something on or off for one agent, open ',
    '.'
  ]
}

export interface CapabilitiesPageCopy {
  what: string
  /** Text before the inline "Agent settings" link; absent where the switches are on this page. */
  beforeAgentSettings?: string
  /** Text after the link (the sentence's full stop, or its locale's equivalent). */
  afterAgentSettings?: string
}

export const capabilitiesPageDescription = redesignCopy('capabilitiesPage', DESCRIPTION)

export function useCapabilitiesPageCopy(managedHere = false): CapabilitiesPageCopy {
  const { locale } = useI18n()
  const [what, before, after] = capabilitiesPageDescription(locale)

  return managedHere ? { what } : { what, beforeAgentSettings: before, afterAgentSettings: after }
}
