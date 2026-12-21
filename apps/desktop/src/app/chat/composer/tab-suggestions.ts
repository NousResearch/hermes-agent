import { registry } from '@/contrib/registry'
import { sanitizeComposerInput } from '@/lib/composer-input-sanitize'

import { COMPOSER_AREAS, type ComposerTabSuggestions } from './contrib'

export interface TabSelection {
  owner: object
  sessionId: string
  key: string
  index: number
  text: string
}

/** null leaves Tab to the browser. An empty text explicitly deselects the last choice. */
export function nextTabSelection(
  sessionId: string,
  draft: string,
  previous: TabSelection | null,
  reverse: boolean
): TabSelection | null {
  if (draft && (previous?.sessionId !== sessionId || previous.text !== draft)) {
    return null
  }

  for (const owner of registry.getArea(COMPOSER_AREAS.tabSuggestions)) {
    try {
      const provider = owner.data as ComposerTabSuggestions | undefined
      const offer = provider?.resolve?.()
      if (!offer || offer.sessionId !== sessionId || typeof offer.key !== 'string' || !Array.isArray(offer.options)) {
        continue
      }
      const options = offer.options
        .filter((s): s is string => typeof s === 'string' && !!s.trim())
        .map(sanitizeComposerInput)
      if (!options.length) {
        continue
      }
      const sameOffer = previous?.sessionId === sessionId && previous.owner === owner && previous.key === offer.key
      let index = reverse ? options.length - 1 : 0
      if (draft) {
        if (!sameOffer || options[previous.index] !== draft) {
          return null
        }
        index = previous.index + (reverse ? -1 : 1)
      } else if (sameOffer && previous.text === '' && previous.index < 0 === reverse) {
        // Continuing past an empty boundary moves focus. Reversing re-enters the list.
        return null
      }
      return { owner, sessionId, key: offer.key, index, text: options[index] ?? '' }
    } catch (error) {
      console.warn('Composer Tab suggestion provider failed', owner.id, error)
    }
  }
  return null
}
