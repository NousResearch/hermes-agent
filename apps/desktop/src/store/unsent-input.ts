/**
 * Input that exists only in this page's memory: a composer's attachments (a long paste is one) and
 * an unsent inline message edit. Typed draft text is saved and survives a reload; these do not (only
 * the native app can attach a draft's files again, `composer-draft-attachments.ts`), so
 * nothing may reload the page by itself while one is held (store/new-version.ts).
 */
const holders = new Set<() => boolean>()

/** `holds` is asked at the moment a reload is considered. Returns the unregister. */
export function trackUnsentInput(holds: () => boolean): () => void {
  holders.add(holds)

  return () => {
    holders.delete(holds)
  }
}

export const holdsUnsentInput = (): boolean => [...holders].some(holds => holds())
