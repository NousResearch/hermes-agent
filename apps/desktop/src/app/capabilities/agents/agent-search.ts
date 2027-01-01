import type { CatalogEntry } from '../catalog/catalog-data'

const words = (text: string): string[] => text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []
const hasPrefix = (words: string[], term: string) => words.some(word => word.startsWith(term))

/** Rank only the supplied cards, keeping the chosen sort within each tier. Recipe IDs and
 * example prompts aren't discovery labels and can point at entirely different names. */
export function searchAgents(entries: CatalogEntry[], query: string): CatalogEntry[] {
  const tokens = query.toLowerCase().match(/@?[\p{L}\p{N}]+/gu) ?? []
  const handles = tokens.filter(token => token.startsWith('@')).map(token => token.slice(1))
  const terms = tokens.filter(token => !token.startsWith('@'))
  const candidates = handles.length
    ? entries.filter(entry => {
        const author = entry.author.toLowerCase().replace(/^@/, '')
        return handles.every(handle => author.startsWith(handle))
      })
    : entries

  if (!terms.length) {
    return candidates
  }

  const phrase = terms.join(' ')
  const exact: CatalogEntry[] = []
  const categoryPrefix: CatalogEntry[] = []
  const prefix: CatalogEntry[] = []
  const title: CatalogEntry[] = []
  const metadata: CatalogEntry[] = []
  const descriptive: CatalogEntry[] = []

  for (const entry of candidates) {
    const name = words(entry.name)
    const label = name.join(' ')
    if (label === phrase) {
      exact.push(entry)
    } else if (label.startsWith(phrase)) {
      // A matching category distinguishes equally good title prefixes.
      const group = words(entry.categoryLabel).join(' ').startsWith(phrase) ? categoryPrefix : prefix
      group.push(entry)
    } else if (terms.every(term => hasPrefix(name, term))) {
      title.push(entry)
    } else {
      const fields = words(`${entry.categoryLabel} ${entry.searchMetadata}`)
      const remaining = terms.filter(term => !hasPrefix(name, term) && !hasPrefix(fields, term))
      if (!remaining.length) {
        metadata.push(entry)
      } else if (remaining.every(term => term.length >= 3)) {
        // Short prefixes are useful in labels but far too common in prose.
        const prose = words(`${entry.description} ${entry.overview}`)
        if (remaining.every(term => hasPrefix(prose, term))) {
          descriptive.push(entry)
        }
      }
    }
  }

  return exact.concat(categoryPrefix, prefix, title, metadata, descriptive)
}
