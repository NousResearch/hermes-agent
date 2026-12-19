// Flatten a catalog into its sorted dotted leaf keys, and index what a
// translation may interpolate at each key. Shared by the `_keys.tui.json` /
// `_placeholders.tui.json` emitter and its test.

import { isRecord } from './merge.js'

export function flattenKeys(tree: unknown, prefix = ''): string[] {
  if (!isRecord(tree)) {
    return prefix ? [prefix] : []
  }

  const out: string[] = []

  for (const [key, value] of Object.entries(tree)) {
    const path = prefix ? `${prefix}.${key}` : key

    if (isRecord(value)) {
      out.push(...flattenKeys(value, path))
    } else {
      out.push(path)
    }
  }

  return out.sort()
}

const BRACE_TOKEN = /\{([A-Za-z0-9_]+)\}/g

export interface PlaceholderIndex {
  /** Function leaves: a pack string overriding one is filled with positional
   *  `{0}`, `{1}` call arguments (`formatPositional`). */
  positional: string[]
  /** String leaves whose English text carries `{name}` tokens; any other
   *  string leaf renders a `{token}` verbatim. */
  named: Record<string, string[]>
}

/** What a pack string may interpolate per key. Mirrors `placeholderIndex` in
 *  apps/desktop/scripts/i18n-keys.mjs. */
export function placeholderIndex(
  tree: unknown,
  prefix = '',
  index: PlaceholderIndex = { positional: [], named: {} }
): PlaceholderIndex {
  if (!isRecord(tree)) {
    return index
  }

  for (const [key, value] of Object.entries(tree)) {
    const path = prefix ? `${prefix}.${key}` : key

    if (isRecord(value)) {
      placeholderIndex(value, path, index)
    } else if (typeof value === 'function') {
      index.positional.push(path)
    } else if (typeof value === 'string') {
      const names = [...new Set(Array.from(value.matchAll(BRACE_TOKEN), match => match[1]!))].sort()

      if (names.length) {
        index.named[path] = names
      }
    }
  }

  return index
}
