// `@tailwindcss/typography` emits `:not(:where([class~=not-prose],[class~=not-prose] *))`
// on every prose rule. In Blink, a `[class~=...] *` selector puts the `class`
// attribute into the whole-subtree invalidation set, so mutating even an unused
// class on an ancestor (e.g. `body` or a layout wrapper) restyles every descendant.
// `.not-prose` has identical HTML matching semantics without poisoning `[class]`.
export function rewriteNotProseSelector() {
  return {
    enforce: 'post' as const,
    generateBundle(
      _options: unknown,
      bundle: Record<string, { fileName: string; source?: string | Uint8Array; type: string }>
    ) {
      for (const asset of Object.values(bundle)) {
        if (asset.type !== 'asset' || !asset.fileName.endsWith('.css') || typeof asset.source !== 'string') {
          continue
        }

        if (asset.source.includes('not-prose')) {
          asset.source = asset.source
            .replaceAll('[class~=not-prose]', '.not-prose')
            .replaceAll('[class~="not-prose"]', '.not-prose')
            .replaceAll("[class~='not-prose']", '.not-prose')
        }
      }
    },
    name: 'hermes:rewrite-not-prose-selector'
  }
}
