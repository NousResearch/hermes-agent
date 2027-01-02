// Theme constants shared by the chat code-block renderer
// (shiki-highlighter.tsx), the lazy highlighter chunk (shiki-block.tsx,
// highlight-engine.ts) and the inline diff renderer. Kept in their own
// dependency-free module so the entry bundle can compute highlight-cache keys
// without importing the highlighter.

// `github-dark-dimmed` is GitHub's lower-contrast dark palette — the vivid
// `github-dark-default` tokens read harsh at our small code size. Shared by the
// inline diff renderer too (see diff-lines.tsx) so code + diffs match.
export const SHIKI_THEME = { dark: 'github-dark-dimmed', light: 'github-light-default' } as const

/** A dark/light pair of theme names that highlight-engine.ts bundles. */
export interface HighlightTheme {
  dark: string
  light: string
}

/** The file preview and its editor: the palette `code-editor-theme.ts` is built from. */
export const SOURCE_VIEW_THEME = { dark: 'github-dark-default', light: 'github-light-default' } as const

/**
 * Cache-key scope for the content-addressed highlight cache. Bump it whenever
 * the rendering (highlighter, themes) changes: a key must never produce a
 * different DOM than the one it was computed with.
 */
const SHIKI_HIGHLIGHT_SCOPE = 'hermes-highlights-v1'

/**
 * Cache scope for one theme pair. Part of the highlight-cache key: a block
 * highlighted under a different theme is a different render.
 */
export function highlightScope(theme: HighlightTheme): string {
  return `${SHIKI_HIGHLIGHT_SCOPE}:${theme.dark}:${theme.light}`
}

const MAX_HIGHLIGHT_CHARS = 150_000
const MAX_HIGHLIGHT_LINES = 3_000

/** Code too large to color without blocking the window: callers render it plain. */
export function exceedsHighlightBudget(code: string): boolean {
  if (code.length > MAX_HIGHLIGHT_CHARS) {
    return true
  }

  let lines = 1
  let idx = code.indexOf('\n')

  while (idx !== -1) {
    if ((lines += 1) > MAX_HIGHLIGHT_LINES) {
      return true
    }

    idx = code.indexOf('\n', idx + 1)
  }

  return false
}
