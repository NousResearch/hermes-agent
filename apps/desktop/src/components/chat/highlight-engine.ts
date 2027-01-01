/**
 * The renderer's syntax highlighter: one small synchronous WebAssembly lexer
 * (`@pierre/highlights`, ~80 languages) with the GitHub themes the app uses.
 * Reached only through dynamic imports (`shiki-block.tsx`, the diff
 * renderers), so it stays off the cold-start path.
 *
 * Output keeps the markup the app's CSS targets: `pre.shiki > code`, one
 * `span.line` per source line, inline `light-dark()` colors that follow the
 * document `color-scheme`.
 */
import { codeToTokens, isSupportedLanguage, type Lang, type ThemedToken, type TokensResult } from '@pierre/highlights'
import githubDarkDefault from '@pierre/highlights/themes/github-dark-default'
import githubDarkDimmed from '@pierre/highlights/themes/github-dark-dimmed'
import githubLightDefault from '@pierre/highlights/themes/github-light-default'

import { type HighlightTheme, SHIKI_THEME } from '@/components/chat/shiki-config'

export type { ThemedToken }

const THEMES: Record<string, typeof githubDarkDimmed> = {
  'github-dark-default': githubDarkDefault,
  'github-dark-dimmed': githubDarkDimmed,
  'github-light-default': githubLightDefault
}

function themeNamed(name: string, fallback: string) {
  return THEMES[name] ?? THEMES[fallback]
}

/**
 * Languages the app names (fences, `shikiLanguageForFilename`) that the lexer
 * has no grammar for, mapped to the closest grammar it has: env files and fish
 * read as shell (`KEY=value`, `#` comments, quotes, `$VAR`), ini as TOML
 * (`[section]`, `key = value`). `.conf` stays plain: nginx, systemd and ssh
 * configs share the extension and are not ini.
 */
const LEXER_FALLBACK: Record<string, Lang> = {
  cfg: 'toml',
  dotenv: 'bash',
  env: 'bash',
  fish: 'bash',
  ini: 'toml'
}

/** A language with neither a grammar nor a fallback renders as plain text. */
function lexerLanguage(language: string): Lang {
  const lang = language.toLowerCase()

  if (isSupportedLanguage(lang)) {
    return lang
  }

  return LEXER_FALLBACK[lang] ?? 'text'
}

/**
 * Colored tokens a single line keeps. Each token is an element, and a generated page can hold a whole
 * library or a base64 asset in one line: hundreds of thousands of elements in one line box freeze the
 * renderer. Hand-written lines stay far below this.
 */
const MAX_LINE_TOKENS = 1_000

/** Joins a line's tokens past the limit into one uncolored token, so its text stays complete. */
function capLine(line: ThemedToken[]): ThemedToken[] {
  if (line.length <= MAX_LINE_TOKENS) {
    return line
  }

  const rest = line.slice(MAX_LINE_TOKENS)

  return [
    ...line.slice(0, MAX_LINE_TOKENS),
    { content: rest.map(token => token.content).join(''), offset: rest[0]!.offset }
  ]
}

/** Tokens per line in one theme (`theme` is a theme name such as SHIKI_THEME.dark). */
export function highlightTokens(code: string, language: string, theme: string): ThemedToken[][] {
  return codeToTokens(code, { lang: lexerLanguage(language), theme: themeNamed(theme, SHIKI_THEME.dark) }).tokens.map(
    capLine
  )
}

/** Tokens colored for both themes: each token's CSS is in `htmlStyle`. */
export function highlightDualTokens(code: string, language: string, theme: HighlightTheme = SHIKI_THEME): TokensResult {
  const result = codeToTokens(code, {
    lang: lexerLanguage(language),
    themes: { light: themeNamed(theme.light, SHIKI_THEME.light), dark: themeNamed(theme.dark, SHIKI_THEME.dark) },
    defaultColor: 'light-dark()'
  })

  return { ...result, tokens: result.tokens.map(capLine) }
}

function escapeHtml(text: string): string {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')
}

/** Inline CSS for a token's `htmlStyle` map (color, font-style, font-weight). */
function tokenCss(token: ThemedToken): string {
  return Object.entries(token.htmlStyle ?? {})
    .map(([property, value]) => `${property}:${value}`)
    .join(';')
}

function tokenHtml(token: ThemedToken): string {
  const css = tokenCss(token)
  const content = escapeHtml(token.content)

  return css ? `<span style="${escapeHtml(css)}">${content}</span>` : content
}

/** Highlighted `pre.shiki` HTML for a code block. */
export function highlightToHtml(language: string, code: string, theme: HighlightTheme = SHIKI_THEME): string {
  const { fg, tokens } = highlightDualTokens(code, language, theme)
  const color = fg ? `;color:${escapeHtml(fg)}` : ''

  const lines = tokens.map(line => `<span class="line">${line.map(tokenHtml).join('')}</span>`).join('\n')

  return `<pre class="shiki" style="background-color:transparent;margin:0${color}"><code>${lines}</code></pre>`
}
