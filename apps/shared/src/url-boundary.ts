/**
 * Punctuation that ends a bare URL in prose even with no space before it, for
 * regex character classes. CJK text sets no spaces between a link and the
 * clause around it (`见https://a.com，还有`), so every bare-URL matcher needs
 * these as hard stops. Only clause and bracket punctuation is named: fullwidth
 * letters, digits, `～` and half-width katakana are valid internationalized
 * URL content and stay inside the link.
 *
 * Covers: ideographic space and `、。〃`, CJK brackets `〈〉《》「」『』【】〔〕〖〗〘〙〚〛`,
 * corner quotes `〝〞〟`, typographic quotes and ellipsis `‘’“”…`, fullwidth
 * `！（），．：；？［］｛｝` and half-width `｡｢｣､`.
 */
const URL_PROSE_BOUNDARY =
  '\\u2018\\u2019\\u201C\\u201D\\u2026\\u3000-\\u3003\\u3008-\\u3011\\u3014-\\u301B\\u301D-\\u301F' +
  '\\uFF01\\uFF08\\uFF09\\uFF0C\\uFF0E\\uFF1A\\uFF1B\\uFF1F\\uFF3B\\uFF3D\\uFF5B\\uFF5D\\uFF61-\\uFF64'

/**
 * Lookahead that stops a bare URL at an em dash (one or a run, `—` / `——`)
 * leading into CJK text or prose punctuation: `https://a.com/x—然后`. An em dash followed by anything else stays in
 * the link, because raw `—` occurs in real Latin-script paths, and U+2013 is
 * never a stop (date-range titles such as `2019–20_season`).
 */
const URL_EM_DASH_STOP =
  `(?!\\u2014{1,4}[\\u3040-\\u30FF\\u3400-\\u4DBF\\u4E00-\\u9FFF\\uAC00-\\uD7AF\\uF900-\\uFAFF${URL_PROSE_BOUNDARY}])`

/**
 * A curly quote or apostrophe between two letters belongs to a name
 * (`/wiki/O’Brien`). Only scripts that put spaces between words count, so the
 * closing quote of `“https://a.com/x”然后` still ends the link.
 */
const URL_NAME_QUOTE = '(?<=[A-Za-z\\u00C0-\\u1FFF])[\\u2018\\u2019\\u201C\\u201D](?=[A-Za-z\\u00C0-\\u1FFF])'

/**
 * Regex source for one character of a bare URL, for every surface that links
 * URLs it finds in text. `excluded` is the surface's own stop characters, as
 * character-class source; the prose stops above always apply.
 */
export const bareUrlChar = (excluded: string): string =>
  `(?:${URL_EM_DASH_STOP}[^${excluded}${URL_PROSE_BOUNDARY}]|${URL_NAME_QUOTE})`
