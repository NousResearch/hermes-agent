/**
 * A Markdown reply as one line of plain text, for a preview that is not rendered (an Inbox row): the
 * words stay, the syntax goes. `**Dana**: sign by **5pm**` reads `Dana: sign by 5pm`, never the stars.
 * The input may already be flattened to one line (a stored preview), so nothing relies on newlines
 * to end a construct, and code is literal: `__init__` keeps its underscores.
 */
export function markdownPreviewText(markdown: string): string {
  const code: string[] = []

  const prose = markdown
    // A fence marker and the language word right after it; the fenced text itself stays.
    .replace(/```(?:[\w+-]+(?=\s))?/g, ' ')
    .replace(/`([^`]*)`/g, (_match, span: string) => `\uE000${code.push(span) - 1}\uE000`)
    .replace(/(^|\n)\s{0,3}(?:#{1,6}\s+|>\s?|[-*+]\s+(?:\[[ xX]\]\s+)?|\d+[.)]\s+)/g, '$1')
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/(\*\*|__|~~)(?=\S)([\s\S]*?\S)\1/g, '$2')
    .replace(/(^|[^\w*])[*_](?=\S)([^*_\n]*?\S)[*_](?![\w*])/g, '$1$2')

  return prose
    .replace(/\uE000(\d+)\uE000/g, (_match, index: string) => code[Number(index)] ?? '')
    .replace(/\s+/g, ' ')
    .trim()
}
