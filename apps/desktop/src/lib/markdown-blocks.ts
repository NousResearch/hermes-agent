import { parseMarkdownIntoBlocks } from '@assistant-ui/react-streamdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import remarkParse from 'remark-parse'
import { unified } from 'unified'

/**
 * Block splitting for the streaming markdown pipeline, without re-lexing the
 * whole message on every token flush.
 *
 * `parseMarkdownIntoBlocks` is a full `marked` lex of the entire text —
 * measured 3.4–9.6ms per call at 64–192KB. During streaming every flush is a
 * new string, so the stock splitter pays that O(full-text) cost ~30×/s on
 * long replies. Two caches remove it:
 *
 * 1. Exact-string cache — a cache hit returns the same block array. This is
 *    identity, not just cost: `parseMarkdownIntoBlocks` builds a fresh array
 *    every call, and Streamdown keys its per-block memos on the array, so a
 *    new array identity for unchanged text makes every Streamdown re-render
 *    itself and re-render every Block under it. Short messages used to skip
 *    the cache on the theory that re-lexing them was cheap — the lex is, but
 *    the churn it caused was not (measured: ~105 self-renders of Streamdown
 *    across five idle tiles in six seconds, cascading into 800 Block renders
 *    with nothing streaming). Every length is cached now; a streaming-only
 *    prefix leaves it once its lineage grows past it (see rememberAppend).
 * 2. Streaming-append cache — when the new text starts with a recently parsed
 *    text (the token-append case), the previous parse's blocks are reused up
 *    to a settled boundary and only the suffix is lexed. The boundary drops
 *    the previous parse's trailing whitespace-only blocks AND its last content
 *    block, because appended text can retroactively change how that last
 *    block parses (open fence, list/table continuation, setext underline, a
 *    lazy blockquote line). Blocks before it are separated by settled blank
 *    lines and cannot be affected. Cross-block reference links are not this
 *    layer's concern: these raw blocks stay exact slices of the text, and
 *    `referenceBlocks` below decorates a copy for rendering.
 *    Verified property: `blocks.join('') === text`, and incremental
 *    output is asserted byte-identical to a full lex in tests across fences,
 *    lists, tables, setext headings, blockquotes, and HTML blocks.
 *    While the last block is a fence still waiting for its closing line, even
 *    that suffix isn't lexed: every appended line is code (see growOpenFence).
 *
 * Any doubt — no prefix match, reconstruction mismatch — falls back to the
 * full lex, i.e. exactly the previous behavior.
 */

const EXACT_CACHE_MAX = 256
const exactCache = new Map<string, { blocks: string[]; settled: boolean }>()

// Streaming messages grow monotonically, and only a handful stream at once
// (main reply + reasoning part, maybe a tile). A tiny ring is enough; each
// entry holds the last parse for one growing text lineage.
const APPEND_CACHE_MAX = 4
const APPEND_CACHE_MIN_LENGTH = 2048
interface AppendEntry {
  blocks: string[]
  /** The fence the last block opened and has not closed, if it is one. */
  fence: OpenFence | null
  text: string
}

interface OpenFence {
  marker: string
  /** Offset of the fence's block in the text. */
  start: number
}

const appendCache: AppendEntry[] = []

// Runs against a whole reply on every flush. Slices compare as whole buffers,
// where startsWith walks the text character by character.
const grewFrom = (text: string, prefix: string): boolean => text.slice(0, prefix.length) === prefix

function rememberAppend(text: string, blocks: string[], fence: OpenFence | null): void {
  if (text.length < APPEND_CACHE_MIN_LENGTH) {
    return
  }

  // Replace the lineage this text grew from (its cached prefix), else push.
  const index = appendCache.findIndex(entry => grewFrom(text, entry.text))

  if (index !== -1) {
    // Another message can still render this prefix. Retain entries seen by a
    // settled surface in the bounded LRU, but drop superseded streaming-only
    // prefixes rather than retaining up to 256 full-length strings per stream.
    const prefix = appendCache[index].text

    if (!exactCache.get(prefix)?.settled) {
      exactCache.delete(prefix)
    }

    appendCache.splice(index, 1)
  }

  appendCache.push({ blocks, fence, text })

  if (appendCache.length > APPEND_CACHE_MAX) {
    appendCache.shift()
  }
}

// A line that may open a link definition: `[label]:` after any quote or list
// markers. Footnote definitions (`[^1]:`) are left alone.
const DEFINITION_LINE_RE = /^((?:[ \t]*(?:>|(?:[-*+]|\d{1,9}[.)])(?=[ \t])))*[ \t]*)\[(?!\^)(?=[^\n]*\]:)/gm
// One UTF-16 unit, like the `[` it stands in for, and no block syntax.
const DEFINITION_MASK = '\uE007'

// The library splitter keeps a reply holding any link definition as one block,
// so that a reference still resolves in Streamdown's per-block render. Here
// `referenceBlocks` owns that instead, so the split must not collapse: a reply
// with one definition would re-parse and re-render whole on every flush. The
// lexer sees each line that may open a definition with its `[` masked. Such a
// line reads as paragraph text, which never splits more finely than the
// definition would, and the blocks are cut from the real text at the same
// offsets. A footnote reply still stays whole, and any line the mask misses
// (a label across lines) leaves the library's whole-reply answer.
function splitKeepingDefinitions(text: string): string[] {
  if (!text.includes(']:')) {
    return parseMarkdownIntoBlocks(text)
  }

  // The lexer folds CRLF itself; fold first so offsets line up.
  const normalized = text.includes('\r') ? text.replace(/\r\n?/g, '\n') : text
  const masked = normalized.replace(DEFINITION_LINE_RE, `$1${DEFINITION_MASK}`)

  if (masked === normalized) {
    return parseMarkdownIntoBlocks(text)
  }

  const blocks: string[] = []
  let offset = 0

  for (const block of parseMarkdownIntoBlocks(masked)) {
    if (!masked.startsWith(block, offset)) {
      return parseMarkdownIntoBlocks(text)
    }

    blocks.push(normalized.slice(offset, offset + block.length))
    offset += block.length
  }

  return offset === masked.length ? blocks : parseMarkdownIntoBlocks(text)
}

// Whitespace `\s` folds but CommonMark labels keep (NBSP, \f, \v, ...).
const NON_COMMONMARK_SPACE_RE = /[^\S\t\n\r ]/

// The splitter drops a definition `marked` deems a duplicate, but `marked`
// folds labels with `\s`, so `[a b]` + `[a\u00a0b]` loses the second, distinct
// definition's text. Only such whitespace makes the two foldings disagree, so
// only then does a split that does not rebuild its input (CRLF aside: the
// splitter normalizes it, as the renderer does) render whole instead.
// The full split the caches reproduce: the library lex, except that a reply
// holding a link definition keeps its blocks (see splitKeepingDefinitions).
export function splitFaithfully(text: string): string[] {
  const blocks = splitKeepingDefinitions(text)

  if (!NON_COMMONMARK_SPACE_RE.test(text) || blocks.join('') === text.replace(/\r\n?/g, '\n')) {
    return blocks
  }

  return [text]
}

// The opening line of a fence as `marked` reads it. The line must be complete:
// a backtick still to come in the info string would mean it is not a fence.
const FENCE_OPEN_RE = /^ {0,3}(?:(`{3,})[^`\n]*|(~{3,})[^\n]*)\n/

function openFenceAtEnd(text: string, blocks: string[]): OpenFence | null {
  const last = blocks.at(-1) ?? ''
  const open = FENCE_OPEN_RE.exec(last)
  const start = text.length - last.length

  // The lexer normalizes some input (CRLF); offsets only hold when it did not.
  if (!open || !text.startsWith(last, start)) {
    return null
  }

  const marker = open[1] ?? open[2]
  const close = new RegExp(`^ {0,3}${marker}${marker[0]}*[ \\t]*$`, 'm')

  return close.test(last.slice(open[0].length)) ? null : { marker, start }
}

/**
 * The next parse when `text` only adds code to the open fence that ends
 * `entry`, or null when the lexer has to decide. Nothing but a closing line can
 * end the fence, so an addition without the marker extends the last block and
 * leaves the others alone. The addition is read from the start of its line,
 * where a marker may already be partly written.
 */
function growOpenFence(entry: AppendEntry, text: string): null | string[] {
  if (!entry.fence) {
    return null
  }

  const added = text.slice(entry.text.lastIndexOf('\n') + 1)

  // `[^` could be a footnote and CR gets normalized; both are decided on the
  // whole text, wherever they appear.
  if (added.includes(entry.fence.marker) || added.includes('[^') || added.includes('\r')) {
    return null
  }

  return [...entry.blocks.slice(0, -1), text.slice(entry.fence.start)]
}

function lexIncrementally(entry: AppendEntry, text: string): null | string[] {
  // Settled boundary: drop the last TWO content blocks (skipping any
  // whitespace-only blocks around them). Dropping only the single last content
  // block is unsound: appended text can retroactively merge the previous
  // parse's last two blocks into one. The trigger is a trailing Setext
  // underline — `marked` only treats `-`/`=` as an underline for the paragraph
  // ABOVE it, so a settled `"#e\n5\n-"` lexes as ["#e\n", "5\n-"], but growing
  // the tail to `"#e\n5\n-p2=kj:c"` collapses both into one paragraph. The
  // block before the last is the deepest an append can reach (the underline
  // consumes exactly one preceding block), so re-lexing the last two is safe;
  // earlier blocks are fenced off by settled blank lines. join('') === text
  // still holds either way, so the reconstruction check below can't catch this.
  let keep = entry.blocks.length

  for (let dropped = 0; dropped < 2 && keep > 0; dropped += 1) {
    while (keep > 0 && !entry.blocks[keep - 1].trim()) {
      keep -= 1
    }

    if (keep > 0) {
      keep -= 1
    }
  }

  if (keep === 0) {
    return null
  }

  const settled = entry.blocks.slice(0, keep)
  let settledLength = 0

  for (const block of settled) {
    // The splitter may normalize CRLF. Check each actual block against the
    // input before reusing offsets, without joining the whole prefix per tick.
    if (!text.startsWith(block, settledLength)) {
      return null
    }
    settledLength += block.length
  }

  // Defensive bounds check — line 78 already proved `text.startsWith(entry.text)`,
  // so any prefix of `entry.text` up to `settledLength` matches `text` without
  // slicing and re-scanning the entire settled prefix.
  if (settledLength > entry.text.length) {
    return null
  }

  return [...settled, ...splitFaithfully(text.slice(settledLength))]
}

export function parseMarkdownIntoBlocksCached(markdown: string, streaming = true): string[] {
  try {
    return parseMarkdownIntoBlocksCachedUnsafe(markdown, streaming)
  } catch {
    // A message that the markdown lexer cannot parse must never take the whole
    // thread down: MessageRenderBoundary re-throws non-transient errors to the
    // root boundary, which blanks the entire transcript. Fall back to the raw
    // text as a single block so the message stays visible (join(blocks) ===
    // markdown still holds). Drop any partial cache entry the failed lex may
    // have left behind so a retry is not served stale data. See #80621.
    exactCache.delete(markdown)

    return [markdown]
  }
}

function parseMarkdownIntoBlocksCachedUnsafe(markdown: string, streaming: boolean): string[] {
  const hit = exactCache.get(markdown)

  if (hit) {
    // Refresh recency (Map iteration order is insertion order).
    hit.settled ||= !streaming
    exactCache.delete(markdown)
    exactCache.set(markdown, hit)

    return hit.blocks
  }

  const entry = appendCache.find(cached => markdown.length > cached.text.length && grewFrom(markdown, cached.text))
  const grown = entry && growOpenFence(entry, markdown)
  const blocks = grown ?? (entry && lexIncrementally(entry, markdown)) ?? splitFaithfully(markdown)

  rememberAppend(markdown, blocks, grown ? (entry?.fence ?? null) : openFenceAtEnd(markdown, blocks))
  exactCache.set(markdown, { blocks, settled: !streaming })

  if (exactCache.size > EXACT_CACHE_MAX) {
    exactCache.delete(exactCache.keys().next().value as string)
  }

  return blocks
}

/**
 * Cross-block reference links. Streamdown renders every block as its own
 * Markdown document, so `[manual][3]` in one paragraph and `[3]: url` in a
 * later block would paint as literal brackets. `referenceBlocks` returns the
 * blocks to RENDER: each block that uses a definition living in another block
 * gets just those definitions appended (a definition paints nothing). The raw
 * split above is untouched, so its cache and `join('') === text` hold.
 *
 * Definitions are read with the renderer's own parser (GFM + math), so a
 * `[x]: url` line inside fenced code, an HTML block or display math is not a
 * definition and never travels. Footnotes are GFM footnote nodes, not
 * definitions, and the splitter already keeps a reply with footnotes whole.
 * An appended definition is kept only when the decorated block parses it as a
 * top-level definition (never swallowed by an open fence, HTML or math block)
 * AND the block's parse actually resolves a reference with it; anything else
 * leaves the block byte-identical. Hrefs still come out of the normal link
 * pipeline (`linkSafety`, `MarkdownLink`), so no destination bypasses it.
 */

export const referenceParser = unified()
  .use(remarkParse)
  .use(remarkGfm)
  .use(remarkMath, { singleDollarTextMath: true })
  .freeze()
type ReferenceRoot = ReturnType<typeof referenceParser.parse>
type ReferenceNode = ReferenceRoot | ReferenceRoot['children'][number]

// A definition needs `]:`; a block without one costs no parse.
const DEFINITION_HINT_RE = /\]:/
// Bracketed spans a reference could name; CommonMark caps labels at 999.
const BRACKET_LABEL_RE = /\[((?:[^[\]\\]|\\.){1,999})\]/g
// Blockquote markers (nested, or under a list indent) opening a continuation line.
const QUOTE_CONTINUATION_RE = /([\n\r])(?:[\t ]*>)+/g

// CommonMark label matching, the renderer's `normalizeIdentifier` exactly:
// collapse and trim ASCII whitespace only, then case-fold. `\s` and `trim()`
// also eat NBSP and other Unicode spaces, which CommonMark keeps significant,
// so `[a\u00a0b]` and `[a b]` (or `[\u00a0a]` and `[a]`) are distinct labels.
function normalizeLabel(label: string): string {
  return label
    .replace(/[\t\n\r ]+/g, ' ')
    .replace(/^ | $/g, '')
    .toLowerCase()
    .toUpperCase()
}

function walk(node: ReferenceNode, onNode: (node: ReferenceNode) => void): void {
  onNode(node)

  if ('children' in node) {
    for (const child of node.children) {
      walk(child, onNode)
    }
  }
}

// Re-serialized from the parsed node (not sliced), so a definition nested in
// a list or quote travels without its container markers. Escaping keeps the
// parsed destination and title byte-for-byte on the re-parse. `label` is the
// node's identifier, already whitespace-normalized by the renderer; it is
// emitted as-is so non-ASCII spaces (NBSP) still match their references.
function definitionSource(label: string, url: string, title: null | string | undefined): string {
  const destination = `<${url.replace(/[\\<>&]/g, '\\$&')}>`
  const suffix = title == null ? '' : ` "${title.replace(/[\\"&]/g, '\\$&')}"`

  return `[${label}]: ${destination}${suffix}`
}

interface BlockReferenceInfo {
  /** Normalized label → definition source, first definition wins. */
  definitions: Map<string, string>
  /** Normalized bracketed labels the block could reference. */
  labels: Set<string>
}

/**
 * LRU bounded by retained characters, not entry count. A streaming tick walks
 * every block of the message in order, and a count-bounded LRU smaller than
 * the block count evicts each entry just before it is read again: past ~256
 * borrowing paragraphs every tick re-parsed every block (#170322). A char
 * budget holds any realistic message whole while still capping memory; one
 * entry over the whole budget is simply not cached.
 */
class CharBudgetCache<V> {
  private readonly entries = new Map<string, { value: V; weight: number }>()
  private used = 0

  constructor(private readonly budget: number) {}

  get(key: string): undefined | V {
    const entry = this.entries.get(key)

    if (!entry) {
      return undefined
    }

    this.entries.delete(key)
    this.entries.set(key, entry)

    return entry.value
  }

  set(key: string, value: V, weight: number): void {
    const previous = this.entries.get(key)

    if (previous) {
      this.entries.delete(key)
      this.used -= previous.weight
    }

    if (weight > this.budget) {
      return
    }

    this.entries.set(key, { value, weight })
    this.used += weight

    for (const [oldest, entry] of this.entries) {
      if (this.used <= this.budget) {
        break
      }

      this.entries.delete(oldest)
      this.used -= entry.weight
    }
  }
}

// ~4 MB of UTF-16 each: thousands of long paragraphs, twice over (the
// preprocess pass and the render pass split different texts).
const REFERENCE_CACHE_CHAR_BUDGET = 2_000_000

const blockInfoCache = new CharBudgetCache<BlockReferenceInfo>(REFERENCE_CACHE_CHAR_BUDGET)

// Keyed by the block; the value remembers which definition sources it was
// decorated with, so a changed or moved definition never serves a stale block.
const decoratedCache = new CharBudgetCache<{ candidates: string; result: string }>(REFERENCE_CACHE_CHAR_BUDGET)
const referenceBlocksCache = new WeakMap<readonly string[], string[]>()

function blockReferenceInfo(block: string): BlockReferenceInfo {
  const cached = blockInfoCache.get(block)

  if (cached) {
    return cached
  }

  const definitions = new Map<string, string>()

  if (DEFINITION_HINT_RE.test(block)) {
    walk(referenceParser.parse(block), node => {
      if (node.type !== 'definition') {
        return
      }

      // The display label decodes entities and escapes that distinguish reference IDs.
      const key = normalizeLabel(node.identifier)

      if (key && !definitions.has(key)) {
        definitions.set(key, definitionSource(node.identifier, node.url, node.title))
      }
    })
  }

  const labels = new Set<string>()

  for (const match of block.matchAll(BRACKET_LABEL_RE)) {
    const key = normalizeLabel(match[1])

    if (key) {
      labels.add(key)
    }

    // In a blockquote a wrapped label's continuation markers are not part of
    // it: the parser reads `[user\n> guide]` as `USER GUIDE`. Keep both keys;
    // decorateBlock appends only what the block's own parse really uses.
    if (/[\n\r]/.test(match[1])) {
      const unquoted = normalizeLabel(match[1].replace(QUOTE_CONTINUATION_RE, '$1'))

      if (unquoted) {
        labels.add(unquoted)
      }
    }
  }

  const info = { definitions, labels }
  let weight = block.length

  for (const source of definitions.values()) {
    weight += source.length
  }

  blockInfoCache.set(block, info, weight)

  return info
}

// The block plus only the candidate definitions its parse really uses, or the
// block itself when none survive the structural check.
function decorateBlock(block: string, candidates: string[]): string {
  const joined = candidates.join('\n')
  const cached = decoratedCache.get(block)

  if (cached?.candidates === joined) {
    return cached.result
  }

  const separator = block.endsWith('\n\n') ? '' : block.endsWith('\n') ? '\n' : '\n\n'
  const trial = `${block}${separator}${joined}\n`

  const root = referenceParser.parse(trial)
  const tail = root.children.slice(-candidates.length)
  let result = block

  // Every appended line must read as a top-level definition; otherwise the
  // block's end swallowed them (open fence, HTML, math) and they stay out.
  if (tail.length === candidates.length && tail.every(node => node.type === 'definition')) {
    const used = new Set<string>()

    for (const node of root.children.slice(0, -candidates.length)) {
      walk(node, child => {
        if (child.type === 'linkReference' || child.type === 'imageReference') {
          used.add(child.identifier)
        }
      })
    }

    const needed = candidates.filter((_, index) => used.has((tail[index] as { identifier: string }).identifier))

    if (needed.length > 0) {
      result = `${block}${separator}${needed.join('\n')}\n`
    }
  }

  // The result shares the block's characters only when undecorated.
  decoratedCache.set(
    block,
    { candidates: joined, result },
    block.length + joined.length + (result === block ? 0 : result.length)
  )

  return result
}

function referenceBlocksUnsafe(raw: readonly string[]): string[] {
  const infos = raw.map(blockReferenceInfo)
  const owners = new Map<string, { index: number; source: string }>()

  for (const [index, info] of infos.entries()) {
    for (const [key, source] of info.definitions) {
      // A local definition wins over an appended one. Let the whole-document
      // parser enforce first-definition precedence when blocks disagree.
      const prior = owners.get(key)
      if (prior && prior.source !== source) {
        return [raw.join('')]
      }
      if (!prior) {
        owners.set(key, { index, source })
      }
    }
  }

  if (owners.size === 0) {
    return raw as string[]
  }

  let decorated: null | string[] = null

  infos.forEach((info, index) => {
    const candidates: string[] = []

    for (const key of info.labels) {
      const owner = owners.get(key)

      // A block's own definition already resolves inside it.
      if (owner && owner.index !== index && !info.definitions.has(key)) {
        candidates.push(owner.source)
      }
    }

    if (candidates.length === 0) {
      return
    }

    const block = decorateBlock(raw[index], candidates)

    if (block !== raw[index]) {
      decorated ??= [...raw]
      decorated[index] = block
    }
  })

  return decorated ?? (raw as string[])
}

/**
 * Blocks to render for a raw split: the same array when no block borrows a
 * definition, else a copy where borrowing blocks carry the definitions they
 * use. Memoized on the raw array's identity, which the split caches keep
 * stable, so an unchanged message keeps an unchanged block array.
 */
export function referenceBlocks(raw: string[]): string[] {
  if (raw.length < 2) {
    return raw
  }

  const hit = referenceBlocksCache.get(raw)

  if (hit) {
    return hit
  }

  let blocks: string[]

  try {
    blocks = referenceBlocksUnsafe(raw)
  } catch {
    blocks = raw
  }

  referenceBlocksCache.set(raw, blocks)

  return blocks
}
