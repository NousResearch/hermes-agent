import { parseMarkdownIntoBlocks } from '@assistant-ui/react-streamdown'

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
 *    lines and cannot be affected. Cross-block reference links can't regress:
 *    Streamdown renders each block as an independent markdown document
 *    already. Verified property: `blocks.join('') === text`, and incremental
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

// marked normalizes line endings before returning token.raw. Restore them
// before each block is parsed: code payloads and append-cache offsets depend
// on the original source. If a lexer transform isn't just EOLs, parse the
// unsplit document rather than match positions against different text.
function lexBlocks(text: string): string[] {
  const blocks = parseMarkdownIntoBlocks(text)
  if (!text.includes('\r')) {
    return blocks
  }
  if (blocks.join('') !== text.replace(/\r\n?/g, '\n')) {
    return [text]
  }
  const endings = text.matchAll(/\r\n?|\n/g)
  return blocks.map(block => block.replace(/\n/g, () => endings.next().value?.[0] ?? '\n'))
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
    settledLength += block.length
  }

  // Defensive bounds check — line 78 already proved `text.startsWith(entry.text)`,
  // so any prefix of `entry.text` up to `settledLength` matches `text` without
  // slicing and re-scanning the entire settled prefix.
  if (settledLength > entry.text.length) {
    return null
  }

  return [...settled, ...lexBlocks(text.slice(settledLength))]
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
  const blocks = grown ?? (entry && lexIncrementally(entry, markdown)) ?? lexBlocks(markdown)

  rememberAppend(markdown, blocks, grown ? (entry?.fence ?? null) : openFenceAtEnd(markdown, blocks))
  exactCache.set(markdown, { blocks, settled: !streaming })

  if (exactCache.size > EXACT_CACHE_MAX) {
    exactCache.delete(exactCache.keys().next().value as string)
  }

  return blocks
}
