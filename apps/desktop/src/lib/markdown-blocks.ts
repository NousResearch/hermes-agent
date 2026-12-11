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
 *
 * Any doubt — no prefix match, reconstruction mismatch — falls back to the
 * full lex, i.e. exactly the previous behavior.
 */

const EXACT_CACHE_MAX = 256
const STREAMING_CACHE_MAX = 64
// Keep settled parses isolated from streaming prefixes so bursts across many
// concurrent streams cannot evict settled messages and break Streamdown's
// per-block memoization.
const settledCache = new Map<string, string[]>()
const streamingCache = new Map<string, string[]>()

// Streaming messages grow monotonically. Size the lineage ring for concurrent
// multi-session streaming (e.g. 10+ sessions each streaming reasoning + answer
// text) so lineages do not evict each other between flushes and fall back to
// full-text lexing.
const APPEND_CACHE_MAX = 32
const APPEND_CACHE_MIN_LENGTH = 2048
const appendCache: { blocks: string[]; text: string }[] = []

function setBoundedLru(cache: Map<string, string[]>, key: string, blocks: string[], max: number): void {
  cache.delete(key)
  cache.set(key, blocks)

  if (cache.size > max) {
    cache.delete(cache.keys().next().value as string)
  }
}

function rememberAppend(text: string, blocks: string[]): void {
  if (text.length < APPEND_CACHE_MIN_LENGTH) {
    return
  }

  // Replace the lineage this text grew from (its cached prefix), else push.
  const index = appendCache.findIndex(entry => text.startsWith(entry.text))

  if (index !== -1) {
    // Drop the superseded streaming-only prefix rather than retaining every
    // intermediate full-length string. Settled parses live in `settledCache`
    // and are unaffected.
    const prefix = appendCache[index].text

    streamingCache.delete(prefix)
    appendCache.splice(index, 1)
  }

  appendCache.push({ blocks, text })

  if (appendCache.length > APPEND_CACHE_MAX) {
    const evicted = appendCache.shift()

    if (evicted) {
      streamingCache.delete(evicted.text)
    }
  }
}

function lexIncrementally(text: string): null | string[] {
  const entry = appendCache.find(cached => text.length > cached.text.length && text.startsWith(cached.text))

  if (!entry) {
    return null
  }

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

  // Defensive reconstruction check — the splitter's join(blocks) === text
  // property is what makes offsets exact. If it ever doesn't hold, full lex.
  if (settledLength > entry.text.length || !text.startsWith(entry.text.slice(0, settledLength), 0)) {
    return null
  }

  return [...settled, ...parseMarkdownIntoBlocks(text.slice(settledLength))]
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
    settledCache.delete(markdown)
    streamingCache.delete(markdown)

    return [markdown]
  }
}

function parseMarkdownIntoBlocksCachedUnsafe(markdown: string, streaming: boolean): string[] {
  const settledHit = settledCache.get(markdown)

  if (settledHit) {
    // Refresh recency (Map iteration order is insertion order).
    setBoundedLru(settledCache, markdown, settledHit, EXACT_CACHE_MAX)

    return settledHit
  }

  const streamingHit = streamingCache.get(markdown)

  if (streamingHit) {
    if (!streaming) {
      // Promote the live tip to settled while preserving its array identity so
      // Streamdown does not re-render when a message finishes streaming.
      streamingCache.delete(markdown)
      setBoundedLru(settledCache, markdown, streamingHit, EXACT_CACHE_MAX)
    } else {
      setBoundedLru(streamingCache, markdown, streamingHit, STREAMING_CACHE_MAX)
    }

    return streamingHit
  }

  const blocks = lexIncrementally(markdown) ?? parseMarkdownIntoBlocks(markdown)

  if (streaming) {
    rememberAppend(markdown, blocks)
    setBoundedLru(streamingCache, markdown, blocks, STREAMING_CACHE_MAX)
  } else {
    setBoundedLru(settledCache, markdown, blocks, EXACT_CACHE_MAX)
  }

  return blocks
}
