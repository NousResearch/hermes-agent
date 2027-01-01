/** Thumbnails the open Library already read, so its grid, filmstrip and a return from a preview share
 *  one read per image. Kept only while the page is open and dropped by its Refresh, so a file that
 *  was rewritten is never older than the visit. Sources are whole data URLs: the oldest go first
 *  once they pass the budget. */
const MAX_CHARS = 48 * 1024 * 1024

interface ImageRead {
  chars: number
  src: Promise<string>
}

const reads = new Map<string, ImageRead>()

function trim() {
  let total = [...reads.values()].reduce((sum, read) => sum + read.chars, 0)

  for (const [key, read] of reads) {
    if (total <= MAX_CHARS) {
      return
    }

    // An unfinished read has no size yet, and dropping it would only start it again.
    if (read.chars > 0) {
      reads.delete(key)
      total -= read.chars
    }
  }
}

export function readImageOnce(key: string, read: () => Promise<string>): Promise<string> {
  const known = reads.get(key)

  if (known) {
    // Most recently used last.
    reads.delete(key)
    reads.set(key, known)

    return known.src
  }

  const entry: ImageRead = { chars: 0, src: read() }
  reads.set(key, entry)

  const forget = () => {
    if (reads.get(key) === entry) {
      reads.delete(key)
    }
  }

  entry.src.then(src => {
    if (!src) {
      forget()
    } else if (reads.get(key) === entry) {
      entry.chars = src.length
      trim()
    }
  }, forget)

  return entry.src
}

export const forgetImageReads = () => reads.clear()
