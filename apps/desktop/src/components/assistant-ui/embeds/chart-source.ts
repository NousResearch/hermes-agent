// Compares a file the user picked against the SHA-256 a chart stated for its
// input. Runs only on an explicit pick: the chart's own file name, path or URL
// is never read or fetched. Bytes are hashed in this renderer with Web Crypto
// and go nowhere else.

// Bounded so one pick cannot pin the renderer on a huge file; past this the
// file is left unhashed and the source stays unverified.
export const MAX_SOURCE_CHECK_BYTES = 256 * 1024 * 1024

export type SourceCheck =
  | { at: number; fileName: string; state: 'match' | 'stale' }
  | { fileName: string; state: 'error' | 'too-large' }

const toHex = (buffer: ArrayBuffer) =>
  Array.from(new Uint8Array(buffer), byte => byte.toString(16).padStart(2, '0')).join('')

export async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  return toHex(await crypto.subtle.digest('SHA-256', bytes))
}

// Reads the file fresh each time, so picking the same file again after an
// edit compares its current bytes. `now` is when this check ran, nothing more:
// a match says the bytes agreed then, not that they still do.
export async function checkSourceFile(
  file: Blob & { name: string },
  expected: string,
  now = Date.now
): Promise<SourceCheck> {
  if (file.size > MAX_SOURCE_CHECK_BYTES) {
    return { fileName: file.name, state: 'too-large' }
  }

  try {
    const actual = await sha256Hex(await file.arrayBuffer())

    return {
      at: now(),
      fileName: file.name,
      state: actual === expected.toLowerCase() ? 'match' : 'stale'
    }
  } catch {
    return { fileName: file.name, state: 'error' }
  }
}
