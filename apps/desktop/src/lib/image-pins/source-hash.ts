/**
 * SHA-256 of the bytes an image source actually serves. Pins bind to this
 * value, never to the URL: the same URL can serve new bytes after an edit
 * (a regenerated file written in place), and two URLs can serve the same
 * bytes. Hashing failure is reported, never papered over with a URL hash.
 */

export type ImageBytesReader = (src: string) => Promise<ArrayBuffer>

export const readImageBytes: ImageBytesReader = async src => {
  const response = await fetch(src, { cache: 'no-store' })

  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`)
  }

  return response.arrayBuffer()
}

export function bytesToHex(buffer: ArrayBuffer): string {
  return Array.from(new Uint8Array(buffer), byte => byte.toString(16).padStart(2, '0')).join('')
}

export async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const subtle = globalThis.crypto?.subtle

  if (!subtle) {
    throw new Error('crypto.subtle unavailable')
  }

  return bytesToHex(await subtle.digest('SHA-256', bytes))
}

export async function hashImageSource(src: string, read: ImageBytesReader = readImageBytes): Promise<string> {
  const bytes = await read(src)

  if (bytes.byteLength === 0) {
    throw new Error('empty image')
  }

  return sha256Hex(bytes)
}
