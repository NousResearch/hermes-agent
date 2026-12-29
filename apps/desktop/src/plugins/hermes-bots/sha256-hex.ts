/** The first `hexChars` hex characters of sha256(`text`). */
export async function sha256Hex(text: string, hexChars: number): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text))

  return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0'))
    .join('')
    .slice(0, hexChars)
}
