export interface ParsedDataUrl {
  buffer: Buffer
  mimeType: string
}

// Decode a `data:[<mime>][;<param>]*[;base64],<payload>` URL. Parameters such as
// `;charset=utf-8` may sit between the media type and the comma (a Mermaid
// diagram's `<img>` source carries one), so everything before the comma is
// metadata: the media type is its first segment and `;base64` may appear among
// the parameters.
export function parseDataUrl(dataUrl: string): ParsedDataUrl {
  const match = /^data:([^,]*),([\s\S]*)$/.exec(String(dataUrl || ''))

  if (!match) {
    throw new Error('Malformed data URL')
  }

  const params = match[1].split(';').map(part => part.trim())
  const payload = match[2]
  const mimeType = params[0].toLowerCase() || 'application/octet-stream'

  const buffer = params.slice(1).some(part => part.toLowerCase() === 'base64')
    ? Buffer.from(payload, 'base64')
    : Buffer.from(decodeURIComponent(payload), 'utf8')

  return { buffer, mimeType }
}
