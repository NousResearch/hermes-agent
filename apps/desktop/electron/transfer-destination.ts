// Pure: the renderer reserves the same gateway base URL that main checks at dispatch.
export function transferDestination(value?: string | null) {
  try {
    const url = new URL(value ?? '')
    url.search = ''
    url.hash = ''
    url.pathname = url.pathname.replace(/\/+$/, '')
    return url.href
  } catch {
    return (value ?? '').trim().replace(/\/+$/, '').toLowerCase()
  }
}

export class TransferDestinationMismatch extends Error {}

export function requireTransferRoute(expected: string | undefined, connectionId: string | null) {
  if (!connectionId && expected !== undefined) {
    throw new TransferDestinationMismatch()
  }
}

export function checkTransferDestination(expected: string | undefined, baseUrl?: string) {
  if (expected !== undefined && (!baseUrl || transferDestination(baseUrl) !== transferDestination(expected))) {
    throw new TransferDestinationMismatch()
  }
}
