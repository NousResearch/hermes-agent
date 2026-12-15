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

interface SshSourceRow {
  host?: string
  kind?: string
  port?: null | number
  remoteHermesPath?: string
  remoteProfile?: string
  user?: string
}

// An SSH source has no URL: the saved fields choose the machine and the Hermes it reads.
export function sshTransferSource(row?: SshSourceRow) {
  return row?.kind === 'ssh'
    ? JSON.stringify([row.host, row.port, row.user, row.remoteHermesPath, row.remoteProfile])
    : undefined
}

export function checkTransferSource(expected: string | undefined, row?: SshSourceRow) {
  if (expected !== undefined && sshTransferSource(row) !== expected) {
    throw new TransferDestinationMismatch()
  }
}

interface ResolvedSourceRoute {
  kind: string
  ssh?: Omit<SshSourceRow, 'kind'>
  url?: string
}

// A source with no saved connection is whatever its profile resolves to now; null is this computer.
export function routeTransferSource(route: null | ResolvedSourceRoute) {
  if (!route) {
    return 'local'
  }
  return route.kind === 'ssh' ? sshTransferSource({ ...route.ssh, kind: 'ssh' }) : transferDestination(route.url)
}

export function checkRouteTransferSource(expected: string | undefined, route: null | ResolvedSourceRoute) {
  if (expected !== undefined && routeTransferSource(route) !== expected) {
    throw new TransferDestinationMismatch()
  }
}
