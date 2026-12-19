const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/

export function validateCorrelationId(correlationId: string): string {
  const value = String(correlationId || '')
    .trim()
    .toLowerCase()

  if (!UUID_RE.test(value)) {
    throw new Error('Managed SSH update correlation ID is invalid.')
  }

  return value
}

export interface ManagedSshRecoveryScope {
  key: string
  kind: 'legacy' | 'primary' | 'registry'
  profile: string
}

export function managedSshRecoveryScopes(
  scopes: Iterable<{ key: string; primary?: boolean; profile: string }>,
  registryPrefix: string
): ManagedSshRecoveryScope[] {
  const unique = new Map<string, ManagedSshRecoveryScope>()

  for (const scope of scopes) {
    const key = String(scope.key)
    const existing = unique.get(key)

    const next = {
      key,
      kind: scope.primary ? 'primary' : key.startsWith(registryPrefix) ? 'registry' : 'legacy',
      profile: String(scope.profile || 'default')
    } as ManagedSshRecoveryScope

    // update-all can collect a primary scope through both the legacy and
    // registry indexes. Restore it once, with primary taking precedence, so a
    // single connection is never drained/restarted twice in one transaction.
    if (!existing || next.kind === 'primary') {
      unique.set(key, next)
    }
  }

  return [...unique.values()]
}

export class ManagedConnectionUpdateGate {
  private claims = new Map<string, string>()

  constructor(private readonly durableOwner: (connectionId: string) => string | null = () => null) {}

  claim(connectionId: string, correlationId: string): boolean {
    const id = String(connectionId || '').trim()
    const correlation = validateCorrelationId(correlationId)
    const durable = this.durableOwner(id)

    if (!id || this.claims.has(id) || (durable && durable !== correlation)) {
      return false
    }

    this.claims.set(id, correlation)

    return true
  }

  release(connectionId: string, correlationId: string): void {
    const id = String(connectionId || '').trim()

    if (this.claims.get(id) === correlationId) {
      this.claims.delete(id)
    }
  }

  assertCanDial(connectionId: string, correlationId = ''): void {
    const id = String(connectionId || '').trim()
    const owner = this.claims.get(id) || this.durableOwner(id)

    if (owner && owner !== correlationId) {
      const error: any = new Error(`SSH connection "${id}" is paused while its managed update is in progress.`)
      error.code = 'managed-update-in-progress'
      throw error
    }
  }

  assertCanMutate(connectionId: string): void {
    const id = String(connectionId || '').trim()
    const owner = this.claims.get(id) || this.durableOwner(id)

    if (owner) {
      const error: any = new Error(
        `SSH connection "${id}" cannot be edited or removed while its managed update recovery is pending.`
      )

      error.code = 'managed-update-in-progress'
      throw error
    }
  }

  owner(connectionId: string): string | null {
    const id = String(connectionId || '').trim()

    return this.claims.get(id) || this.durableOwner(id) || null
  }
}
