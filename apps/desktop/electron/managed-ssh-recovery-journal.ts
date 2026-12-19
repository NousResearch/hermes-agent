import fs from 'node:fs'
import path from 'node:path'

import { backendScopePrefix } from './connection-registry'
import { tightenSecretFileMode, writeSecretFileAtomic } from './hardening'
import { managedSshRecoveryScopes, validateCorrelationId } from './managed-connection-update-gate'

/**
 * The durable managed SSH update recovery journal (#93042), an owner-only JSON file at `filePath`
 * that survives a crash mid-transaction so the next launch can restore every drained scope.
 */
export function createManagedSshRecoveryJournal(filePath: string) {
  function readManagedSshRecoveryRecords(): any[] {
    try {
      const stat = fs.lstatSync(filePath)

      if (!stat.isFile() || stat.isSymbolicLink() || !tightenSecretFileMode(filePath)) {
        throw new Error('Managed SSH recovery journal is not a safe owner-only file.')
      }

      const payload = JSON.parse(fs.readFileSync(filePath, 'utf8'))

      if (payload?.version !== 1 || !Array.isArray(payload.records)) {
        throw new Error('Managed SSH recovery journal has an unsupported shape.')
      }

      const valid = payload.records.every(record => {
        if (
          !record ||
          typeof record !== 'object' ||
          typeof record.connectionId !== 'string' ||
          record.source?.kind !== 'ssh' ||
          record.source?.id !== record.connectionId ||
          !['prepared', 'launching'].includes(record.phase) ||
          (record.attempts !== undefined && (!Number.isSafeInteger(record.attempts) || record.attempts < 0)) ||
          !Array.isArray(record.scopes) ||
          record.scopes.length > 256
        ) {
          return false
        }

        try {
          validateCorrelationId(record.correlationId)
        } catch {
          return false
        }

        const scopesValid = record.scopes.every(
          scope =>
            scope &&
            typeof scope === 'object' &&
            typeof scope.key === 'string' &&
            scope.key.length <= 256 &&
            typeof scope.profile === 'string' &&
            scope.profile.length > 0 &&
            scope.profile.length <= 128 &&
            ['legacy', 'primary', 'registry'].includes(scope.kind) &&
            (scope.kind === 'primary' || scope.key.length > 0)
        )

        const identities = record.scopes.map(scope => `${scope.kind}\0${scope.key}\0${scope.profile}`)

        return (
          scopesValid &&
          new Set(identities).size === identities.length &&
          record.scopes.filter(scope => scope.kind === 'primary').length <= 1
        )
      })

      if (!valid) {
        throw new Error('Managed SSH recovery journal contains an invalid record.')
      }

      return payload.records
    } catch (cause: any) {
      if (cause?.code === 'ENOENT') {
        return []
      }

      const error: any = new Error(
        'Managed SSH recovery state is unreadable or malformed; refusing connection startup and edits.'
      )

      error.code = 'managed-update-recovery-unavailable'
      error.cause = cause
      throw error
    }
  }

  function writeManagedSshRecoveryRecords(records) {
    fs.mkdirSync(path.dirname(filePath), { recursive: true })
    writeSecretFileAtomic(
      filePath,
      JSON.stringify({ version: 1, records, updatedAt: new Date().toISOString() }, null, 2)
    )
  }

  function persistManagedSshRecovery(source, correlationId, scopes) {
    const prefix = backendScopePrefix(source.id)
    const recoveryScopes = managedSshRecoveryScopes(scopes, prefix)

    const records = readManagedSshRecoveryRecords().filter(record => record.connectionId !== source.id)
    records.push({
      connectionId: source.id,
      correlationId: validateCorrelationId(correlationId),
      createdAt: new Date().toISOString(),
      phase: 'prepared',
      scopes: recoveryScopes,
      // Registry secrets are already safeStorage envelopes. Persist the exact
      // connection snapshot so crash recovery does not silently switch hosts or
      // credentials after a Settings edit.
      source
    })
    writeManagedSshRecoveryRecords(records)
  }

  function markManagedSshRecoveryLaunching(connectionId, correlationId) {
    const records = readManagedSshRecoveryRecords()

    const index = records.findIndex(
      record => record.connectionId === connectionId && record.correlationId === correlationId
    )

    if (index < 0) {
      throw new Error('Managed SSH recovery record disappeared before remote update launch.')
    }

    records[index] = { ...records[index], phase: 'launching' }
    writeManagedSshRecoveryRecords(records)
  }

  function recordManagedSshRecoveryAttempt(connectionId, correlationId, attempts) {
    const records = readManagedSshRecoveryRecords()

    const index = records.findIndex(
      record => record.connectionId === connectionId && record.correlationId === correlationId
    )

    if (index >= 0) {
      records[index] = { ...records[index], attempts }
      writeManagedSshRecoveryRecords(records)
    }
  }

  function clearManagedSshRecovery(connectionId, correlationId) {
    const records = readManagedSshRecoveryRecords()

    const remaining = records.filter(
      record => record.connectionId !== connectionId || record.correlationId !== correlationId
    )

    if (remaining.length === records.length) {
      return
    }

    if (remaining.length > 0) {
      writeManagedSshRecoveryRecords(remaining)
    } else {
      try {
        fs.unlinkSync(filePath)
      } catch (error: any) {
        if (error?.code !== 'ENOENT') {
          throw error
        }
      }
    }
  }

  return {
    readManagedSshRecoveryRecords,
    writeManagedSshRecoveryRecords,
    persistManagedSshRecovery,
    markManagedSshRecoveryLaunching,
    recordManagedSshRecoveryAttempt,
    clearManagedSshRecovery
  }
}
