export interface SessionMutationSnapshot {
  session_id: string
  exists: boolean
  runtime_revision: number
  runtime_generation: number | null
  project_id?: string | null
}

export interface SessionMutationIdentity {
  request_id: string
  expected_revision: number
  expected_generation?: number
}

/** Keep an ambiguous write's identity until the same intent is acknowledged.
 * Keys include the captured destination and payload; neither retries nor a
 * profile switch may silently refresh the precondition of a possibly committed edit.
 * A key is a JSON array whose first two entries are the destination scope and the session id:
 * an acknowledged write retires that session's other retained identities (their revision is
 * superseded, so replaying them could only conflict or return a stale receipt).
 */
/** True when the backend definitively rejected a session mutation (nothing was written). Any other
 *  failure, such as a timeout or a lost reply, may have come after the write committed. */
export function isDefinitiveSessionMutationRejection(error: unknown): boolean {
  return /revision_conflict|stale_generation|permission_denied|profile_mismatch|invalid_params|invalid_project|admission_conflict|session_busy|retained_receipts|runtime_coordination_required|unknown_execution|not_found|mutation_identity_required/.test(String(error))
}

export function createSessionMutationClient() {
  const pending = new Map<string, Promise<SessionMutationIdentity>>()

  return async function mutate<T>(key: string, read: () => Promise<SessionMutationSnapshot>,
    send: (identity: SessionMutationIdentity) => Promise<T>, importing = false): Promise<T> {
    let prepared = pending.get(key)
    if (!prepared) {
      prepared = read().then(snapshot => {
        if (typeof snapshot?.exists !== 'boolean' || !Number.isSafeInteger(snapshot.runtime_revision)
          || snapshot.runtime_revision < 0
          || (snapshot.exists && (!Number.isSafeInteger(snapshot.runtime_generation) || snapshot.runtime_generation! < 0))) {
          throw new Error('Session mutation snapshot unavailable; refresh before trying again')
        }
        if (!importing && !snapshot.exists) {
          // The owner says the session is not there: the verdict a refusal frame carries, so a
          // background writer can stop instead of re-reading the snapshot forever (#155582).
          throw Object.assign(new Error('Session mutation snapshot unavailable; refresh before trying again'),
            { data: { reason: 'not_found' } })
        }
        return { request_id: randomUuid(), expected_revision: snapshot.runtime_revision,
          ...(snapshot.exists ? { expected_generation: snapshot.runtime_generation! } : {}) }
      })
      pending.set(key, prepared)
    }
    let identity: SessionMutationIdentity
    try { identity = await prepared } catch (error) { pending.delete(key); throw error }
    try {
      const result = await send(identity)
      const owner = sessionOwner(key)
      for (const other of [...pending.keys()]) { if (other === key || (owner && sessionOwner(other) === owner)) { pending.delete(other) } }
      return result
    } catch (error) {
      // These responses definitively rejected the write. Show the conflict;
      // only a later explicit user action may read a new precondition.
      if (isDefinitiveSessionMutationRejection(error)) {
        pending.delete(key)
      }
      throw error
    }
  }
}

/** A v4 UUID on every origin, the one id minter for renderer and plugin code. `crypto.randomUUID`
 * exists only in secure contexts, so a Webapp opened over plain HTTP from another machine has none. */
export function randomUuid(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID()
  }
  const bytes = new Uint8Array(16)
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    crypto.getRandomValues(bytes)
  } else {
    for (let index = 0; index < bytes.length; index += 1) {
      bytes[index] = Math.floor(Math.random() * 256)
    }
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40
  bytes[8] = (bytes[8] & 0x3f) | 0x80
  const hex = Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('')
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`
}

function sessionOwner(key: string): string | null {
  try {
    const parsed = JSON.parse(key)
    return Array.isArray(parsed) && parsed.length > 2 ? JSON.stringify(parsed.slice(0, 2)) : null
  } catch { return null }
}
