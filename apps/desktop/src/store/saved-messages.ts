import { atom, onMount } from 'nanostores'

import { readJson, storedBoolean, writeKey } from '@/lib/storage'

import type { SessionOwnerRoute } from './session-request-router'

// The bucket uses the Desktop profile (as does $focusedAgentOwner). Retain
// the backend override separately so a card can restore the original route.
export interface SavedMessage extends Pick<SessionOwnerRoute, 'mode' | 'targetProfile'> {
  sessionId: string
  rowId: number
  role: 'assistant' | 'user'
  timestamp: number
  title: string
  preview: string
}

export interface SavedMessageTarget extends SessionOwnerRoute, Pick<SavedMessage, 'sessionId' | 'rowId'> {}

// Renderer only. Neither the previews nor the visibility switch are shared UI preferences.
const PREFIX = 'hermes.desktop.savedMessages.v1:'
const ENABLED = 'hermes.desktop.savedMessagesEnabled.v1'
const key = ({ connectionId, profile }: SessionOwnerRoute) => PREFIX + JSON.stringify([connectionId, profile])
export const $savedMessagesEnabled = atom(storedBoolean(ENABLED, true))
export const $savedMessagesVersion = atom(0)
const invalidate = () => $savedMessagesVersion.set($savedMessagesVersion.get() + 1)

export function setSavedMessagesEnabled(enabled: boolean) {
  if (!writeKey(ENABLED, String(enabled))) {
    return false
  }
  $savedMessagesEnabled.set(enabled)

  return true
}

onMount($savedMessagesEnabled, () => {
  const changed = (event: StorageEvent) => {
    if (!event.key || event.key === ENABLED) {
      $savedMessagesEnabled.set(storedBoolean(ENABLED, true))
    }
    if (!event.key || event.key.startsWith(PREFIX)) {
      invalidate()
    }
  }
  window.addEventListener('storage', changed)

  return () => window.removeEventListener('storage', changed)
})

function valid(item: SavedMessage): boolean {
  return Boolean(
    item &&
    typeof item.sessionId === 'string' &&
    item.sessionId &&
    Number.isSafeInteger(item.rowId) &&
    item.rowId > 0 &&
    (item.role === 'user' || item.role === 'assistant') &&
    (item.mode === undefined || item.mode === 'local' || item.mode === 'remote') &&
    (item.targetProfile === undefined || (typeof item.targetProfile === 'string' && item.targetProfile.trim())) &&
    typeof item.preview === 'string' &&
    typeof item.title === 'string' &&
    Number.isFinite(item.timestamp) &&
    Number.isFinite(new Date(item.timestamp).getTime())
  )
}

export function readSavedMessages(owner: SessionOwnerRoute): SavedMessage[] {
  const data = readJson<SavedMessage[]>(key(owner))

  return Array.isArray(data) ? data.filter(valid) : []
}

function persist(owner: SessionOwnerRoute, rows: SavedMessage[]) {
  const written = writeKey(key(owner), rows.length ? JSON.stringify(rows) : null)
  if (written) {
    invalidate()
  }

  return written
}

function sameRow(a: SavedMessage, b: SavedMessage, profile: string) {
  return (
    a.sessionId === b.sessionId && a.rowId === b.rowId && (a.targetProfile ?? profile) === (b.targetProfile ?? profile)
  )
}

export function setMessageSaved(owner: SessionOwnerRoute, item: SavedMessage, saved: boolean) {
  if (!owner.connectionId.trim() || !owner.profile.trim() || !valid(item)) {
    return false
  }
  // Read at click time so an older window never writes its stale snapshot back.
  const entry = {
    ...item,
    ...(owner.mode ? { mode: owner.mode } : {}),
    ...(owner.targetProfile ? { targetProfile: owner.targetProfile } : {})
  }
  const remaining = readSavedMessages(owner).filter(row => !sameRow(entry, row, owner.profile))

  return persist(owner, saved ? [entry, ...remaining] : remaining)
}

export function dropSavedMessages(owner: SessionOwnerRoute) {
  return persist(owner, [])
}

export function migrateSavedMessages(from: SessionOwnerRoute, to: SessionOwnerRoute) {
  const rows = readSavedMessages(from).map(row =>
    row.targetProfile === from.profile ? { ...row, targetProfile: to.profile } : row
  )
  if (!rows.length || key(from) === key(to)) {
    return
  }
  const existing = readSavedMessages(to).filter(row => !rows.some(moved => sameRow(row, moved, to.profile)))
  if (persist(to, [...rows, ...existing])) {
    dropSavedMessages(from)
  }
}

// A route change can mount the transcript well after the card has unmounted.
export const $savedMessageJump = atom<SavedMessageTarget | null>(null)
let expiry: number | undefined

export function requestSavedMessageJump(target: SavedMessageTarget, onMissing?: () => void) {
  window.clearTimeout(expiry)
  $savedMessageJump.set(target)
  expiry = window.setTimeout(() => {
    if ($savedMessageJump.get() === target) {
      $savedMessageJump.set(null)
      onMissing?.()
    }
  }, 20000)
}
