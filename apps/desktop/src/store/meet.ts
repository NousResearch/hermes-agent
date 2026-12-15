import { atom } from 'nanostores'

import { hermesApi } from '@/hermes'
import { isRemoteGateway } from '@/lib/media'
import { type MeetInventory, meetInventoryFromRoutes, type MeetRoutesResponse } from '@/lib/meet-modes'
import { $connection } from '@/store/session'

/**
 * Backend meeting inventory (installed capture plugins, guaranteed-local
 * transcription). `null` until a backend reports it, which keeps every
 * capture route off; typed notes need nothing from it.
 */
export const $meetInventory = atom<MeetInventory | null>(null)

export function setMeetInventory(inventory: MeetInventory | null): void {
  $meetInventory.set(inventory)
}

/**
 * Read-only `GET /api/meetings/routes` for `profile`. Any failure (older
 * backend, 404, network) leaves the inventory `null`, so capture stays off.
 * Never installs, enables or starts anything.
 */
export async function loadMeetInventory(profile: string): Promise<void> {
  $meetInventory.set(null)

  try {
    const response = await hermesApi<MeetRoutesResponse>({ path: '/api/meetings/routes', profile })
    $meetInventory.set(meetInventoryFromRoutes(response, $connection.get()?.mode === 'local' && !isRemoteGateway()))
  } catch {
    $meetInventory.set(null)
  }
}

/**
 * Typed in-person notes, keyed by the profile that owned them when they were
 * started. In memory only: never persisted, never sent. A different active
 * profile cannot read another profile's notes.
 */
export interface MeetNotes {
  owner: string
  text: string
}

export const $meetNotes = atom<MeetNotes | null>(null)

export function startMeetNotes(owner: string): void {
  const current = $meetNotes.get()

  if (current?.owner === owner) {
    return
  }

  $meetNotes.set({ owner, text: '' })
}

/** Refuses (returns false) when `owner` is not the notes' owner. */
export function updateMeetNotes(owner: string, text: string): boolean {
  const current = $meetNotes.get()

  if (!current || current.owner !== owner) {
    return false
  }

  $meetNotes.set({ owner, text })

  return true
}

export function discardMeetNotes(): void {
  $meetNotes.set(null)
}
