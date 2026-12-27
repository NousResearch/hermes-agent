import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'

import type { AccountSyncSnapshot, DesktopAccountSyncDevice } from '@/global'

export type AccountSyncDevice = DesktopAccountSyncDevice

export const EMPTY_ACCOUNT_SYNC_SNAPSHOT: AccountSyncSnapshot = {
  deviceId: '',
  userId: null,
  signedIn: false,
  online: false,
  backend: 'local',
  lastSyncedAt: null,
  devices: [],
  conversationCount: 0,
  pendingCount: 0,
  error: null
}

export const $accountSync = atom<AccountSyncSnapshot>(EMPTY_ACCOUNT_SYNC_SNAPSHOT)

let listenerInstalled = false

export function applyAccountSyncSnapshot(snapshot: Partial<AccountSyncSnapshot> | null | undefined): void {
  if (!snapshot) return
  $accountSync.set({ ...$accountSync.get(), ...snapshot })
}

export async function refreshAccountSync(): Promise<AccountSyncSnapshot> {
  const api = typeof window === 'undefined' ? undefined : window.hermesDesktop?.accountSync
  if (!api) return $accountSync.get()
  try {
    const snapshot = await api.snapshot()
    applyAccountSyncSnapshot(snapshot)
  } catch {
    // Main owns the truth; keep the last snapshot until the next broadcast.
  }
  return $accountSync.get()
}

export async function reconcileAccountSync(): Promise<AccountSyncSnapshot> {
  const api = typeof window === 'undefined' ? undefined : window.hermesDesktop?.accountSync
  if (!api) return $accountSync.get()
  try {
    const snapshot = await api.reconcile()
    applyAccountSyncSnapshot(snapshot)
  } catch {
    // Offline stays on the local SQLite mirror.
  }
  return $accountSync.get()
}

export function installAccountSyncListener(): void {
  if (listenerInstalled || typeof window === 'undefined') return
  const api = window.hermesDesktop?.accountSync
  if (!api) return
  listenerInstalled = true
  api.onChanged(snapshot => applyAccountSyncSnapshot(snapshot))
  void refreshAccountSync()
}

export function useAccountSync(): AccountSyncSnapshot {
  return useStore($accountSync)
}
