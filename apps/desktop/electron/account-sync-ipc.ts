/**
 * OPEN-VERSE v2.0.6 — Account Sync & Device Registry IPC.
 *
 * The renderer never touches SQLite or the network backend itself: main owns
 * the registry, the offline-first mirror and the pluggable adapter. The
 * Settings → Account & Devices page asks for a snapshot and watches changes.
 */

import type { BrowserWindow, IpcMain } from 'electron'

import type { AccountSyncService, AccountSyncSnapshot, MirrorConversationInput } from './account-sync'

export const ACCOUNT_SYNC_CHANGED_CHANNEL = 'hermes:account-sync:changed'

export interface AccountSyncIpcDeps {
  service: AccountSyncService
  windows: () => BrowserWindow[]
}

export function registerAccountSyncIpc(
  ipcMain: Pick<IpcMain, 'handle'>,
  deps: AccountSyncIpcDeps
): { broadcast: (snapshot?: AccountSyncSnapshot) => void } {
  const broadcast = (snapshot: AccountSyncSnapshot = deps.service.snapshot()) => {
    for (const win of deps.windows()) {
      const { webContents } = win
      if (webContents && !webContents.isDestroyed()) {
        webContents.send(ACCOUNT_SYNC_CHANGED_CHANNEL, snapshot)
      }
    }
  }

  ipcMain.handle('hermes:account-sync:snapshot', async (): Promise<AccountSyncSnapshot> => deps.service.snapshot())

  ipcMain.handle('hermes:account-sync:heartbeat', async (): Promise<AccountSyncSnapshot> => {
    const snapshot = await deps.service.heartbeat()
    broadcast(snapshot)
    return snapshot
  })

  ipcMain.handle('hermes:account-sync:reconcile', async (): Promise<AccountSyncSnapshot> => {
    const snapshot = await deps.service.reconcile()
    broadcast(snapshot)
    return snapshot
  })

  ipcMain.handle(
    'hermes:account-sync:mirror-conversation',
    async (_event, input: MirrorConversationInput): Promise<{ mirrored: boolean }> => {
      const mirrored = await deps.service.mirrorConversation(input)
      if (mirrored) broadcast()
      return { mirrored }
    }
  )

  ipcMain.handle('hermes:account-sync:list-conversations', async () => deps.service.listConversations())

  return { broadcast }
}
