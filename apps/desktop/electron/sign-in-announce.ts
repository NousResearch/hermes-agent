import type { IpcMain, IpcMainInvokeEvent } from 'electron'

import type { ConnectionRegistry } from './connection-registry'
import type { ConnectionsChange } from './gateway-connections-store'
import { connectionsSignedIn } from './oauth-partition'
import type { RemoteLogins } from './remote-logins'

interface LoginIdentity {
  connectionId?: string
  pendingAuthMode?: string
  pendingKind?: string
}

interface SignInAnnouncementDeps {
  broadcast: (change: ConnectionsChange) => void
  /** Forget the dials to that machine that are still in flight. */
  dropDials: (connectionId: string) => void
  log: (line: string) => void
  loginsFor: (sender: IpcMainInvokeEvent['sender']) => RemoteLogins
  partitionFor: (baseUrl: string, identity: LoginIdentity) => string
  registry: () => ConnectionRegistry
  v1RemoteUrl: () => unknown
}

/**
 * A person's sign-in was confirmed: the returned function tells every window which saved machines it
 * reached, so what each parked on them recovers. A window whose own login stopped working then asks
 * to dial on the new one; one that is still connected never does, as it may be another account.
 */
export function registerSignInAnnouncements(ipcMain: Pick<IpcMain, 'handle'>, deps: SignInAnnouncementDeps) {
  ipcMain.handle('hermes:connections:adopt-sign-in', async (event, id) => {
    const row = deps.registry().connections.find(saved => saved.id === id)

    if (row?.kind === 'remote' && row.authMode === 'oauth' && row.url) {
      deps.loginsFor(event.sender).adopt(row.url)
    }
  })

  return (baseUrl: string, identity: LoginIdentity, native: boolean): void => {
    try {
      const login = { native, partition: deps.partitionFor(baseUrl, identity) }
      const saved = { registry: deps.registry(), v1RemoteUrl: deps.v1RemoteUrl() }

      for (const connectionId of connectionsSignedIn(baseUrl, login, saved)) {
        // A dial begun before the sign-in still answers "not signed in": nobody may join it now.
        deps.dropDials(connectionId)
        deps.broadcast({ connectionId, reason: 'signed-in' })
      }
    } catch (error) {
      deps.log(`[connections] could not announce a sign-in: ${error instanceof Error ? error.message : String(error)}`)
    }
  }
}
