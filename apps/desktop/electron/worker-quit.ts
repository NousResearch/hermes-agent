import { hasTicketWorkers, holdGatewayTicketBridges } from './local-gateway-python'
import { gitWorkerActive, stopGitWorkerForQuit } from './no-console-git'
import type { QuitTeardownTask } from './quit-teardown'

export function workerQuitTask(log: (message: string) => void): QuitTeardownTask {
  return {
    waitForCompletion: process.platform === 'win32' && (gitWorkerActive() || hasTicketWorkers()),
    run: async () => {
      if (process.platform !== 'win32') {
        return
      }

      // Seal both paths before yielding. A synchronous wait would block
      // delivery of the very exit events needed to finish quitting.
      const results = await Promise.allSettled([stopGitWorkerForQuit(), holdGatewayTicketBridges()])
      for (const result of results) {
        if (result.status === 'rejected') {
          log(`[quit] ${String(result.reason)}`)
        }
      }
    }
  }
}
