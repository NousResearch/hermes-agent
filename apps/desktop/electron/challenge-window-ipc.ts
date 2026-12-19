import { ipcMain } from 'electron'

import type * as ChallengeWindowModule from './challenge-window'

export const CHALLENGE_PARTITION = 'persist:hermes-challenge'

/** The renderer's `hermes:freeTierChallenge:run` invoke (preload `freeTierChallenge.run`). */
export function registerChallengeWindowIpc(dependencies: ChallengeWindowModule.ChallengeWindowDependencies): void {
  let loadedPromise: Promise<{
    parseChallengeRequest: typeof ChallengeWindowModule.parseChallengeRequest
    windows: ReturnType<typeof ChallengeWindowModule.createChallengeWindows>
  }> | null = null

  const load = () => {
    if (!loadedPromise) {
      loadedPromise = import('./challenge-window').then(mod => ({
        parseChallengeRequest: mod.parseChallengeRequest,
        windows: mod.createChallengeWindows(dependencies)
      }))
    }

    return loadedPromise
  }

  ipcMain.handle('hermes:freeTierChallenge:run', async (_event, payload) => {
    const { parseChallengeRequest, windows } = await load()
    const request = parseChallengeRequest(payload)

    return request ? windows.run(request) : 'refused'
  })
}
