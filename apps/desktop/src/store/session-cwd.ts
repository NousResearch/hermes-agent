import { $sessionStates, $sessionTiles, storedSessionCwd } from './session-states'

/** A chat's folder: its open tile's live runtime cwd, else its loaded row's. */
export function sessionWorkspaceCwd(storedSessionId: string): string {
  const runtimeId = $sessionTiles.get().find(tile => tile.storedSessionId === storedSessionId)?.runtimeId

  return storedSessionCwd(storedSessionId, runtimeId ? $sessionStates.get()[runtimeId]?.cwd : undefined)
}
