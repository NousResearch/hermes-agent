import { atom } from 'nanostores'

/** An agent and the machine it is on, by the names Desktop uses for both. */
export interface WorkspaceAgent {
  connectionId: string
  profile: string
}

/** The agent New chat starts from each plugin workspace on screen that has one, by pane id. */
export const $workspaceAgents = atom<Readonly<Record<string, WorkspaceAgent>>>({})

/** `host.publishWorkspaceAgent`: publish `agent` for `paneId`; the returned function withdraws it. */
export function publishWorkspaceAgent(paneId: string, agent: WorkspaceAgent): () => void {
  $workspaceAgents.set({ ...$workspaceAgents.get(), [paneId]: agent })

  return () => {
    const { [paneId]: current, ...others } = $workspaceAgents.get()

    if (current === agent) {
      $workspaceAgents.set(others)
    }
  }
}
