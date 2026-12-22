import type { SessionInfo } from '@/types/hermes'

/** Recognize the title assigned by the workflow runner, including older stored workflow chats. */
export function isWorkflowSession(session: SessionInfo): boolean {
  return ['gui', 'desktop', 'local'].includes(session.source ?? '') && (session.title?.startsWith('Workflow · ') ?? false)
}

/** Preserve sidebar order while separating workflow chats from regular sessions. */
export function splitUnpinnedSessions(sessions: readonly SessionInfo[], isPinned: (session: SessionInfo) => boolean) {
  const unpinnedAgentSessions: SessionInfo[] = []
  const workflowChats: SessionInfo[] = []
  for (const session of sessions) {
    if (isPinned(session)) {
      continue
    }
    if (isWorkflowSession(session)) {
      workflowChats.push(session)
    } else {
      unpinnedAgentSessions.push(session)
    }
  }
  return { unpinnedAgentSessions, workflowChats }
}

/** Let workflow chats sit directly under an empty Sessions section. */
export function recentsSpace(workflows: SessionInfo[], recents: SessionInfo[], projects: boolean): string {
  return workflows.length > 0 && recents.length === 0 && !projects ? 'min-h-0 shrink-0' : 'min-h-32 flex-1'
}
