import type { SessionInfo } from '@/types/hermes'

/** Recognize the title assigned by the workflow runner, including older stored workflow chats. */
export function isWorkflowSession(session: SessionInfo): boolean {
  return ['gui', 'desktop', 'local'].includes(session.source ?? '') && (session.title?.startsWith('Workflow · ') ?? false)
}

/** Let workflow chats sit directly under an empty Sessions section. */
export function recentsSpace(workflows: SessionInfo[], recents: SessionInfo[], projects: boolean): string {
  return workflows.length > 0 && recents.length === 0 && !projects ? 'min-h-0 shrink-0' : 'min-h-32 flex-1'
}
