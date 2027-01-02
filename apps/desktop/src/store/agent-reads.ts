import type { PaginatedSessions, SessionInfo } from '@/types/hermes'

type Coverage = Pick<PaginatedSessions, 'unread_agents'>

/** Whether an answer that covers a machine also read this agent of it. */
export type AgentWasRead = (agent: Pick<SessionInfo, 'connection_id' | 'profile'>) => boolean

/** With `withAgentRead`, the only reader of `unread_agents`. A row without a machine is from the window's own backend,
 *  which is never marked there. */
export function agentReads({ unread_agents: marks }: Coverage): AgentWasRead {
  return ({ connection_id, profile }) =>
    !marks?.[connection_id?.trim() || '']?.includes(profile?.trim() || 'default')
}

/** `answer` after this agent also answered a read of its own. */
export function withAgentRead<T extends Coverage>(answer: T, machine: null | string, profile: string): T {
  const unread = answer.unread_agents?.[machine ?? '']

  return unread
    ? {
        ...answer,
        unread_agents: { ...answer.unread_agents, [machine ?? '']: unread.filter(name => name !== profile) }
      }
    : answer
}
