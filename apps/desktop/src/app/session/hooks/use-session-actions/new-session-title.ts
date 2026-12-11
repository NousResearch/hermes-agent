import type { SessionTitleResponse } from '@/app/types'
import { translateNow } from '@/i18n/runtime'
import { requestGatewayForAgent } from '@/store/gateway'
import { takeNewSessionTitle } from '@/store/new-session-title'
import { notifyError } from '@/store/notifications'
import type { AgentProfileRoute } from '@/store/profile'
import { applySessionTitle } from '@/store/session'

type RequestGateway = <T>(method: string, params?: Record<string, unknown>) => Promise<T>

/** Rename the just-created session to the pending `/new` title, before its first
 *  prompt. A rename, never `session.create`'s `title`: that resolves an existing
 *  session of the same name and would attach the send to it (the CLI's `/new`
 *  renames for the same reason). */
export async function applyNewSessionTitle(
  runtimeSessionId: string,
  storedSessionId: string | null,
  route: AgentProfileRoute | null,
  requestGateway: RequestGateway
): Promise<void> {
  const title = takeNewSessionTitle()

  if (!title) {
    return
  }

  const params = { session_id: runtimeSessionId, title }

  try {
    const result = await (route
      ? requestGatewayForAgent<SessionTitleResponse>(route.connectionId, route.profile, 'session.title', params)
      : requestGateway<SessionTitleResponse>('session.title', params))

    applySessionTitle(storedSessionId, (result?.title || title).trim())
  } catch (error) {
    notifyError(error, translateNow('sidebar.row.renameFailed'))
  }
}
