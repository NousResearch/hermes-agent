import type { SessionTitleResponse } from '@/app/types'
import { translateNow } from '@/i18n/runtime'
import { requestGatewayForAgent } from '@/store/gateway'
import { takeNewSessionTitle } from '@/store/new-session-title'
import { notifyError } from '@/store/notifications'
import type { AgentProfileRoute } from '@/store/profile'
import { applySessionTitle } from '@/store/session'

type RequestGateway = <T>(method: string, params?: Record<string, unknown>) => Promise<T>

const VOICE_CHAT_TITLE_CHARS = 60

/** A voice-only chat's name: the user's first words to the voice, on one line, cut at a word. */
export function voiceChatTitle(said: string): string {
  const line = said.replace(/\s+/g, ' ').trim()

  if (line.length <= VOICE_CHAT_TITLE_CHARS) {
    return line
  }

  const cut = line.slice(0, VOICE_CHAT_TITLE_CHARS)
  const space = cut.lastIndexOf(' ')

  return `${(space > 20 ? cut.slice(0, space) : cut).replace(/[\s,;:.-]+$/, '')}…`
}

/** Rename the just-created session to the pending `/new` title, before its first
 *  prompt. A rename, never `session.create`'s `title`: that resolves an existing
 *  session of the same name and would attach the send to it (the CLI's `/new`
 *  renames for the same reason). The chat of a voice call the voice answers
 *  itself (`voiceSaid`: the user's first words) is listed with no message
 *  (`voice_chat`) and named after those words at derived authority; a `/new`
 *  name stays the user's (set first, it outranks the voice chat's derived one).
 *  The voice chat is marked even when that name is refused (another chat holds
 *  it): it then takes the cheap name, `#N` when that one is held too. */
export async function applyNewSessionTitle(
  runtimeSessionId: string,
  storedSessionId: string | null,
  route: AgentProfileRoute | null,
  requestGateway: RequestGateway,
  voiceSaid?: string,
  { title: chosen }: { title?: null | string } = { title: takeNewSessionTitle() }
): Promise<void> {
  const write = async (params: { session_id: string; title: string; voice_chat?: true }): Promise<boolean> => {
    try {
      const result = await (route
        ? requestGatewayForAgent<SessionTitleResponse>(route.connectionId, route.profile, 'session.title', params)
        : requestGateway<SessionTitleResponse>('session.title', params))

      applySessionTitle(storedSessionId, (result?.title || params.title).trim())

      return true
    } catch (error) {
      notifyError(error, translateNow('sidebar.row.renameFailed'), { durationMs: 0 })

      return false
    }
  }

  const named = chosen ? await write({ session_id: runtimeSessionId, title: chosen }) : false

  if (voiceSaid) {
    await write({ session_id: runtimeSessionId, title: named && chosen ? chosen : voiceChatTitle(voiceSaid), voice_chat: true })
  }
}
