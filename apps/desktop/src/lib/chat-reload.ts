import type { ReloadAllResult } from '@hermes/shared'

import { invalidateSlashCompletions } from '@/lib/slash-completion-cache'
import { activeGateway } from '@/store/gateway'
import { notify, notifyError } from '@/store/notifications'
import { $activeSessionId } from '@/store/session'
import { ambientRequestFor } from '@/store/session-gone-latch'
import { requestForOwnedSession } from '@/store/session-states'
import { refreshToolMediaOwners } from '@/store/tool-media-owners'

export interface ChatReloadOptions {
  always?: boolean
  answer?: string
  confirm?: boolean
}

/**
 * Reload `.env`, plugins, MCP servers and skills into `sessionId` on the backend that owns it
 * (`reload.all`, #159205). When the reload takes effect, refreshes Desktop's `/` completions and
 * tool-media renderers so new skills, plugin slash commands and tools show up immediately.
 */
export async function reloadChat(
  gateway: Parameters<typeof ambientRequestFor>[0],
  sessionId: null | string | undefined,
  options: ChatReloadOptions = {}
): Promise<ReloadAllResult> {
  const result = await requestForOwnedSession<ReloadAllResult>(sessionId, ambientRequestFor(gateway), 'reload.all', {
    session_id: sessionId ?? undefined,
    ...(options.confirm ? { confirm: true } : {}),
    ...(options.always ? { always: true } : {}),
    ...(options.answer ? { answer: options.answer } : {})
  })

  if (result?.status === 'reloaded') {
    refreshToolMediaOwners()
    invalidateSlashCompletions()
  }

  return result
}

/**
 * ⌘K Command Palette entry ("Reload tools, MCP and skills", #159205). Choosing the palette action is
 * the user's explicit consent, so `confirm: true` runs in one step against the active chat's owner.
 */
export async function reloadActiveChatFromPalette(): Promise<void> {
  const gateway = activeGateway()
  const sessionId = $activeSessionId.get()

  if (!gateway || !sessionId) {
    notify({
      id: 'chat-reload-no-session',
      kind: 'info',
      message: 'Open or start a chat first, or type /reload in a chat.'
    })

    return
  }

  try {
    const result = await reloadChat(gateway, sessionId, { confirm: true })
    const summary = [result?.output, result?.message]
      .filter(Boolean)
      .join('\n')
      .replace(/^ {2}/gm, '')
      .trim()

    notify({
      id: 'chat-reload',
      kind: result?.status === 'busy' ? 'warning' : 'success',
      message: summary || 'Reloaded .env, plugins, MCP servers and skills.'
    })
  } catch (err) {
    notifyError('Reload failed', err instanceof Error ? err.message : String(err))
  }
}
