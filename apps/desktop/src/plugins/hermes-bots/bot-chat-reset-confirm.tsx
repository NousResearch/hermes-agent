/**
 * The /new confirmation for a bot's canonical chat (#160991).
 *
 * The composer middleware used to silently rewrite /new to /compact in a
 * canonical Bot Chat, so a reset was impossible and the user was never
 * asked. Now the middleware pauses the send on this dialog instead: the
 * user picks "Archive & Start Fresh", "Compact instead", or cancels.
 *
 * The dialog only resolves the choice — the middleware owns the action
 * (archive + mint a fresh canonical chat, rewrite to /compact, or swallow
 * the /new). Single-flight: one composer send waits at a time.
 */

import { atom, ConfirmDialog, useValue } from '@hermes/plugin-sdk'

import { useBots } from './i18n'

export type BotChatResetChoice = 'cancel' | 'compact' | 'fresh'

export interface BotChatResetRequest {
  /** Display name for the dialog title. */
  botTitle: string
  /** Stored id of the canonical "Bot Chat" row to archive on Fresh. */
  storedSessionId: string
}

/** The open reset request, or null when no confirmation is showing. */
export const $botChatResetRequest = atom<BotChatResetRequest | null>(null)

let pendingResolve: ((choice: BotChatResetChoice) => void) | null = null

/** Show the dialog and wait for the user's choice. */
export function requestBotChatReset(request: BotChatResetRequest): Promise<BotChatResetChoice> {
  $botChatResetRequest.set(request)
  return new Promise<BotChatResetChoice>(resolve => {
    pendingResolve = resolve
  })
}

/** Resolve a waiting choice as cancelled (plugin dispose: never strand a send). */
export function cancelPendingBotChatReset(): void {
  if (pendingResolve !== null) {
    resolveBotChatReset('cancel')
  }
}

function resolveBotChatReset(choice: BotChatResetChoice): void {
  $botChatResetRequest.set(null)
  const resolve = pendingResolve
  pendingResolve = null
  resolve?.(choice)
}

/** Renders nothing unless a reset confirmation is open. Mounted above the composer. */
export function BotChatResetConfirm() {
  const b = useBots()
  const request = useValue($botChatResetRequest)

  if (request === null) {
    return null
  }

  return (
    <ConfirmDialog
      open
      onClose={() => resolveBotChatReset('cancel')}
      onConfirm={() => resolveBotChatReset('fresh')}
      title={b.bot.resetChatTitle(request.botTitle)}
      description={b.bot.resetChatDescription}
      confirmLabel={b.bot.resetChatFresh}
      secondaryAction={{ label: b.bot.resetChatCompact, onClick: () => resolveBotChatReset('compact') }}
    />
  )
}
