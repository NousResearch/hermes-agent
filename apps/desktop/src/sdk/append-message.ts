import { type ChatMessage, textPart } from '@/lib/chat-messages'
import { $gateway } from '@/store/gateway'
import { $activeSessionId, $messages, setMessages, touchSessionActivity } from '@/store/session'
import { $sessionStates, requestForOwnedSession } from '@/store/session-states'

interface AppendOptions {
  clientId?: string
  role?: string
  sessionId?: null | string
  text?: string
}

interface AppendReceipt {
  id: number
  message_uid: string
  ok: true
}

/** The boolean acknowledges dispatch, not persistence. Retain clientId when
 * retrying after a disconnect; the owner returns the original durable receipt. */
export function appendMessage(opts: AppendOptions = {}): boolean {
  const body = String(opts.text ?? '').trim()

  const role = String(opts.role ?? 'assistant')
    .trim()
    .toLowerCase()

  const runtimeId = String(opts.sessionId || $activeSessionId.get() || '').trim()

  if (!body || !runtimeId || (role !== 'user' && role !== 'assistant')) {
    return false
  }

  const clientId = opts.clientId ?? randomUuid()
  void requestForOwnedSession<AppendReceipt>(
    runtimeId,
    async (method, params) => {
      const gateway = $gateway.get()

      if (!gateway) {
        throw new Error('Hermes gateway unavailable')
      }

      return gateway.request(method, params)
    },
    'session.append_message',
    { session_id: runtimeId, role, content: body, client_id: clientId }
  )
    .then(receipt => {
      if (receipt.ok !== true || !Number.isInteger(receipt.id) || !receipt.message_uid) {
        throw new Error('Invalid session.append_message receipt')
      }

      const message: ChatMessage = {
        id: `external-${receipt.message_uid}`,
        rowId: receipt.id,
        messageUid: receipt.message_uid,
        role,
        parts: [textPart(body)]
      }

      const represented = (messages: ChatMessage[]) =>
        messages.some(item => item.messageUid === receipt.message_uid || item.rowId === receipt.id)

      // Read both views before publishing. A replay can already be hydrated in just one.
      const active = $activeSessionId.get() === runtimeId
      const inChat = active && represented($messages.get())
      const stored = $sessionStates.get()[runtimeId]
      const inSession = stored && represented(stored.messages)

      if (active && !inChat) {
        setMessages(messages => [...messages, message])
      }

      const states = $sessionStates.get()
      const target = states[runtimeId]

      if (target && !represented(target.messages)) {
        $sessionStates.set({ ...states, [runtimeId]: { ...target, messages: [...target.messages, message] } })
      }

      if (!inChat && !inSession) {
        touchSessionActivity(runtimeId, { preview: body })
      }
    })
    .catch(error => {
      console.warn('session.append_message failed', error)
    })

  return true
}

import { randomUuid } from '@hermes/shared'
