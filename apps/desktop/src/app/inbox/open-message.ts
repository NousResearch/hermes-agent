import type { InboxItem } from '@/store/inbox'
import { requestMessageReveal } from '@/store/message-reveal'
import { $activeGatewayProfile } from '@/store/profile'

import { openHermesChat } from '../chat/hermes-chat'
import type { OpenSessionNavigate } from '../open-session'

/**
 * An Inbox message row's door: open the profile's ongoing chat by its name (the
 * row's chat is the canonical Bot Chat), then ask its thread to reveal the
 * message (scroll, brief highlight, composer focus; "gone" when the backend
 * found no row for it). Resolves to the opened chat id, or null when nothing
 * opened.
 */
export async function openInboxMessage(item: InboxItem, navigate: OpenSessionNavigate): Promise<null | string> {
  const opened = await openHermesChat(item.profile || $activeGatewayProfile.get(), navigate)

  if (opened) {
    requestMessageReveal(opened, item.message_id ?? null)
  }

  return opened
}
