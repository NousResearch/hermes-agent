import { computed } from 'nanostores'

import { chatMessageText } from '@/lib/chat-messages/parts'
import type { ChatMessage } from '@/lib/chat-messages/types'
import { $messages, $selectedStoredSessionId } from '@/store/session'

/** A web address a reply of the chat names. */
export interface ChatLink {
  href: string
  timestamp: number
}

const ADDRESS = /https?:\/\/[^\s<>"'`)\]]+/g

// A stream replaces the message list many times a second; a finished reply keeps its object, so it is read once.
const read = new WeakMap<ChatMessage, string[]>()

function addressesIn(message: ChatMessage): string[] {
  let addresses = read.get(message)

  if (!addresses) {
    addresses = (chatMessageText(message).match(ADDRESS) ?? []).map(address => address.replace(/[.,;:!?]+$/, ''))
    read.set(message, addresses)
  }

  return addresses
}

/** The web links in the replies of the chat on screen, newest first, from the messages this window already holds.
 *  Another chat's links are not read: its transcript is not loaded. */
export const $shownChatLinks = computed([$messages, $selectedStoredSessionId], (messages, sessionId) => {
  const links = new Map<string, ChatLink>()

  for (const message of messages) {
    if (message.role !== 'assistant') {
      continue
    }

    for (const href of addressesIn(message)) {
      links.delete(href)
      links.set(href, { href, timestamp: message.timestamp ?? 0 })
    }
  }

  return { links: [...links.values()].reverse(), sessionId }
})
