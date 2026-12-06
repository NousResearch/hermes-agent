import { Codecs, persistentAtom } from '@/lib/persisted'

/** Whether the chat stage's floating agent chip shows just its orb. One
 *  global preference: the chip is the same control on every chat surface
 *  (primary and split tiles), so hiding the name once hides it everywhere. */
export const $chatAgentChipCompact = persistentAtom(
  'hermes.desktop.chatAgentChipCompact.v1',
  false,
  Codecs.bool
)
