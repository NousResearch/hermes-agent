import { expect, it } from 'vitest'

import { splitRuntimeFooter, toRuntimeMessage } from '@/lib/chat-runtime'

import { chatMessageText, toChatMessages } from '.'

const FOOTER = 'fake-model · 5% · ~'

it('draws the same footer under a live reply and under the reopened one, outside its text', () => {
  const live = splitRuntimeFooter(`The answer.\n\n${FOOTER}`, FOOTER)

  const [, reopened] = toChatMessages([
    { content: 'q', id: 1, role: 'user', timestamp: 1 },
    {
      content: 'The answer.',
      display_metadata: JSON.stringify({ runtime_footer: FOOTER }),
      id: 2,
      role: 'assistant',
      timestamp: 2
    }
  ])

  expect(live).toEqual({ footer: FOOTER, text: 'The answer.' })
  expect(reopened.runtimeFooter).toBe(live.footer)
  expect(chatMessageText(reopened)).toBe(live.text)
  expect(toRuntimeMessage(reopened).metadata?.custom?.runtimeFooter).toBe(FOOTER)
})

it('leaves a reply alone when an older gateway names no footer', () => {
  expect(splitRuntimeFooter(`The answer.\n\n${FOOTER}`, undefined)).toEqual({ text: `The answer.\n\n${FOOTER}` })
})
