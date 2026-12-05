import { cleanup } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { chatMessageText } from '@/lib/chat-messages'

import { comparableReplyText } from './collapse-duplicate-final'
import { type GatewayFrame, playFrames } from './test-harness'

const SID = 'media-duplicate-completion'
const ANSWER = 'Your report is ready.'
const MEDIA = 'MEDIA:D:/reports/report.pdf'

const toolRound = (id: string): GatewayFrame[] => [
  ['tool.start', { name: 'terminal', tool_id: id, args: { command: 'echo ok' } }],
  ['tool.complete', { name: 'terminal', tool_id: id, result: 'ok' }]
]

const occurrences = (text: string, needle: string) => text.split(needle).length - 1

afterEach(cleanup)

it('settles one reply when only its MEDIA attachment line differs at completion', async () => {
  const messages = await playFrames(SID, [
    ['message.start', {}],
    ['message.delta', { text: `${ANSWER}\n\n${MEDIA}` }],
    ...toolRound('write-report'),
    ['message.interim', { text: `${ANSWER}\n\n${MEDIA}`, already_streamed: true }],
    ...toolRound('cleanup'),
    ['message.delta', { text: `${ANSWER}\n\n${MEDIA}` }],
    ['message.complete', { text: ANSWER }]
  ])

  expect(messages).toHaveLength(1)
  expect(messages[0]).toMatchObject({ interim: false, pending: false })
  const text = chatMessageText(messages[0])

  expect(occurrences(text, ANSWER)).toBe(1)
  expect(occurrences(text, '(#media:')).toBe(1)
  expect(messages[0].parts.filter(part => part.type === 'tool-call')).toHaveLength(2)
})

it('keeps an attachment that only the restreamed live copy carries', async () => {
  const messages = await playFrames(SID, [
    ['message.start', {}],
    ['message.delta', { text: ANSWER }],
    ...toolRound('write-report'),
    ['message.interim', { text: ANSWER, already_streamed: true }],
    ...toolRound('cleanup'),
    ['message.delta', { text: `${ANSWER}\n\n${MEDIA}` }],
    ['message.complete', { text: ANSWER }]
  ])

  expect(messages).toHaveLength(1)
  const text = chatMessageText(messages[0])

  expect(occurrences(text, ANSWER)).toBe(1)
  expect(occurrences(text, '(#media:')).toBe(1)
  expect(messages[0].parts.filter(part => part.type === 'tool-call')).toHaveLength(2)
})

it('does not add a second card when the completion already carries it', async () => {
  const messages = await playFrames(SID, [
    ['message.start', {}],
    ['message.delta', { text: `${ANSWER}\n\n${MEDIA}` }],
    ...toolRound('write-report'),
    ['message.interim', { text: `${ANSWER}\n\n${MEDIA}`, already_streamed: true }],
    ...toolRound('cleanup'),
    ['message.delta', { text: `${ANSWER}\n\n${MEDIA}` }],
    ['message.complete', { text: `${ANSWER}\n\n${MEDIA}` }]
  ])

  expect(messages).toHaveLength(1)
  const text = chatMessageText(messages[0])

  expect(occurrences(text, ANSWER)).toBe(1)
  expect(occurrences(text, '(#media:')).toBe(1)
  expect(messages[0].parts.filter(part => part.type === 'tool-call')).toHaveLength(2)
})

it('settles a text-only interim once when completion carries the same card', async () => {
  const messages = await playFrames(SID, [
    ['message.start', {}],
    ['message.delta', { text: `${ANSWER}\n\n${MEDIA}` }],
    ['message.interim', { text: `${ANSWER}\n\n${MEDIA}`, already_streamed: true }],
    ['message.delta', { text: `${ANSWER}\n\n${MEDIA}` }],
    ['message.complete', { text: `${ANSWER}\n\n${MEDIA}` }]
  ])

  expect(messages).toHaveLength(1)
  const text = chatMessageText(messages[0])

  expect(occurrences(text, ANSWER)).toBe(1)
  expect(occurrences(text, '(#media:')).toBe(1)
})

it('preserves a significant space at text and reasoning boundaries during merging', async () => {
  const messages = await playFrames(SID, [
    ['message.start', {}],
    ['message.delta', { text: 'Hello ' }],
    ['reasoning.delta', { text: 'thinking' }],
    ['message.delta', { text: `world\n\n${MEDIA}` }],
    ...toolRound('write-report'),
    ['message.interim', { text: `Hello world\n\n${MEDIA}`, already_streamed: true }],
    ...toolRound('cleanup'),
    ['message.delta', { text: `Hello world\n\n${MEDIA}` }],
    ['message.complete', { text: 'Hello world' }]
  ])

  expect(messages).toHaveLength(1)
  const text = chatMessageText(messages[0])

  expect(occurrences(text, 'Hello world')).toBe(1)
  expect(text).not.toContain('Helloworld')
  expect(occurrences(text, '(#media:')).toBe(1)
})

it('collapses a no-tool interim when completion strips its attachment', async () => {
  const messages = await playFrames(SID, [
    ['message.start', {}],
    ['message.delta', { text: `${ANSWER}\n\n${MEDIA}` }],
    ['message.interim', { text: `${ANSWER}\n\n${MEDIA}`, already_streamed: true }],
    ['message.delta', { text: `${ANSWER}\n\n${MEDIA}` }],
    ['message.complete', { text: ANSWER }]
  ])

  expect(messages).toHaveLength(1)
  const text = chatMessageText(messages[0])

  expect(occurrences(text, ANSWER)).toBe(1)
  expect(occurrences(text, '(#media:')).toBe(1)
})

it.each([false, true])(
  'preserves authored vertical whitespace when the final carries its card: %s',
  async completionHasCard => {
    const prose = 'Before\n\n\nAfter'
    const streamed = `${prose}\n\n${MEDIA}`

    const messages = await playFrames(SID, [
      ['message.start', {}],
      ['message.delta', { text: streamed }],
      ...toolRound('write-report'),
      ['message.interim', { text: streamed, already_streamed: true }],
      ...toolRound('cleanup'),
      ['message.delta', { text: streamed }],
      ['message.complete', { text: completionHasCard ? streamed : prose }]
    ])

    expect(messages).toHaveLength(1)
    const text = chatMessageText(messages[0])

    expect(occurrences(text, 'Before')).toBe(1)
    expect(occurrences(text, 'After')).toBe(1)
    expect(text).toContain('Before\n\n\nAfter')
    expect(occurrences(text, '(#media:')).toBe(1)
  }
)

it('keeps inline replies with distinct prose out of the collapse', async () => {
  const first = 'MEDIA:/tmp/a.png see [first docs](https://first.test)'
  const second = 'MEDIA:/tmp/a.png see [second docs](https://second.test)'

  const messages = await playFrames(SID, [
    ['message.start', {}],
    ['message.delta', { text: first }],
    ['message.interim', { text: first, already_streamed: true }],
    ...toolRound('docs'),
    ['message.delta', { text: second }],
    ['message.complete', { text: second }]
  ])

  expect(messages).toHaveLength(2)
  expect(chatMessageText(messages[0])).toContain('first docs')
  expect(chatMessageText(messages[1])).toContain('second docs')
})

it('does not restore a generated image that completion deliberately removed', async () => {
  const answer = 'Here is your image.'
  const media = 'MEDIA:/tmp/cat.png'

  const messages = await playFrames(SID, [
    ['message.start', {}],
    ['message.delta', { text: `${answer}\n\n${media}` }],
    ['message.interim', { text: `${answer}\n\n${media}`, already_streamed: true }],
    ['tool.start', { name: 'image_generate', tool_id: 'generate', args: { prompt: 'cat' } }],
    [
      'tool.complete',
      { name: 'image_generate', tool_id: 'generate', result: { success: true, image: '/tmp/cat.png' } }
    ],
    ['message.delta', { text: `${answer}\n\n${media}` }],
    ['message.complete', { text: answer }]
  ])

  expect(messages).toHaveLength(1)
  const text = chatMessageText(messages[0])

  expect(occurrences(text, answer)).toBe(1)
  expect(occurrences(text, '(#media:')).toBe(0)
  expect(messages[0].parts.filter(part => part.type === 'tool-call')).toHaveLength(1)
})

it.each([
  { name: 'a raw attachment line', input: `${ANSWER}\n\n${MEDIA}`, expected: ANSWER },
  {
    name: 'an unquoted path with spaces',
    input: `${ANSWER}\n\nMEDIA:D:/reports/my report.pdf`,
    expected: ANSWER
  },
  {
    name: 'a quoted path with spaces',
    input: `${ANSWER}\n\nMEDIA:"D:/reports/my report.pdf"`,
    expected: ANSWER
  },
  {
    name: 'a closing bracket in the path',
    input: `${ANSWER}\n\nMEDIA:D:/reports/my ] report.pdf`,
    expected: ANSWER
  },
  {
    name: 'a parenthesis in the path',
    input: `${ANSWER}\n\nMEDIA:/tmp/report).pdf`,
    expected: ANSWER
  },
  {
    name: 'trailing sentence punctuation',
    input: 'Before\n\nMEDIA:/tmp/a.pdf.\n\nAfter',
    expected: 'Before\n\nAfter'
  },
  {
    name: 'multiple cards normalized like delivery cleanup',
    input: `Before\n\nMEDIA:/tmp/a.pdf\nMEDIA:/tmp/b.pdf\n\nAfter`,
    expected: 'Before\n\nAfter'
  },
  {
    name: 'literal non-attachment prose',
    input: 'Use MEDIA:token literally',
    expected: 'Use MEDIA:token literally'
  },
  { name: 'authored horizontal whitespace', input: 'a  b', expected: 'a  b' },
  { name: 'authored vertical whitespace', input: 'a\n\n\nb', expected: 'a\n\n\nb' }
])('normalizes only delivery syntax: $name', ({ input, expected }) => {
  expect(comparableReplyText(input)).toBe(expected)
})
