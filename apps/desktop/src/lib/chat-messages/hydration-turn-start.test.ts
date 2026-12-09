import { describe, expect, it } from 'vitest'

import { type ResponseRow, responseSections } from '@/components/assistant-ui/thread/response-group'
import type { SessionMessage } from '@/types/hermes'

import { toChatMessages } from './hydration'

// awareness/session.py::turn_opener: the hidden row opening each wake or digest as its own turn.
const opener = (timestamp: number) => ({
  role: 'user',
  content: '[Awareness: ...]',
  timestamp,
  display_kind: 'hidden',
  display_metadata: { awareness_turn_start: true }
})

// The Awareness Inbox item: the user's reply yesterday, then a wake overnight, then the digest.
const transcript = [
  { role: 'user', content: 'thanks, remind me later', timestamp: 100 },
  { role: 'assistant', content: 'Will do.', timestamp: 110 },
  opener(44_000),
  { role: 'assistant', content: 'Hermes checked your accounts: 1 needs you', timestamp: 44_001 },
  { role: 'assistant', content: '', timestamp: 44_002, display_kind: 'hidden' },
  { role: 'tool', content: '{}', timestamp: 44_003, display_kind: 'hidden', tool_call_id: 'c1' },
  { role: 'user', content: '[Awareness wake] ...', timestamp: 44_004, display_kind: 'hidden' },
  { role: 'assistant', content: 'Dana needs the contract signed by 5pm.', timestamp: 44_010 },
  opener(50_000),
  { role: 'assistant', content: 'Your awareness digest.', timestamp: 50_001 }
] as never as SessionMessage[]

const text = (parts: { type: string; text?: string }[]) => parts.map(part => part.text ?? '').join('')

describe('a wake or digest Hermes opened as its own turn', () => {
  it('never lands under the reply before it', () => {
    const chat = toChatMessages(transcript).filter(message => message.role === 'assistant')

    expect(chat.map(message => [text(message.parts), Boolean(message.turnStart)])).toEqual([
      ['Will do.', false],
      ['Hermes checked your accounts: 1 needs you', true],
      ['Dana needs the contract signed by 5pm.', false],
      ['Your awareness digest.', true]
    ])
  })

  it('is its own response section, timed from itself rather than the prompt of yesterday', () => {
    const rows: ResponseRow[] = toChatMessages(transcript).map(message => ({
      id: message.id,
      role: message.role,
      hasText: true,
      rows: [],
      ...(message.turnStart ? { turnStart: true } : {})
    }))

    const sections = responseSections(rows).filter(section => section.response)

    expect(sections.map(section => section.ids.length)).toEqual([1, 2, 1])
    expect(sections.map(section => section.promptId)).toEqual([rows[0]!.id, undefined, undefined])
  })
})
