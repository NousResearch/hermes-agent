import { describe, expect, it } from 'vitest'

import { parseStoredToolResult } from '@/lib/chat-messages/tool-parts'

import { splitRunItems, technicalTrace } from './fallback'
import { buildToolView, toolCopyPayload, type ToolPart } from './fallback-model'

describe('splitRunItems', () => {
  it('collapses a stretch of activity into one run', () => {
    expect(splitRunItems(['read_file', 'search_files', 'terminal'])).toEqual([{ end: 2, kind: 'run', start: 0 }])
  })

  it('keeps a card at the point in the turn where it happened', () => {
    // Read, edit, read has to stay in that order — a summary, the diff, then a
    // second summary — rather than sorting the diffs to one end.
    expect(splitRunItems(['read_file', 'patch', 'read_file', 'terminal'])).toEqual([
      { end: 0, kind: 'run', start: 0 },
      { index: 1, kind: 'card' },
      { end: 3, kind: 'run', start: 2 }
    ])
  })

  it('does not let adjacent cards merge into a run', () => {
    expect(splitRunItems(['patch', 'write_file'])).toEqual([
      { index: 0, kind: 'card' },
      { index: 1, kind: 'card' }
    ])
  })

  it('passes a part that is not a tool call through as its own card', () => {
    expect(splitRunItems(['read_file', '', 'read_file'])).toEqual([
      { end: 0, kind: 'run', start: 0 },
      { index: 1, kind: 'card' },
      { end: 2, kind: 'run', start: 2 }
    ])
  })
})

describe('technicalTrace', () => {
  it('indents object payloads and persisted JSON strings', () => {
    expect(technicalTrace({ offset: 2, path: '/tmp/demo.txt' }, '{"success":true,"lines":["a","b"]}')).toBe(
      'Arguments:\n{\n  "offset": 2,\n  "path": "/tmp/demo.txt"\n}\n\nResult:\n{\n  "success": true,\n  "lines": [\n    "a",\n    "b"\n  ]\n}'
    )
  })

  it('leaves scalar strings untouched', () => {
    expect(technicalTrace(undefined, 'plain text')).toBe('Result:\nplain text')
    expect(technicalTrace(undefined, '"already quoted"')).toBe('Result:\n"already quoted"')
  })
})

// A Discord or Telegram id past 2^53: JSON.parse turns ...7553 into ...7600.
describe('numbers a double cannot hold in a tool result', () => {
  const text = '{"channel_id":1234567890123457553,"members":[{"id":-1002345678901234567,"role":"admin"}],"count":2}'

  it.each([
    ['live', text],
    ['reopened', parseStoredToolResult(text)]
  ])('keeps every digit in the details, Copy and the payload of a %s result', (_name, result) => {
    const part = { args: {}, isError: false, result, toolName: 'discord_admin', type: 'tool-call' } as ToolPart
    const view = buildToolView(part, '')

    expect(view.detail).toContain('Channel Id: 1234567890123457553')
    expect(toolCopyPayload(part, view).text).toBe(view.detail)
    expect(technicalTrace(undefined, result)).toMatch(
      /^Result:\n\{\n {2}"channel_id": 1234567890123457553,[^]*"id": -1002345678901234567,/
    )
  })

  it.each(['1e-400', '1e999', '-0', '0.12345678901234567891'])('keeps %s in the payload and the details', number => {
    const result = parseStoredToolResult(`{"x":${number}}`)

    expect(technicalTrace(undefined, result)).toBe(`Result:\n{\n  "x": ${number}\n}`)
    expect(buildToolView({ args: {}, result, toolName: 'x', type: 'tool-call' } as ToolPart, '').detail).toContain(
      number
    )
  })

  it('does not take a long id for a title, a detail text or an error', () => {
    const detail = (result: string) =>
      buildToolView({ args: {}, result, toolName: 'x', type: 'tool-call' } as ToolPart, '').detail

    expect(detail('{"result":[{"id":1234567890123457553,"username":"Ada"}]}')).toMatch(/1234567890123457553.*Ada/)
    expect(detail('{"context":1234567890123457553,"answer":"approved"}')).toContain('approved')
    expect(detail('{"error":-0,"answer":"approved"}')).toContain('approved')
  })

  it('leaves an ordinary stored result parsed', () => {
    expect(parseStoredToolResult('{"id":"1234567890123457553","n":9007199254740991,"half":0.50,"k":1e3}')).toEqual({
      half: 0.5,
      id: '1234567890123457553',
      k: 1000,
      n: 9007199254740991
    })
  })
})
