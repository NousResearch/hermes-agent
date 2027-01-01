import { PassThrough } from 'stream'

import { renderSync } from '@hermes/ink'
import { stripAnsi } from '@hermes/shared/ansi'
import React from 'react'
import { describe, expect, it } from 'vitest'

import { fmtMsgTimestamp, MessageLine } from '../components/messageLine.js'
import { MAX_HISTORY } from '../config/limits.js'
import { toTranscriptMessages } from '../domain/messages.js'
import { appendTranscriptMessage, capTranscriptHistory } from '../lib/messages.js'
import { DEFAULT_THEME } from '../theme.js'
import type { Msg } from '../types.js'

describe('toTranscriptMessages', () => {
  it('preserves assistant tool-call rows so resume does not drop prior turns', () => {
    const rows = [
      { role: 'user', text: 'first prompt' },
      { role: 'tool', context: 'repo', name: 'search_files', text: 'ignored raw result' },
      { role: 'assistant', text: 'first answer' },
      { role: 'user', text: 'second prompt' }
    ]

    expect(toTranscriptMessages(rows).map(msg => [msg.role, msg.text])).toEqual([
      ['user', 'first prompt'],
      ['assistant', 'first answer'],
      ['user', 'second prompt']
    ])
    expect(toTranscriptMessages(rows)[1]?.tools?.[0]).toContain('Search Files')
  })

  it('marks a resumed failed-turn boundary row noAnswer so /copy skips it', () => {
    const result = toTranscriptMessages([
      { role: 'assistant', text: 'the real answer' },
      { display_kind: 'failed_turn', role: 'assistant', text: 'Your request was not processed.' }
    ])

    expect(result.map(m => m.noAnswer)).toEqual([undefined, true])
  })

  it('skips hidden display_kind rows entirely', () => {
    const rows = [
      { role: 'user', text: 'visible prompt' },
      { role: 'user', text: '[CONTEXT COMPACTION — REFERENCE ONLY]', display_kind: 'hidden' },
      { role: 'assistant', text: 'visible reply' }
    ]

    const result = toTranscriptMessages(rows)
    expect(result.map(msg => msg.text)).toEqual(['visible prompt', 'visible reply'])
    expect(result.every(m => !m.text?.includes('COMPACTION'))).toBe(true)
  })

  it('projects model_switch as an event with replaced text', () => {
    const rows = [
      { role: 'user', text: 'hello' },
      { role: 'user', text: '[System: model changed to gpt-5]', display_kind: 'model_switch' },
      { role: 'assistant', text: 'hi' }
    ]

    const result = toTranscriptMessages(rows)
    expect(result.map(msg => [msg.kind, msg.role, msg.text])).toEqual([
      [undefined, 'user', 'hello'],
      ['event', 'system', expect.not.stringContaining('[System:')],
      [undefined, 'assistant', 'hi']
    ])
  })

  it('projects async_delegation_complete with task_count metadata', () => {
    const rows = [
      { role: 'user', text: 'do work' },
      { role: 'assistant', text: 'done' },
      {
        role: 'user',
        text: '[IMPORTANT: delegation done]',
        display_kind: 'async_delegation_complete',
        display_metadata: { task_count: 3 }
      },
      { role: 'assistant', text: 'merged' }
    ]

    const result = toTranscriptMessages(rows)
    expect(result.map(msg => [msg.kind, msg.text])).toEqual([
      [undefined, 'do work'],
      [undefined, 'done'],
      ['event', expect.stringContaining('3')],
      [undefined, 'merged']
    ])
  })

  it('uses the display-only completion title without exposing the model payload', () => {
    const text = '[ASYNC DELEGATION BATCH COMPLETE — private]\nFull result evidence'
    const title = 'Subagent Task Failed: Review changes'

    const [message] = toTranscriptMessages([
      { role: 'user', text, display_kind: 'async_delegation_complete', display_metadata: { display_text: title } }
    ])

    expect(message).toMatchObject({ kind: 'event', role: 'system', text: title })
    expect(toTranscriptMessages([{ role: 'user', text }])[0]?.text).toBe(text)
  })

  it('projects async_delegation_complete without metadata as generic text', () => {
    const rows = [{ role: 'user', text: 'event', display_kind: 'async_delegation_complete' }]

    const result = toTranscriptMessages(rows)
    expect(result[0]?.kind).toBe('event')
    expect(result[0]?.text).toBeTruthy()
    expect(result[0]?.text).not.toBe('event')
  })

  it("shows a plugin card as a system line with the card's own text, not the model's line", () => {
    const [message] = toTranscriptMessages([
      {
        role: 'user',
        text: '[cwplug posted a card share-1]',
        display_kind: 'plugin_card',
        display_metadata: { display_text: 'Share "deploy-checklist" with your team?' }
      }
    ])

    expect(message).toMatchObject({ kind: 'event', role: 'system', text: 'Share "deploy-checklist" with your team?' })
  })

  it("falls back to the model's bounded line for a stored plugin card row without display_text", () => {
    const [message] = toTranscriptMessages([
      { role: 'user', text: '[cwplug posted a card share-1]', display_kind: 'plugin_card', display_metadata: {} }
    ])

    expect(message).toMatchObject({ kind: 'event', role: 'system', text: '[cwplug posted a card share-1]' })
  })
})

describe('MessageLine', () => {
  it('preserves a separator after compound user prompt glyphs in transcript rows', () => {
    const stdout = new PassThrough()
    const stdin = new PassThrough()
    const stderr = new PassThrough()
    let output = ''

    Object.assign(stdout, { columns: 80, isTTY: false, rows: 24 })
    Object.assign(stdin, { isTTY: false })
    Object.assign(stderr, { isTTY: false })
    stdout.on('data', chunk => {
      output += chunk.toString()
    })

    const t = {
      ...DEFAULT_THEME,
      brand: { ...DEFAULT_THEME.brand, prompt: 'Ψ >' }
    }

    const instance = renderSync(
      React.createElement(MessageLine, {
        cols: 80,
        msg: { role: 'user', text: 'Okay' },
        t
      }),
      {
        patchConsole: false,
        stderr: stderr as unknown as NodeJS.WriteStream,
        stdin: stdin as unknown as NodeJS.ReadStream,
        stdout: stdout as unknown as NodeJS.WriteStream
      }
    )

    instance.unmount()
    instance.cleanup()

    const renderedLine = stripAnsi(output)
      .split('\n')
      .find(line => line.includes('Okay'))

    expect(renderedLine).toContain('Ψ > Okay')
  })

  it('keeps historical thinking blocks collapsed by default', () => {
    const stdout = new PassThrough()
    const stdin = new PassThrough()
    const stderr = new PassThrough()
    let output = ''

    Object.assign(stdout, { columns: 80, isTTY: false, rows: 24 })
    Object.assign(stdin, { isTTY: false })
    Object.assign(stderr, { isTTY: false })
    stdout.on('data', chunk => {
      output += chunk.toString()
    })

    const instance = renderSync(
      React.createElement(MessageLine, {
        cols: 80,
        msg: { kind: 'trail', role: 'system', text: '', thinking: 'step one\nstep two' },
        t: DEFAULT_THEME
      }),
      {
        patchConsole: false,
        stderr: stderr as unknown as NodeJS.WriteStream,
        stdin: stdin as unknown as NodeJS.ReadStream,
        stdout: stdout as unknown as NodeJS.WriteStream
      }
    )

    instance.unmount()
    instance.cleanup()

    const rendered = stripAnsi(output)

    expect(rendered).not.toContain('step one')
    expect(rendered).not.toContain('step two')
  })

  it('keeps live thinking blocks expanded while streaming', () => {
    const stdout = new PassThrough()
    const stdin = new PassThrough()
    const stderr = new PassThrough()
    let output = ''

    Object.assign(stdout, { columns: 80, isTTY: false, rows: 24 })
    Object.assign(stdin, { isTTY: false })
    Object.assign(stderr, { isTTY: false })
    stdout.on('data', chunk => {
      output += chunk.toString()
    })

    const instance = renderSync(
      React.createElement(MessageLine, {
        cols: 80,
        liveDetails: true,
        msg: { kind: 'trail', role: 'system', text: '', thinking: 'step one\nstep two' },
        t: DEFAULT_THEME
      }),
      {
        patchConsole: false,
        stderr: stderr as unknown as NodeJS.WriteStream,
        stdin: stdin as unknown as NodeJS.ReadStream,
        stdout: stdout as unknown as NodeJS.WriteStream
      }
    )

    instance.unmount()
    instance.cleanup()

    const rendered = stripAnsi(output)

    expect(rendered).toContain('step one')
    expect(rendered).toContain('step two')
  })
})

describe('long system rows', () => {
  const renderLine = (msg: Msg) => {
    const stdout = new PassThrough()
    const stdin = new PassThrough()
    const stderr = new PassThrough()
    let output = ''

    Object.assign(stdout, { columns: 80, isTTY: false, rows: 24 })
    Object.assign(stdin, { isTTY: false })
    Object.assign(stderr, { isTTY: false })
    stdout.on('data', chunk => {
      output += chunk.toString()
    })

    const instance = renderSync(React.createElement(MessageLine, { cols: 80, msg, t: DEFAULT_THEME }), {
      patchConsole: false,
      stderr: stderr as unknown as NodeJS.WriteStream,
      stdin: stdin as unknown as NodeJS.ReadStream,
      stdout: stdout as unknown as NodeJS.WriteStream
    })

    instance.unmount()
    instance.cleanup()

    return stripAnsi(output)
  }

  const longBody = `${'word '.repeat(90)}TAIL_MARK_END`

  it('keeps an ordinary long system message collapsed by default', () => {
    const rendered = renderLine({ role: 'system', text: longBody })

    expect(rendered).not.toContain('TAIL_MARK_END')
    expect(rendered).toContain('▸')
  })

  it('opens a side result marked expandedByDefault, with a header that can still collapse it', () => {
    const rendered = renderLine({ expandedByDefault: true, role: 'system', text: longBody })

    expect(rendered).toContain('TAIL_MARK_END')
    expect(rendered).toContain('▾')
  })
})

describe('capTranscriptHistory', () => {
  it('keeps the intro and the newest bounded display rows', () => {
    const intro = { kind: 'intro' as const, role: 'system' as const, text: '' }
    const rows = Array.from({ length: 1_005 }, (_, index) => ({ role: 'user' as const, text: `m${index}` }))
    const capped = capTranscriptHistory([intro, ...rows])

    expect(capped).toHaveLength(MAX_HISTORY)
    expect(capped[0]).toBe(intro)
    expect(capped[1]?.text).toBe(`m${rows.length - (MAX_HISTORY - 1)}`)
    expect(capped.at(-1)?.text).toBe('m1004')
  })
})

describe('display.timestamps (#41531)', () => {
  it('formats a Unix-seconds timestamp as [HH:MM] and rejects garbage', () => {
    const noon = new Date()
    noon.setHours(13, 5, 0, 0)

    expect(fmtMsgTimestamp(noon.getTime() / 1000)).toBe('[13:05]')
    expect(fmtMsgTimestamp(undefined)).toBeNull()
    expect(fmtMsgTimestamp(0)).toBeNull()
    expect(fmtMsgTimestamp(Number.NaN)).toBeNull()
  })

  it('threads persisted transcript timestamps onto rehydrated rows', () => {
    const rows = [
      { role: 'user', text: 'when was this', timestamp: 1_750_000_000 },
      { role: 'assistant', text: 'right then', timestamp: 1_750_000_060 }
    ]

    const result = toTranscriptMessages(rows)
    expect(result[0]?.createdAt).toBe(1_750_000_000)
    expect(result[1]?.createdAt).toBe(1_750_000_060)
  })

  it('stamps live rows at append and preserves supplied times', () => {
    const before = Date.now() / 1000
    const [live] = appendTranscriptMessage([], { role: 'user', text: 'now' })

    expect(live?.createdAt).toBeGreaterThanOrEqual(before - 1)
    expect(live?.createdAt).toBeLessThanOrEqual(Date.now() / 1000 + 1)

    const [kept] = appendTranscriptMessage([], { createdAt: 123, role: 'user', text: 'then' })
    expect(kept?.createdAt).toBe(123)
  })
})
