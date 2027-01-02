import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { Box, renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $mailComposeDrafts, composeDraftFor } from '../app/mailComposeStore.js'
import { MailOverlay } from '../components/mailOverlay.js'
import { DEFAULT_THEME } from '../theme.js'

class FakeInput extends EventEmitter {
  chunks: string[] = []
  isRaw = false
  isTTY = true
  readableLength = 0
  ref = vi.fn()
  setEncoding = vi.fn()
  unref = vi.fn()

  read() {
    const next = this.chunks.shift() ?? null
    this.readableLength = this.chunks.length

    return next
  }

  send(chunk: string) {
    this.chunks.push(chunk)
    this.readableLength = this.chunks.length
    this.emit('readable')
  }

  setRawMode = vi.fn((enabled: boolean) => {
    this.isRaw = enabled
  })
}

const INBOX = 'me@mail.test'
const PREVIEW = `Please wire the deposit today. ${'Every word matters here. '.repeat(8)}Final sentence.`
const RECIPIENTS = Array.from({ length: 6 }, (_, i) => `person-number-${i}@example.com`)

const draft = (id: string) => ({
  draftId: id,
  fingerprint: `fp-${id}`,
  preview: PREVIEW,
  subject: `A subject long enough to run past the end of the row in this terminal ${id}`,
  to: RECIPIENTS
})

const view = {
  inboxes: [
    {
      address: INBOX,
      drafts: [draft('d1'), draft('d2')],
      held: [
        { eventId: 'e1', from: 'stranger@example.com', preview: 'Held words \u001b[8mhidden\u001b[0m', subject: 'Hi' }
      ],
      inboxId: INBOX,
      outboundMode: 'draft_first'
    }
  ]
}

type Action = Record<string, unknown> & { kind: string }

const settle = (ms = 40) => new Promise(resolve => setTimeout(resolve, ms))
const words = (text: string) => stripAnsi(text).replace(/\s+/g, ' ')

/** Mount the real overlay; `answer` decides each write's reply. */
async function mount(answer: (action: Action) => unknown = () => ({ available: true, view })) {
  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 60 })
  let output = ''
  stdout.on('data', chunk => {
    output += chunk.toString()
  })
  const actions: Action[] = []
  const gw = {
    request: vi.fn(async (method: string, params: { action?: Action }) => {
      if (method === 'hermes_mail.status' || !params.action) {
        return { available: true, view }
      }
      actions.push(params.action)

      return answer(params.action)
    })
  }
  const onClose = vi.fn()
  const overlay = (display: 'flex' | 'none') => (
    <Box display={display}>
      <MailOverlay gw={gw as never} onClose={onClose} t={DEFAULT_THEME} />
    </Box>
  )
  const instance = renderSync(overlay('flex'), {
    patchConsole: false,
    stdin: stdin as unknown as NodeJS.ReadStream,
    stdout: stdout as unknown as NodeJS.WriteStream
  })
  await settle()

  return {
    actions,
    /** The whole current screen: a key only paints what changed, so hide the overlay and show it again. */
    frame: async () => {
      instance.rerender(overlay('none'))
      await settle()
      output = ''
      instance.rerender(overlay('flex'))
      await settle()

      return words(output)
    },
    onClose,
    /** Send one key and return what was painted because of it. */
    press: async (key: string) => {
      output = ''
      stdin.send(key)
      await settle()

      return words(output)
    },
    unmount: () => {
      instance.unmount()
      instance.cleanup()
    }
  }
}

type Mounted = Awaited<ReturnType<typeof mount>>

async function compose(ui: Mounted) {
  await ui.press('c')
  await ui.press('friend@example.com')
  await ui.press('\t')
  await ui.press('Plans')
  await ui.press('\t')
  await ui.press('Do not lose this')
}

const failed = { available: true, error_code: 'unavailable', error_message: 'Mail is down' }

beforeEach(() => {
  $mailComposeDrafts.set({})
  // This suite may itself run inside a Hermes turn, whose marker makes Mail refuse writes.
  for (const name of ['HERMES_TURN_LINEAGE', 'HERMES_DELEGATED_CHILD_CONTEXT', 'HERMES_KANBAN_TASK']) {
    vi.stubEnv(name, undefined)
  }

  return () => vi.unstubAllEnvs()
})

describe('MailOverlay approvals', () => {
  it('shows every recipient, the whole subject and the whole preview of the selected draft', async () => {
    const ui = await mount()

    try {
      const painted = await ui.press('2')

      for (const recipient of RECIPIENTS) {
        expect(painted).toContain(recipient)
      }
      expect(painted).toContain('past the end of the row in this terminal')
      expect(painted).toContain('Please wire the deposit today.')
      expect(painted).toContain('[ / ] scroll')
      const scrolled = await ui.press(']')
      expect(scrolled).toContain('Final sentence.')
      expect(await ui.press('[')).toContain('person-number-0@example.com')
      expect(await ui.press('3')).toContain('Held words hidden')
    } finally {
      ui.unmount()
    }
  })

  it('sends only on y, and only the draft that was asked about', async () => {
    const ui = await mount()

    try {
      await ui.press('2')
      await ui.press('j')
      expect(await ui.press('a')).toContain('Press [y] to confirm sending this draft to person-number-0@example.com')
      expect(ui.actions).toEqual([])
      await ui.press('y')
      expect(ui.actions).toEqual([{ draftId: 'd2', fingerprint: 'fp-d2', inboxId: INBOX, kind: 'approve' }])
    } finally {
      ui.unmount()
    }
  })

  it.each([
    ['n', 'n'],
    ['Enter', '\r'],
    ['Esc', '\u001b'],
    ['a again', 'a']
  ])('cancels on %s without sending or closing Mail', async (_name, key) => {
    const ui = await mount()

    try {
      await ui.press('2')
      await ui.press('a')
      await ui.press(key)
      await settle(120) // a lone Esc is held briefly in case it starts a sequence
      await ui.press('y')
      expect(ui.actions).toEqual([])
      expect(ui.onClose).not.toHaveBeenCalled()
    } finally {
      ui.unmount()
    }
  })

  it('refuses to act for the person when a Hermes turn started this TUI', async () => {
    vi.stubEnv('HERMES_TURN_LINEAGE', '1')
    const ui = await mount()

    try {
      await ui.press('2')
      await ui.press('a')
      expect(await ui.press('y')).toContain('Only a person can do this')
      expect(ui.actions).toEqual([])
    } finally {
      ui.unmount()
    }
  })
})

describe('MailOverlay compose', () => {
  it('keeps the message through a failed send, Esc and a reopened overlay, and retries it under one key', async () => {
    const first = await mount(() => failed)
    await compose(first)
    expect(await first.press('\r')).toContain('Mail is down')
    await first.press('\u001b')
    await settle(120)
    first.unmount()

    const second = await mount()

    try {
      expect(await second.press('c')).toContain('Do not lose this')
      await second.press('\r')
      expect(second.actions).toEqual(first.actions)
      expect(second.actions[0]).toMatchObject({
        subject: 'Plans',
        text: 'Do not lose this',
        to: ['friend@example.com']
      })
      expect(second.actions[0]?.idempotencyKey).toBeTruthy()
      expect($mailComposeDrafts.get()).toEqual({})
    } finally {
      second.unmount()
    }
  })

  it('clears the draft of a send that succeeds after Mail was closed', async () => {
    let finish!: (value: unknown) => void
    const ui = await mount(() => new Promise(resolve => (finish = resolve)))
    await compose(ui)
    await ui.press('\r')
    ui.unmount()
    expect(composeDraftFor(INBOX).body).toBe('Do not lose this')
    finish({ available: true, view })
    await settle()
    expect($mailComposeDrafts.get()).toEqual({})
  })

  it('gives an edited message a new key and clears the draft on Ctrl+X', async () => {
    const ui = await mount(() => failed)

    try {
      await compose(ui)
      await ui.press('\r')
      await ui.press('!')
      await ui.press('\r')
      expect(ui.actions.map(a => a.text)).toEqual(['Do not lose this', 'Do not lose this!'])
      expect(ui.actions[1]?.idempotencyKey).not.toBe(ui.actions[0]?.idempotencyKey)
      await ui.press('\u0018')
      expect($mailComposeDrafts.get()).toEqual({})
    } finally {
      ui.unmount()
    }
  })

  it('never shows an old success beside a new send or after its failure', async () => {
    let finish!: (value: unknown) => void
    const replies = [{ available: true, view }, new Promise(resolve => (finish = resolve))]
    const ui = await mount(() => replies.shift())

    try {
      await compose(ui)
      await ui.press('\r')
      expect(await ui.frame()).toContain('Message sent.')
      await compose(ui)
      await ui.press('\r')
      const sending = await ui.frame()
      expect(sending).toContain('Loading…')
      expect(sending).not.toContain('Message sent.')
      finish(failed)
      await settle()
      expect(await ui.frame()).toContain('Mail is down')
      await ui.press('\u001b')
      await settle(120)
      const after = await ui.frame()
      expect(after).toContain('Outbound mode')
      expect(after).not.toContain('Message sent.')
    } finally {
      ui.unmount()
    }
  })
})
