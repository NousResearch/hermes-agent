import { describe, expect, it } from 'vitest'

import { type ForegroundNoteNative, type NativeNoteRead, readForegroundNote } from './foreground-note'
import type { EnumeratedWindow } from './window-below'

const SELF = 100
const NOTES = 200

const win = (pid: number, app: string, title: string, id = pid): EnumeratedWindow => ({
  app,
  bounds: { height: 600, width: 800, x: 0, y: 0 },
  id,
  pid,
  title
})

const body = 'Intro line.\nThe selected paragraph about tides.\nClosing line.'

const read = (over: Partial<NativeNoteRead> = {}): NativeNoteRead => ({
  app: 'Notes',
  locked: false,
  pid: NOTES,
  sameTitleWindows: 1,
  selectionLength: 'The selected paragraph about tides.'.length,
  selectionStart: body.indexOf('The selected'),
  text: body,
  title: 'Lecture 3',
  ...over
})

function native(windows: EnumeratedWindow[][], noteRead: NativeNoteRead): ForegroundNoteNative & { reads: number } {
  let calls = 0
  const n = {
    reads: 0,
    enumerate: async () => windows[Math.min(calls++, windows.length - 1)],
    read: async () => {
      n.reads += 1

      return noteRead
    }
  }

  return n
}

describe('readForegroundNote', () => {
  it('freezes only the selection and its neighbours from the foreground note', async () => {
    const screen = [
      win(SELF, 'Hermes', 'Hermes'),
      win(NOTES, 'Notes', 'Lecture 3', 1),
      win(NOTES, 'Notes', 'Lecture 3 (copy)', 2)
    ]
    const result = await readForegroundNote(native([screen], read()), SELF)

    expect(result).toEqual({
      ok: true,
      excerpt: {
        after: '\nClosing line.',
        before: 'Intro line.\n',
        selection: 'The selected paragraph about tides.',
        source: 'Notes \u2014 Lecture 3',
        truncated: false
      }
    })
  })

  it('refuses when two Notes windows share the foreground title', async () => {
    const screen = [win(NOTES, 'Notes', 'Lecture 3', 1), win(NOTES, 'Notes', 'Lecture 3', 2)]

    expect(await readForegroundNote(native([screen], read({ sameTitleWindows: 2 })), SELF)).toEqual({
      ok: false,
      reason: 'ambiguous'
    })
  })

  it('refuses when the foreground window changes during the read', async () => {
    const before = [win(NOTES, 'Notes', 'Lecture 3', 1), win(NOTES, 'Notes', 'Lecture 4', 2)]
    const after = [win(NOTES, 'Notes', 'Lecture 4', 2), win(NOTES, 'Notes', 'Lecture 3', 1)]

    expect(await readForegroundNote(native([before, after], read()), SELF)).toEqual({ ok: false, reason: 'changed' })
  })

  it('returns no content for a locked note or another foreground app', async () => {
    const notes = [win(NOTES, 'Notes', 'Lecture 3')]
    expect(await readForegroundNote(native([notes], read({ locked: true, text: body })), SELF)).toEqual({
      ok: false,
      reason: 'locked'
    })

    const other = native([[win(300, 'TextEdit', 'Lecture 3')]], read())
    expect(await readForegroundNote(other, SELF)).toEqual({ ok: false, reason: 'not-notes' })
    expect(other.reads).toBe(0)
  })

  it('caps the selection and neighbouring text', async () => {
    const long = `${'a'.repeat(1000)}${'S'.repeat(5000)}${'z'.repeat(1000)}`
    const result = await readForegroundNote(
      native([[win(NOTES, 'Notes', 'Lecture 3')]], read({ selectionLength: 5000, selectionStart: 1000, text: long })),
      SELF
    )

    expect(result.ok && result.excerpt.selection.length).toBe(4000)
    expect(result.ok && result.excerpt.before.length).toBe(400)
    expect(result.ok && result.excerpt.after).toBe('')
    expect(result.ok && result.excerpt.truncated).toBe(true)
  })
})
