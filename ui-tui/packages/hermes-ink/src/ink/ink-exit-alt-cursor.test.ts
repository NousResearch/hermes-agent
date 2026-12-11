import { EventEmitter } from 'events'

import React from 'react'
import { describe, expect, it } from 'vitest'

import Text from './components/Text.js'
import Ink from './ink.js'

class FakeTty extends EventEmitter {
  chunks: string[] = []
  columns = 40
  rows = 8
  isTTY = true

  write(chunk: string | Uint8Array, cb?: (err?: Error | null) => void): boolean {
    this.chunks.push(typeof chunk === 'string' ? chunk : Buffer.from(chunk).toString('utf8'))
    cb?.()

    return true
  }
}

function makeInk() {
  const stdout = new FakeTty()
  const stdin = new FakeTty()
  const stderr = new FakeTty()

  const ink = new Ink({
    exitOnCtrlC: false,
    patchConsole: false,
    stderr: stderr as unknown as NodeJS.WriteStream,
    stdin: stdin as unknown as NodeJS.ReadStream,
    stdout: stdout as unknown as NodeJS.WriteStream
  })

  return { ink, stdout, stdin, stderr }
}

type InkPrivate = {
  cursorDeclaration: { node: unknown; relativeX: number; relativeY: number } | null
  displayCursor: { x: number; y: number } | null
}
const peek = (ink: Ink): InkPrivate => ink as unknown as InkPrivate

// Closes the "caret vanishes after Ctrl+G" bug: exitAlternateScreen() used to
// end with an unconditional \x1b[?25l ("hide cursor (Ink manages)"). On the
// main screen the focused composer's caret IS the hardware cursor (native
// cursor mode via useDeclaredCursor), and nothing re-shows it after a
// suspend/resume: the declared-cursor park only MOVES the cursor, and the
// composer's ?25h write is gated on a hideHardwareCursor transition that
// never fires across an editor handoff. The handoff must therefore restore
// visibility based on whether a caret is actually declared.
describe('Ink.exitAlternateScreen cursor visibility', () => {
  function handoffOutput(ink: Ink, stdout: FakeTty): string {
    const before = stdout.chunks.length

    ink.exitAlternateScreen()

    return stdout.chunks.slice(before).join('')
  }

  it('shows the hardware cursor on the main screen when a caret is declared', () => {
    const { ink, stdout } = makeInk()

    ink.render(React.createElement(Text, null, 'hello'))
    ink.onRender()
    // Simulates the focused composer: useDeclaredCursor published a caret.
    peek(ink).cursorDeclaration = { node: {}, relativeX: 0, relativeY: 0 }

    const out = handoffOutput(ink, stdout)

    expect(out).toContain('\x1b[?25h')
    expect(out).not.toContain('\x1b[?25l')

    ink.unmount()
  })

  it('hides the cursor on the main screen when no caret is declared', () => {
    const { ink, stdout } = makeInk()

    ink.render(React.createElement(Text, null, 'hello'))
    ink.onRender()
    // Blurred input / active selection / placeholder: no declaration.
    peek(ink).cursorDeclaration = null

    const out = handoffOutput(ink, stdout)

    expect(out).toContain('\x1b[?25l')
    expect(out).not.toContain('\x1b[?25h')

    ink.unmount()
  })

  it('keeps hiding the cursor in alt/fullscreen mode even with a declared caret', () => {
    const { ink, stdout } = makeInk()

    ink.setAltScreenActive(true)
    ink.render(React.createElement(Text, null, 'hello'))
    ink.onRender()
    peek(ink).cursorDeclaration = { node: {}, relativeX: 0, relativeY: 0 }

    const out = handoffOutput(ink, stdout)

    // Alt-screen: Ink anchors the physical cursor and draws its own UI,
    // so the handoff must not leave the hardware cursor visible.
    expect(out).toContain('\x1b[?25l')
    expect(out).not.toContain('\x1b[?25h')

    ink.unmount()
  })
})