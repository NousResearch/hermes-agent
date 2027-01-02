import { EventEmitter } from 'events'

import React from 'react'
import { describe, expect, it } from 'vitest'

import Link from './components/Link.js'
import Text from './components/Text.js'
import Ink from './ink.js'

class FakeTty extends EventEmitter {
  columns = 20
  rows = 5
  isTTY = true

  write(_chunk: string | Uint8Array, cb?: (err?: Error | null) => void): boolean {
    cb?.()

    return true
  }
}

describe('LinkHover', () => {
  it('reports the link under a still pointer as the content beneath it changes, and none after a blur', () => {
    const tty = () => new FakeTty() as unknown as NodeJS.WriteStream & NodeJS.ReadStream
    const ink = new Ink({ exitOnCtrlC: false, patchConsole: false, stderr: tty(), stdin: tty(), stdout: tty() })
    const seen: (string | undefined)[] = []

    const show = (node: React.ReactNode) => {
      ink.render(node)
      ink.onRender()
    }

    const link = (url: string) => React.createElement(Link, { url }, 'guide')

    ink.setAltScreenActive(true)
    ink.linkHover.subscribe(() => seen.push(ink.linkHover.url))
    show(link('https://one.example/'))
    ink.dispatchHover(2, 0)
    show(link('https://two.example/'))
    show(React.createElement(Text, null, 'plain'))
    show(link('https://one.example/'))
    ink['handleTerminalFocusChange'](false)
    show(link('https://two.example/'))

    expect(seen).toEqual(['https://one.example/', 'https://two.example/', undefined, 'https://one.example/', undefined])
    ink.unmount()
  })
})
