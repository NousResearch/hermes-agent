import { PassThrough } from 'node:stream'

import React, { useLayoutEffect, useState } from 'react'
import { expect, it, vi } from 'vitest'

import Text from '../components/Text.js'
import { InputEvent } from '../events/input-event.js'
import { renderSync } from '../root.js'

import useInput from './use-input.js'
import useStdin from './use-stdin.js'

it('a key that arrives as a frame commits reaches the handler of that frame', async () => {
  const seen: string[] = []
  let show!: (menu: string) => void

  function App() {
    const [menu, setMenu] = useState('closed')
    const { inputEmitter } = useStdin()

    show = setMenu
    useInput(() => seen.push(menu))
    useLayoutEffect(() => {
      if (menu === 'open') {
        inputEmitter?.emit('input', Object.assign(Object.create(InputEvent.prototype), { input: 'x', key: {} }))
      }
    }, [inputEmitter, menu])

    return <Text>{menu}</Text>
  }

  const stdin = Object.assign(new PassThrough(), { isTTY: true, ref: vi.fn(), setRawMode: vi.fn(), unref: vi.fn() })
  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
  const app = renderSync(<App />, { patchConsole: false, stdin: stdin as any, stdout: stdout as any })

  try {
    await new Promise(resolve => setTimeout(resolve, 50))
    show('open')
    await vi.waitFor(() => expect(seen).toEqual(['open']))
  } finally {
    app.unmount()
  }
})
