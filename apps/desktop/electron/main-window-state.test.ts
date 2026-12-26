import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import type { BrowserWindow } from 'electron'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { createMainWindowState } from './main-window-state'

let dir: string
let filePath: string

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'main-window-state-'))
  filePath = path.join(dir, 'nested', 'window-state.json')
})

afterEach(() => fs.rmSync(dir, { recursive: true, force: true }))

function setup(writeFile = (target: string, data: string) => fs.writeFileSync(target, data)) {
  let maximized = false

  const win = Object.assign(new EventEmitter(), {
    getNormalBounds: () => ({ x: 10, y: 20, width: 1000, height: 700 }),
    isDestroyed: () => false,
    isFullScreen: () => false,
    isMaximized: () => maximized,
    isMinimized: () => false,
    maximize: vi.fn(() => void (maximized = true))
  })

  const onError = vi.fn()
  const window = win as unknown as BrowserWindow
  const state = createMainWindowState({ filePath, getWindow: () => window, onError, writeFile })

  const persist = () => {
    state.schedulePersist()
    state.schedulePersist.flush()
  }

  return { onError, persist, state, win, window }
}

test('round-trips the restored bounds and maximized flag', () => {
  const { persist, state, win, window } = setup()

  expect(state.read()).toBeNull()
  state.restoreMaximized(window, false)
  expect(win.maximize).toHaveBeenCalledOnce()
  persist()

  expect(state.read()).toMatchObject({ x: 10, y: 20, width: 1000, height: 700, isMaximized: true })
})

test('a hidden boot maximizes on its first show and never saves the flag as lost', () => {
  const { persist, state, win, window } = setup()

  state.restoreMaximized(window, true)
  persist()
  expect(win.maximize).not.toHaveBeenCalled()
  expect(fs.existsSync(filePath)).toBe(false)

  win.emit('show')
  win.emit('show')
  expect(win.maximize).toHaveBeenCalledOnce()
  persist()
  expect(state.read()?.isMaximized).toBe(true)
})

test('reports a failed write instead of throwing', () => {
  const failure = new Error('disk full')

  const { onError, persist } = setup(() => {
    throw failure
  })

  persist()
  expect(onError).toHaveBeenCalledWith(failure)
})
