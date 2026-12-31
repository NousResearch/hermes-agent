import { EventEmitter } from 'node:events'

import { expect, it, vi } from 'vitest'

import { handleDockActivate } from './dock-activate'

const windowStub = (gone = false, visible = false) => {
  const calls: string[] = []

  return {
    calls,
    focus: () => calls.push('focus'),
    isDestroyed: () => gone,
    isFocused: () => false,
    isMinimized: () => false,
    isVisible: () => visible,
    restore: () => calls.push('restore'),
    show: () => calls.push('show')
  }
}

interface Scene {
  answer?: boolean
  hud?: boolean
  mainGone?: boolean
  mainShown?: boolean
}

/** `answer`: what the HUD's page replies; undefined = it never answers. */
async function clickDock({ answer, hud = true, mainGone = false, mainShown = false }: Scene) {
  const ipc = new EventEmitter()
  const main = windowStub(mainGone, mainShown)
  const webContents = {
    send: () => {
      ipc.emit('hermes:hud:yield-answer', { sender: 'another window' }, true)

      if (answer !== undefined) {
        ipc.emit('hermes:hud:yield-answer', { sender: webContents }, answer)
      }
    }
  }

  await handleDockActivate({
    closeHud: () => main.calls.push('close hud'),
    createWindow: () => main.calls.push('create'),
    getHudWindow: () => (hud ? ({ isDestroyed: () => false, webContents } as never) : null),
    getMainWindow: () => main,
    ipc: ipc as never
  })
  expect(ipc.listenerCount('hermes:hud:yield-answer')).toBe(0)

  return main.calls
}

it('a Dock click puts an empty HUD away, and its teardown brings the main window back (#170329)', async () => {
  expect(await clickDock({ answer: true })).toEqual(['close hud'])
  expect(await clickDock({ answer: true, mainGone: true })).toEqual(['close hud', 'create'])
})

it('a Dock click leaves a HUD that holds something, or does not answer, and still shows the main window', async () => {
  expect(await clickDock({ answer: false })).toEqual(['show', 'focus'])
  expect(await clickDock({ hud: false })).toEqual(['show', 'focus'])

  vi.useFakeTimers()

  try {
    const hung = clickDock({})
    await vi.runAllTimersAsync()
    expect(await hung).toEqual(['show', 'focus'])
  } finally {
    vi.useRealTimers()
  }
})

it('a Dock click never closes a HUD beside a main window that is already on screen: that window may hold a draft', async () => {
  expect(await clickDock({ answer: true, mainShown: true })).not.toContain('close hud')
})
