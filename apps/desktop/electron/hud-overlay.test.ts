import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'

import { test } from 'vitest'

import { applyHudElectronOverlay, yieldHudToWindow } from './hud-overlay'

test('a yielded HUD floats again once the app window loses focus', () => {
  let onTop = true

  const hud = {
    isDestroyed: () => false,
    isAlwaysOnTop: () => onTop,
    setAlwaysOnTop(flag: boolean) {
      onTop = flag
    }
  }

  const front = new EventEmitter()

  yieldHudToWindow(hud, front, 'darwin')
  yieldHudToWindow(hud, front, 'darwin')

  assert.equal(onTop, false)
  assert.equal(front.listenerCount('blur'), 1)

  front.emit('blur')

  assert.equal(onTop, true)
})

test('macOS uses the floating window level and all-spaces visibility', () => {
  const calls: string[] = []

  const win = {
    setAlwaysOnTop(flag: boolean, level?: string) {
      calls.push(`alwaysOnTop:${flag}:${level}`)
    },
    setVisibleOnAllWorkspaces(visible: boolean, options?: { visibleOnFullScreen?: boolean }) {
      calls.push(`allWorkspaces:${visible}:${options?.visibleOnFullScreen === true}`)
    }
  }

  applyHudElectronOverlay(win, 'darwin')

  assert.deepEqual(calls, ['alwaysOnTop:true:floating', 'allWorkspaces:true:true'])
})

test('Linux and Windows only set the screen-saver always-on-top level', () => {
  for (const platform of ['linux', 'win32']) {
    const calls: string[] = []

    const win = {
      setAlwaysOnTop(flag: boolean, level?: string) {
        calls.push(`alwaysOnTop:${flag}:${level}`)
      },
      setVisibleOnAllWorkspaces() {
        calls.push('allWorkspaces')
      }
    }

    applyHudElectronOverlay(win, platform)

    assert.deepEqual(calls, ['alwaysOnTop:true:screen-saver'])
  }
})
