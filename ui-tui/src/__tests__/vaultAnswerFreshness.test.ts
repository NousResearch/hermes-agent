import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { $overlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { rememberServerRequest, resetServerRequestsForTests } from '../app/serverRequestStore.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { useMainApp } from '../app/useMainApp.js'

const mounted: Array<() => void> = []
afterEach(() => {
  for (const unmount of mounted.splice(0)) { unmount() }
  vi.useRealTimers()
  resetServerRequestsForTests()
  resetOverlayState()
  resetUiState()
})

type Actions = ReturnType<typeof useMainApp>['appActions']

const CARDS = [
  ['vaultUnlock', (actions: Actions) => actions.answerVaultUnlock('typed')],
  ['vaultSaveLogin', (actions: Actions) => actions.answerVaultSaveLogin('user', 'typed')],
  ['vaultCode', (actions: Actions) => actions.answerVaultCode('123456')]
] as const

it.each(CARDS)('%s: an answer to a replaced card neither goes out nor closes the new card', async (key, answer) => {
  vi.useFakeTimers()
  resetUiState()

  const gw = Object.assign(new EventEmitter(), {
    attached: true, isCanonical: true, drain: () => {}, getLogTail: () => '', kill: () => {}, recordLog: () => {},
    request: vi.fn((_method: string) => new Promise(() => {}))
  })

  let app!: ReturnType<typeof useMainApp>

  function Harness() {
    app = useMainApp(gw as never)

    return null
  }

  const stream = () => Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
  // useMainApp's input hooks need raw mode, or Ink swaps the tree for an error panel.
  const stdin = Object.assign(new PassThrough(), { isTTY: true, ref: () => {}, setRawMode: () => {}, unref: () => {} })
  const instance = renderSync(React.createElement(Harness), { patchConsole: false, stderr: stream() as never, stdin: stdin as never, stdout: stream() as never })
  mounted.push(() => { instance.unmount(); instance.cleanup() })
  patchUiState({ sid: 'owner' })

  const open = (requestId: string) => {
    const respond = vi.fn()
    const card = { backend: '', displayName: '', hint: '', origin: '', requestId, site: '' }
    rememberServerRequest({ id: requestId, respond } as never)
    patchOverlayState({ [key]: card })

    return { card, respond }
  }

  const first = open('srq-1')
  await vi.advanceTimersByTimeAsync(50)
  const stale = app.appActions

  const second = open('srq-2')
  answer(stale)
  expect(first.respond).not.toHaveBeenCalled()
  expect($overlayState.get()[key]).toBe(second.card)

  await vi.advanceTimersByTimeAsync(50)
  answer(app.appActions)
  expect(second.respond).toHaveBeenCalledOnce()
  expect($overlayState.get()[key]).toBeNull()
  expect(getUiState().status).toBe('running…')
})
