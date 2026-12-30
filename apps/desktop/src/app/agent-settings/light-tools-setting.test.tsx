// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { LightToolsState } from '../../../electron/user-device/bridge-types'

import { LightToolsSetting } from './light-tools-setting'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const state = (status: LightToolsState['status'], more: Partial<LightToolsState> = {}): LightToolsState => ({
  installed: [],
  megabytes: 89,
  status,
  tools: ['git', 'cua-driver'],
  ...more
})

function bridge(...answers: LightToolsState[]) {
  const tools = vi.fn()
  answers.forEach(answer => tools.mockResolvedValueOnce(answer))
  const authorize = vi.fn()
  const setMode = vi.fn()
  vi.stubGlobal('hermesDesktop', { userDevice: { authorize, setMode, tools }, remoteOnlyBackend: true })
  return { authorize, setMode, tools }
}

it('names what it downloads and how much, and installing never grants access', async () => {
  const { authorize, setMode, tools } = bridge(
    state('missing'),
    state('failed'),
    state('installed', { megabytes: 0 }),
    state('missing')
  )
  render(<LightToolsSetting offer />)
  const button = (name: string) => screen.findByRole('button', { name })
  const install = await button('Install')
  expect(screen.getByText(/Git Bash \+ cua-driver.*89 MB.*no device access/)).toBeTruthy()
  fireEvent.click(install)
  await screen.findByRole('alert')
  fireEvent.click(await button('Retry'))
  const remove = await button('Remove')
  expect(screen.getByText(/new chats/)).toBeTruthy()
  fireEvent.click(remove)
  await button('Install')
  expect(tools.mock.calls.flat()).toEqual(['state', 'install', 'install', 'remove'])
  expect(authorize).not.toHaveBeenCalled()
  expect(setMode).not.toHaveBeenCalled()
})

it('offers nothing while access is off, but what was downloaded can still be removed', async () => {
  bridge(state('missing'))
  const { container, unmount } = render(<LightToolsSetting offer={false} />)
  await vi.waitFor(() => expect(window.hermesDesktop!.userDevice!.tools).toHaveBeenCalled())
  expect(container.childElementCount).toBe(0)
  unmount()
  bridge(state('installed', { megabytes: 0, tools: ['cua-driver'] }))
  render(<LightToolsSetting offer={false} />)
  expect(await screen.findByRole('button', { name: 'Remove' })).toBeTruthy()
  expect(screen.getByText('Computer use')).toBeTruthy()
  for (const status of ['missing', 'failed', 'cancelled'] as const) {
    cleanup()
    bridge(state(status, { installed: ['git'], tools: ['cua-driver'] }))
    render(<LightToolsSetting offer={false} />)
    expect(await screen.findByRole('button', { name: 'Remove' })).toBeTruthy()
    expect(screen.getByText('Commands')).toBeTruthy()
    expect(screen.getByText('Git Bash')).toBeTruthy()
  }
})

it('shows Git being unpacked as soon as access is turned on', async () => {
  bridge(state('missing'), state('installing', { megabytes: 0, tools: ['git'] }))
  const { rerender } = render(<LightToolsSetting offer={false} />)
  await vi.waitFor(() => expect(window.hermesDesktop!.userDevice!.tools).toHaveBeenCalled())
  rerender(<LightToolsSetting offer />)
  expect(await screen.findByRole('button', { name: 'Cancel' })).toBeTruthy()
  expect(screen.getByText('Git Bash')).toBeTruthy()
})
