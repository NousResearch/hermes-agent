// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { LightRipgrepSetting } from './light-ripgrep-setting'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it('has no affordance without the Light bridge', () => {
  const { container } = render(<LightRipgrepSetting />)
  expect(container.childElementCount).toBe(0)
})

it('discloses device scope and never toggles execution while cancelling, retrying or removing', async () => {
  const authorize = vi.fn()
  const setMode = vi.fn()
  const pending = Promise.withResolvers<unknown>()
  const answer = (status: string) => ({ status, version: '1.0.0' })
  const ripgrep = vi
    .fn()
    .mockResolvedValueOnce(answer('missing'))
    .mockReturnValueOnce(pending.promise)
    .mockResolvedValueOnce(answer('cancelled'))
    .mockResolvedValueOnce(answer('failed'))
    .mockResolvedValueOnce(answer('installed'))
    .mockResolvedValueOnce(answer('missing'))
  vi.stubGlobal('hermesDesktop', { userDevice: { authorize, ripgrep, setMode }, remoteOnlyBackend: true })
  render(<LightRipgrepSetting />)
  const button = (name: string) => screen.findByRole('button', { name })
  const install = await button('Install')
  expect(screen.getByText(/GitHub.*no .*access/i)).toBeTruthy()
  expect(ripgrep.mock.calls).toEqual([['state']])
  fireEvent.click(install)
  fireEvent.click(await button('Cancel'))
  const retry = await button('Retry')
  pending.resolve(answer('cancelled'))
  fireEvent.click(retry)
  await screen.findByRole('alert')
  fireEvent.click(await button('Retry'))
  fireEvent.click(await button('Remove'))
  await button('Install')
  expect(ripgrep.mock.calls.flat()).toEqual(['state', 'install', 'cancel', 'install', 'install', 'remove'])
  expect(authorize).not.toHaveBeenCalled()
  expect(setMode).not.toHaveBeenCalled()
})
