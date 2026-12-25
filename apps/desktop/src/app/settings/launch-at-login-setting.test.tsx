import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import { en } from '@/i18n/en'

import { LaunchAtLoginSetting } from './launch-at-login-setting'

const errors = vi.hoisted(() => vi.fn())
vi.mock('@/store/notifications', () => ({ notifyError: errors }))
vi.mock('@/lib/haptics', () => ({ triggerHaptic: vi.fn() }))

const original = window.hermesDesktop
const c = en.settings.config

function bridge(initial: boolean) {
  let registered = initial

  const api = {
    get: vi.fn(async () => registered),
    set: vi.fn(async (on: boolean) => (registered = on))
  }

  window.hermesDesktop = { ...original, launchAtLogin: api }

  return {
    api,
    changeOutside: (on: boolean) => {
      registered = on
    }
  }
}

const row = () => screen.getByRole('switch', { name: c.launchAtLoginTitle })
const checked = () => row().getAttribute('aria-checked')
const ready = () => waitFor(() => expect(row().hasAttribute('disabled')).toBe(false))

afterEach(() => {
  cleanup()
  window.hermesDesktop = original
  vi.clearAllMocks()
})

test('is absent where Hermes cannot own a login item', () => {
  window.hermesDesktop = { ...original, launchAtLogin: undefined }
  const { container } = render(<LaunchAtLoginSetting />)

  expect(container.childElementCount).toBe(0)
})

test('shows what Windows reports, writes only on a click, and follows Task Manager', async () => {
  const { api, changeOutside } = bridge(false)

  render(<LaunchAtLoginSetting />)
  await ready()
  expect(checked()).toBe('false')
  expect(api.set).not.toHaveBeenCalled()

  fireEvent.click(row())
  await waitFor(() => expect(checked()).toBe('true'))
  expect(api.set).toHaveBeenCalledExactlyOnceWith(true)

  changeOutside(false)
  fireEvent.focus(window)
  await waitFor(() => expect(checked()).toBe('false'))
})

test('a refused write is reported and the row returns to the real state', async () => {
  const { api } = bridge(false)
  const failure = new Error('Windows did not save the startup setting')

  api.set.mockRejectedValue(failure)
  render(<LaunchAtLoginSetting />)
  await ready()
  fireEvent.click(row())
  await waitFor(() => expect(errors).toHaveBeenCalledWith(failure, c.autosaveFailed))
  await ready()
  expect(checked()).toBe('false')
})

test('a slow earlier read cannot overwrite a newer one', async () => {
  const { api } = bridge(true)
  let finishFirst!: (on: boolean) => void

  api.get.mockImplementationOnce(() => new Promise(resolve => (finishFirst = resolve)))
  render(<LaunchAtLoginSetting />)
  fireEvent.focus(window)
  await waitFor(() => expect(checked()).toBe('true'))
  await act(async () => finishFirst(false))
  expect(checked()).toBe('true')
})
