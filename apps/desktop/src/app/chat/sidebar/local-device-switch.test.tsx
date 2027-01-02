// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { $confirmRequest } from '@/store/confirm'

import { useLocalDeviceSwitch } from './local-device-switch'

afterEach(() => {
  $confirmRequest.set(null)
  delete window.document.documentElement.dataset.hermesDesktopHost
})

const pickThisDevice = () =>
  renderHook(() => useLocalDeviceSwitch()).result.current.request({ connectionId: 'local', label: 'This device' })

// Electron with no probe bridge fails closed: picking This device asks before any install.
it('asks before installing Hermes on This device when the install cannot be confirmed', async () => {
  void pickThisDevice()

  await expect.poll(() => $confirmRequest.get()).not.toBeNull()
})

// A Webapp tab's `local` is the gateway serving the page: picking it never offers an install.
it('switches a Webapp tab to its own gateway without an install prompt', async () => {
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'

  const picked = pickThisDevice()
  await new Promise(resolve => setTimeout(resolve, 0))

  expect($confirmRequest.get()).toBeNull()
  await expect(picked).resolves.toBe(true)
})
