// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { micError } from '@/app/chat/composer/hooks/use-mic-recorder'
import { TEST_CATALOGS } from '@/i18n/catalogs.test-util'
import { en } from '@/i18n/en'
import * as metrics from '@/store/desktop-metrics'
import { $notifications, clearNotifications, notifyError } from '@/store/notifications'

const copy = en.notifications.voice
// Chromium's two refusals: Windows said no to the device, or the app's own permission check did.
const bySystem = () => new DOMException('Permission denied by system', 'NotAllowedError')
const byApp = () => new DOMException('Permission denied', 'NotAllowedError')

const onPlatform = (value: string) => vi.spyOn(window.navigator, 'platform', 'get').mockReturnValue(value)

beforeEach(() => void onPlatform('Win32'))

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  delete document.documentElement.dataset.hermesDesktopHost
})

it('sends the user to Windows Settings only when Windows refused the Desktop app', () => {
  expect(micError(bySystem(), copy).message).toBe(copy.microphoneBlockedByWindows)
  expect(micError(byApp(), copy).message).toBe(copy.microphonePermissionDenied)

  onPlatform('MacIntel')
  expect(micError(bySystem(), copy).message).toBe(copy.microphonePermissionDenied)

  // In a browser tab Windows names the browser, so "turn on Hermes Agent" would be wrong.
  onPlatform('Win32')
  document.documentElement.dataset.hermesDesktopHost = 'browser'
  expect(micError(bySystem(), copy).message).toBe(copy.microphonePermissionDenied)
})

// A toast swaps a message that is too long for its title, which would hide the way out.
it.each(Object.entries(TEST_CATALOGS))('the toast shows the whole Windows hint in %s', (_locale, { notifications }) => {
  clearNotifications()
  notifyError(micError(bySystem(), notifications.voice), notifications.voice.recordingFailed)

  expect($notifications.get()[0]?.message).toBe(notifications.voice.microphoneBlockedByWindows)
})

it('desktop.log names who refused the microphone', () => {
  const logLine = vi.fn()
  vi.stubGlobal('hermesDesktop', { logLine })

  notifyError(micError(bySystem(), copy), copy.recordingFailed)
  notifyError(micError(byApp(), copy), copy.recordingFailed)

  const [system, app] = logLine.mock.calls.map(([line]) => String(line))
  expect(system).toContain('cause: NotAllowedError: Permission denied by system')
  expect(app).toMatch(/cause: NotAllowedError: Permission denied$/)
})

it('counts both refusals as microphone permission', () => {
  const friction = vi.spyOn(metrics, 'recordFriction').mockImplementation(() => {})

  notifyError(micError(bySystem(), copy), copy.recordingFailed)
  notifyError(micError(byApp(), copy), copy.recordingFailed)

  expect(friction.mock.calls.map(call => call[1])).toEqual(['microphone_permission', 'microphone_permission'])
})
