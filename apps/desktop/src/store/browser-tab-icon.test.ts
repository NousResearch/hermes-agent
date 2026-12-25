// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { ProfileInfo } from '@/types/hermes'

import { makeSessionInfo } from '../test/session-info'

import { installBrowserTabIcon } from './browser-tab-icon'
import { $portalAgentPhotos, setPortalAgentAvatar } from './portal-agent-avatar'
import { $profiles } from './profile'
import { $selectedStoredSessionId, $sessions, setSessions } from './session'
import { $shellChoice } from './shell-variant'

const HERMES = 'http://localhost/hermes.png'
const WRITER = 'data:image/png;base64,d3JpdGVy'
const ANALYST = 'data:image/png;base64,YW5hbHlzdA=='

const images: FakeImage[] = []

class FakeImage {
  naturalHeight = 256
  naturalWidth = 256
  onerror: (() => void) | null = null
  onload: (() => void) | null = null
  src = ''
  constructor() {
    images.push(this)
  }
}

let drawn = ''
let link: HTMLLinkElement
let uninstall = () => {}

const profiles = (...names: string[]) => names.map(name => ({ name }) as ProfileInfo)

beforeEach(() => {
  images.length = 0
  document.documentElement.dataset.hermesDesktopHost = 'browser'
  vi.stubGlobal('Image', FakeImage)
  // The "drawing" is the artwork's own source, so the favicon says whose it is.
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(
    () =>
      ({
        arc: vi.fn(),
        clip: vi.fn(),
        drawImage: (image: FakeImage) => (drawn = image.src),
        fillRect: vi.fn()
      }) as unknown as CanvasRenderingContext2D
  )
  vi.spyOn(HTMLCanvasElement.prototype, 'toDataURL').mockImplementation(() => drawn)
  link = document.createElement('link')
  link.rel = 'icon'
  link.href = HERMES
  document.head.appendChild(link)

  $shellChoice.set(true)
  $profiles.set(profiles('default', 'writer', 'analyst'))
  setPortalAgentAvatar('writer', { image: WRITER })
  setPortalAgentAvatar('analyst', { image: ANALYST })
  setSessions([
    makeSessionInfo({ id: 'w', profile: 'writer' }),
    makeSessionInfo({ id: 'a', profile: 'analyst' })
  ])
  $selectedStoredSessionId.set('w')
})

afterEach(() => {
  uninstall()

  uninstall = () => {}
  link.remove()
  $selectedStoredSessionId.set(null)
  $sessions.set([])
  $profiles.set([])
  $portalAgentPhotos.set({})
  $shellChoice.set(null)
  delete document.documentElement.dataset.hermesDesktopHost
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

it('follows the focused chat, whichever order the artwork loads in', () => {
  uninstall = installBrowserTabIcon()
  images[0].onload?.()
  expect(link.href).toBe(WRITER)

  // List churn that leaves the agent alone does not redraw.
  $sessions.set([...$sessions.get()])
  expect(images).toHaveLength(1)

  $selectedStoredSessionId.set('a')
  $selectedStoredSessionId.set('w')
  images[2].onload?.()
  images[1].onload?.()
  expect(link.href).toBe(WRITER)
})

it('returns to the Hermes icon with one agent, in classic, or when the artwork fails', () => {
  uninstall = installBrowserTabIcon()
  images.at(-1)!.onload?.()
  expect(link.href).toBe(WRITER)

  $profiles.set(profiles('writer'))
  expect(link.href).toBe(HERMES)

  $profiles.set(profiles('default', 'writer'))
  images.at(-1)!.onload?.()
  expect(link.href).toBe(WRITER)

  $shellChoice.set(false)
  expect(link.href).toBe(HERMES)

  $shellChoice.set(true)
  images.at(-1)!.onerror?.()
  expect(link.href).toBe(HERMES)
})

it('leaves the native window alone', () => {
  delete document.documentElement.dataset.hermesDesktopHost
  uninstall = installBrowserTabIcon()

  expect(images).toHaveLength(0)
})

it('loads each artwork sheet once and redraws from it on the way back', () => {
  $portalAgentPhotos.set({})
  setPortalAgentAvatar('writer', { index: 30 })
  setPortalAgentAvatar('analyst', { index: 137 })
  uninstall = installBrowserTabIcon()
  images[0].onload?.()
  expect(link.href).toContain('agent-avatars-03')

  $selectedStoredSessionId.set('a')
  images[1].onload?.()
  expect(link.href).toContain('agent-avatars-10')

  $selectedStoredSessionId.set('w')
  expect(link.href).toContain('agent-avatars-03')
  expect(images).toHaveLength(2)
})
