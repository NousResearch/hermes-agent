// @vitest-environment jsdom
import { readFileSync } from 'node:fs'

import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { saveBootFrame } from './boot-frame'

// The page as Electron loads it: its body, then the script that runs before the app's bundle.
const page = new DOMParser().parseFromString(readFileSync('index.html', 'utf8'), 'text/html')
const beforeTheApp = page.body.querySelector('script:not([src])')!.textContent!

const nextLaunch = () => {
  document.body.innerHTML = '<div id="root"></div>'
  new Function(beforeTheApp)()

  return [...document.querySelectorAll<HTMLElement>('#boot-frame > div')]
}

beforeEach(() => {
  window.localStorage.clear()
  document.documentElement.style.colorScheme = ''
  document.body.innerHTML = `
    <div data-slot="layout-tree"><div data-tree-group="chat" style="background: rgb(16, 17, 24)">Private words</div></div>`
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(1)
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockReturnValue(1)
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(224, 8, 1208, 900))
  saveBootFrame()
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  document.body.innerHTML = ''
})

it('draws the last launch’s panes, without their content, until the app renders', async () => {
  const panes = nextLaunch()
  expect(panes.at(-1)?.style).toMatchObject({ backgroundColor: 'rgb(16, 17, 24)', left: '224px', width: '1208px' })
  expect(JSON.stringify(window.localStorage)).not.toContain('Private')

  document.getElementById('root')!.append(document.createElement('main'))
  await vi.waitFor(() => expect(document.getElementById('boot-frame')).toBeNull())
})

it('draws nothing for a window of another size, or when nothing was kept', () => {
  vi.stubGlobal('innerWidth', window.innerWidth + 1)
  expect(nextLaunch()).toEqual([])

  vi.unstubAllGlobals()
  window.localStorage.clear()
  expect(nextLaunch()).toEqual([])
})

it('skips a saved frame when the color scheme changed since it was recorded', () => {
  vi.stubGlobal('matchMedia', () => ({ matches: false }))
  window.localStorage.clear()
  window.localStorage.setItem('hermes-desktop-mode-v1', 'dark')
  window.localStorage.setItem('hermes-boot-color-scheme', 'dark')
  document.documentElement.style.colorScheme = 'dark'
  saveBootFrame()
  expect(nextLaunch().length).toBeGreaterThan(0)

  // Theme switched to light without pagehide firing (e.g. crash/SIGKILL).
  window.localStorage.setItem('hermes-desktop-mode-v1', 'light')
  window.localStorage.setItem('hermes-boot-color-scheme', 'light')
  document.documentElement.style.colorScheme = 'light'
  expect(nextLaunch()).toEqual([])

  // Per-profile mode override wins over the global mode.
  window.localStorage.setItem('hermes-desktop-active-profile-v1', 'work')
  window.localStorage.setItem('hermes-desktop-profile-modes-v1', JSON.stringify({ work: 'dark' }))
  window.localStorage.setItem('hermes-boot-color-scheme', 'dark')
  document.documentElement.style.colorScheme = 'dark'
  expect(nextLaunch().length).toBeGreaterThan(0)
})

it('skips legacy frames without a color scheme and frames stale after an OS theme change in System mode', () => {
  const prepaint = [...page.querySelectorAll('script:not([src])')].map(script => script.textContent!)
  const runAll = () => {
    document.documentElement.style.colorScheme = ''
    document.body.innerHTML = '<div id="root"></div>'
    for (const code of prepaint) {
      new Function(code)()
    }

    return [...document.querySelectorAll<HTMLElement>('#boot-frame > div')]
  }

  vi.stubGlobal('matchMedia', () => ({ matches: false }))
  for (const scheme of [undefined, '']) {
    window.localStorage.clear()
    window.localStorage.setItem('hermes-desktop-mode-v1', 'light')
    window.localStorage.setItem('hermes-boot-color-scheme', 'light')
    window.localStorage.setItem('hermes-boot-background', 'white')
    window.localStorage.setItem(
      'hermes-boot-frame',
      JSON.stringify({ height: innerHeight, panes: ['background:black'], scheme, width: innerWidth })
    )
    expect(runAll()).toEqual([])
  }

  // System mode (explicit and default unset): saved while OS was dark, reopened after OS switched to light.
  for (const mode of [null, 'system']) {
    window.localStorage.clear()
    if (mode !== null) {
      window.localStorage.setItem('hermes-desktop-mode-v1', mode)
    }
    window.localStorage.setItem('hermes-boot-color-scheme', 'dark')
    window.localStorage.setItem('hermes-boot-background', 'black')
    window.localStorage.setItem(
      'hermes-boot-frame',
      JSON.stringify({ height: innerHeight, panes: ['background:black'], scheme: 'dark', width: innerWidth })
    )

    vi.stubGlobal('matchMedia', () => ({ matches: false }))
    expect(runAll()).toEqual([])

    vi.stubGlobal('matchMedia', () => ({ matches: true }))
    expect(runAll().length).toBeGreaterThan(0)
  }
})
