// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { modePref, ThemeProvider } from '@/themes/context'

import { MakeItYours } from './make-it-yours'

const labels = en.settings.modeOptions
const modeLegend = en.settings.appearance.colorMode
const profile = normalizeProfileKey($activeGatewayProfile.get())

type Listener = (event: MediaQueryListEvent) => void

let systemDark = false
const listeners = new Set<Listener>()

const media = {
  get matches() {
    return systemDark
  },
  media: '(prefers-color-scheme: dark)',
  onchange: null,
  addEventListener: (_type: string, listener: Listener) => listeners.add(listener),
  removeEventListener: (_type: string, listener: Listener) => listeners.delete(listener),
  addListener: (listener: Listener) => listeners.add(listener),
  removeListener: (listener: Listener) => listeners.delete(listener),
  dispatchEvent: () => true
}

/** Flip the OS appearance and tell every listener, as a real window would. */
const setSystemDark = (dark: boolean) => {
  systemDark = dark
  act(() => listeners.forEach(listener => listener({ matches: dark } as MediaQueryListEvent)))
}

const renderModes = () =>
  render(
    <ThemeProvider>
      <MakeItYours />
    </ThemeProvider>
  )

const modes = () => screen.getByRole('group', { name: modeLegend })
const radio = (label: string) => within(modes()).getByRole('radio', { name: label }) as HTMLInputElement
const isDark = () => window.document.documentElement.classList.contains('dark')

beforeEach(() => {
  window.localStorage.clear()
  systemDark = false
  listeners.clear()
  Object.defineProperty(window, 'matchMedia', { configurable: true, value: vi.fn(() => media), writable: true })
})

afterEach(() => {
  cleanup()
  Reflect.deleteProperty(window, 'matchMedia')
  window.localStorage.clear()
})

describe('Make it yours appearance modes', () => {
  it('offers Auto, Light and Dark, with Auto picked for someone who never chose', () => {
    systemDark = true
    renderModes()

    expect(
      within(modes())
        .getAllByRole('radio')
        .map(option => (option.closest('label')?.textContent ?? '').trim())
    ).toEqual([labels.system.label, labels.light.label, labels.dark.label])
    expect(radio(labels.system.label).checked).toBe(true)
    expect(radio(labels.light.label).checked).toBe(false)
    expect(radio(labels.dark.label).checked).toBe(false)
  })

  it('keeps Auto picked and follows prefers-color-scheme live', () => {
    systemDark = true
    renderModes()
    expect(isDark()).toBe(true)

    setSystemDark(false)
    expect(isDark()).toBe(false)
    expect(radio(labels.system.label).checked).toBe(true)

    setSystemDark(true)
    expect(isDark()).toBe(true)
    expect(radio(labels.system.label).checked).toBe(true)
  })

  it('keeps a persisted dark pick, whatever the OS says', () => {
    modePref.assign(profile, 'dark')
    renderModes()

    expect(radio(labels.dark.label).checked).toBe(true)
    expect(radio(labels.system.label).checked).toBe(false)
    expect(isDark()).toBe(true)

    setSystemDark(true)
    expect(isDark()).toBe(true)
    expect(radio(labels.dark.label).checked).toBe(true)
  })

  it('keeps a persisted light pick, whatever the OS says', () => {
    modePref.assign(profile, 'light')
    systemDark = true
    renderModes()

    expect(radio(labels.light.label).checked).toBe(true)
    expect(radio(labels.system.label).checked).toBe(false)
    expect(isDark()).toBe(false)

    setSystemDark(false)
    expect(isDark()).toBe(false)
    expect(radio(labels.light.label).checked).toBe(true)
  })

  it('switches to Light, Dark and back to Auto, persisting each pick', () => {
    systemDark = true
    renderModes()

    fireEvent.click(radio(labels.light.label))
    expect(modePref.resolve(profile)).toBe('light')
    expect(radio(labels.light.label).checked).toBe(true)
    expect(isDark()).toBe(false)

    fireEvent.click(radio(labels.dark.label))
    expect(modePref.resolve(profile)).toBe('dark')
    expect(radio(labels.dark.label).checked).toBe(true)
    expect(isDark()).toBe(true)

    fireEvent.click(radio(labels.system.label))
    expect(modePref.resolve(profile)).toBe('system')
    expect(radio(labels.system.label).checked).toBe(true)
    // Auto follows the OS again: dark here, light once the OS flips.
    expect(isDark()).toBe(true)
    setSystemDark(false)
    expect(isDark()).toBe(false)
  })
})

describe('Make it yours artwork strip', () => {
  it('leaves vertical wheel input to the page, even while the strip has room to scroll', () => {
    systemDark = true
    const { container } = renderModes()
    const track = container.querySelector<HTMLElement>('.discovery-artworks-track')!

    Object.defineProperty(track, 'scrollWidth', { configurable: true, value: 2000 })
    Object.defineProperty(track, 'clientWidth', { configurable: true, value: 600 })

    const wheel = new WheelEvent('wheel', { bubbles: true, cancelable: true, deltaY: 100 })
    track.dispatchEvent(wheel)

    expect(wheel.defaultPrevented).toBe(false)
    expect(track.scrollLeft).toBe(0)
  })
})
