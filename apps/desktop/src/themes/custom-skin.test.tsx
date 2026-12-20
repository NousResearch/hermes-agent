import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $artworkChoice } from '@/app/redesign/artwork'
import { appearanceOverviewCopy } from '@/app/settings/appearance-overview-copy'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { __resetBackendSkinSync, ingestBackendSkin } from './backend-sync'
import { type ThemeContextValue, ThemeProvider, useTheme } from './context'

let seen: ThemeContextValue | null = null

function Probe() {
  seen = useTheme()

  return null
}

const mount = () =>
  render(
    <ThemeProvider>
      <Probe />
    </ThemeProvider>
  )

beforeEach(() => {
  window.localStorage.clear()
  $shellChoice.set(null)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  delete window.document.documentElement.dataset.customSkin
  seen = null
})

it('leaves the default Portal skin without a custom-skin switch', () => {
  mount()

  expect(seen?.themeName).toBe('portal')
  expect(window.document.documentElement.dataset.hermesTheme).toBe('portal')
  expect(window.document.documentElement.hasAttribute('data-custom-skin')).toBe(false)
})

it('marks every non-Portal skin, both modes, and clears it when Portal returns', () => {
  mount()

  act(() => seen?.setTheme('everforest'))
  expect(window.document.documentElement.dataset.hermesTheme).toBe('everforest')
  expect(window.document.documentElement.dataset.customSkin).toBe('')

  act(() => seen?.setMode('light'))
  expect(window.document.documentElement.hasAttribute('data-custom-skin')).toBe(true)

  act(() => seen?.setMode('dark'))
  expect(window.document.documentElement.hasAttribute('data-custom-skin')).toBe(true)

  act(() => seen?.setTheme('noir'))
  expect(window.document.documentElement.dataset.customSkin).toBe('')

  act(() => seen?.setTheme('portal'))
  expect(window.document.documentElement.hasAttribute('data-custom-skin')).toBe(false)
})

it('follows a highlight preview and restores the committed skin on clear', () => {
  mount()

  act(() => seen?.previewTheme('nous', 'dark'))
  expect(window.document.documentElement.dataset.customSkin).toBe('')

  act(() => seen?.clearThemePreview())
  expect(window.document.documentElement.hasAttribute('data-custom-skin')).toBe(false)
})

it('keeps the Portal artwork gallery visible but disabled on a non-Portal skin', async () => {
  const { MakeItYours } = await import('@/app/discovery/make-it-yours')
  $shellChoice.set(true)

  function Harness() {
    seen = useTheme()

    return <MakeItYours />
  }

  const { container } = render(
    <ThemeProvider>
      <Harness />
    </ThemeProvider>
  )

  const gallery = () => container.querySelector<HTMLFieldSetElement>('.discovery-artworks')
  const radios = () => Array.from(gallery()?.querySelectorAll<HTMLInputElement>('input[type="radio"]') ?? [])
  const copy = appearanceOverviewCopy('en')

  expect(gallery()).not.toBeNull()
  expect(gallery()!.disabled).toBe(false)
  expect(container.textContent).not.toContain(copy.artworkDisabledNote)

  for (const skin of ['noir', 'everforest']) {
    act(() => seen?.setTheme(skin))

    expect(gallery()).not.toBeNull()
    expect(gallery()!.disabled).toBe(true)
    expect(gallery()!.getAttribute('data-disabled')).toBe('true')
    expect(container.textContent).toContain(copy.artworkDisabledNote)
    expect(radios().length).toBeGreaterThan(1)
    expect(radios().every(radio => radio.disabled)).toBe(true)
  }

  const before = $artworkChoice.get()
  fireEvent.click(radios()[1])
  expect($artworkChoice.get()).toBe(before)

  fireEvent.click(container.querySelector<HTMLButtonElement>('.discovery-artworks-reset')!)
  expect(seen?.themeName).toBe('portal')
  expect(gallery()!.disabled).toBe(false)
  expect(radios().every(radio => !radio.disabled)).toBe(true)
})

describe('multiplexed secondary-profile backend skins (HADESK-628)', () => {
  const synthwave = {
    name: 'synthwave-84',
    profile: 'hermes-contributor',
    colors: { background: '#262335', ui_accent: '#ff7edb', banner_text: '#f4eee4' },
    customCSS: ':root { --portal-skin-window: #1c1528; }'
  }

  afterEach(() => {
    $connection.set(null)
    $activeGatewayProfile.set('default')
    __resetBackendSkinSync()
    window.localStorage.clear()
  })

  it('paints a secondary profile seeded backend skin when that profile has no Desktop pick, and restores Portal on default', () => {
    __resetBackendSkinSync()
    $activeGatewayProfile.set('hermes-contributor')
    $connection.set({
      url: 'ws://127.0.0.1:8765/api/ws',
      token: '',
      profile: 'hermes-contributor',
      sharedPrimary: true
    } as never)

    mount()
    expect(seen?.themeName).toBe('portal')

    // gateway.ready arrives with hermes-contributor's active skin from profile_skins.
    act(() => ingestBackendSkin(synthwave, { apply: false, profile: 'hermes-contributor' }))

    expect(seen?.themeName).toBe('synthwave-84')
    expect(window.document.documentElement.dataset.hermesTheme).toBe('synthwave-84')
    expect(window.document.documentElement.dataset.customSkin).toBe('')
    expect(window.document.documentElement.style.getPropertyValue('--theme-background-seed')).toBe('#262335')

    // Switching back to default (stock display.skin: default) paints Portal without custom-skin.
    act(() => {
      $activeGatewayProfile.set('default')
      $connection.set({
        url: 'ws://127.0.0.1:8765/api/ws',
        token: '',
        profile: 'default',
        sharedPrimary: true
      } as never)
    })

    expect(seen?.themeName).toBe('portal')
    expect(window.document.documentElement.hasAttribute('data-custom-skin')).toBe(false)

    // Explicit Desktop pick on hermes-contributor wins over a reconnect gateway.ready seed.
    act(() => {
      $activeGatewayProfile.set('hermes-contributor')
      $connection.set({
        url: 'ws://127.0.0.1:8765/api/ws',
        token: '',
        profile: 'hermes-contributor',
        sharedPrimary: true
      } as never)
    })
    act(() => seen?.setTheme('everforest'))
    expect(seen?.themeName).toBe('everforest')

    act(() => ingestBackendSkin(synthwave, { apply: false, profile: 'hermes-contributor' }))
    expect(seen?.themeName).toBe('everforest')
    expect($connection.get()?.profile).toBe('hermes-contributor')
  })

  it("follows an unpicked profile's backend skin after a switch, not the skin it had at the switch", () => {
    const skin = (name: string, background: string) => ({
      name,
      profile: 'hermes-contributor',
      colors: { background, ui_accent: '#ff7edb', banner_text: '#f4eee4' }
    })

    const viewProfile = (profile: string) => {
      $activeGatewayProfile.set(profile)
      $connection.set({ url: 'ws://127.0.0.1:8765/api/ws', token: '', profile, sharedPrimary: true } as never)
    }

    __resetBackendSkinSync()
    viewProfile('default')
    mount()

    act(() =>
      ingestBackendSkin(skin('neon', '#101010'), { apply: false, profile: 'hermes-contributor', background: true })
    )
    act(() => viewProfile('hermes-contributor'))
    expect(seen?.themeName).toBe('neon')

    // A reconnect's gateway.ready reports the profile's new backend skin.
    act(() => ingestBackendSkin(skin('forest', '#203020'), { apply: false, profile: 'hermes-contributor' }))
    expect(seen?.themeName).toBe('forest')
  })
})
