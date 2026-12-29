import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import type { HermesConnection } from '@/global'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { $backendThemes, __resetBackendSkinSync, ingestBackendSkin } from './backend-sync'
import { readableInk } from './color'
import { skinPref, ThemeProvider, useTheme } from './context'
import { everforestTheme, midnightTheme } from './presets'
import type { DesktopTheme } from './types'
import { installUserTheme } from './user-themes'

// These cases pin the CLASSIC shell's default skin (Nous); the redesign's own
// default (Portal) is covered in shell-default-skin.test.tsx.
beforeEach(() => $shellChoice.set(false))
afterEach(() => $shellChoice.set(null))

// The live-authoring loop: Hermes writes/edits one skin file and every surface
// repaints. An in-place edit keeps the NAME — only the palette moves.
const bloomberg = (foreground: string) => ({
  name: 'bloomberg',
  colors: { background: '#000000', ui_text: foreground, ui_accent: '#ff8000' }
})

const cssVar = (name: string) => window.document.documentElement.style.getPropertyValue(name)

const customStyleEl = () => window.document.getElementById('hermes-desktop-custom-css') as HTMLStyleElement | null

describe('ThemeProvider ← backend skin sync', () => {
  beforeEach(() => {
    window.localStorage.clear()
    __resetBackendSkinSync()
  })

  afterEach(cleanup)

  it('repaints an in-place edit of the ACTIVE skin (same name, new palette)', () => {
    render(
      <ThemeProvider>
        <div />
      </ThemeProvider>
    )

    act(() => ingestBackendSkin(bloomberg('#ff9f0a'), { apply: true }))
    expect(cssVar('--theme-foreground')).toBe('#ff9f0a')

    // Recolor the same skin file. The same-name apply guard correctly no-ops
    // (protects manual desktop picks), so the repaint must come from the
    // registry update reaching the active theme derivation.
    act(() => ingestBackendSkin(bloomberg('#ff2d95'), { apply: true }))
    expect(cssVar('--theme-foreground')).toBe('#ff2d95')
  })

  it('does not repaint an edit to an INACTIVE skin', () => {
    render(
      <ThemeProvider>
        <div />
      </ThemeProvider>
    )

    act(() => ingestBackendSkin(bloomberg('#ff9f0a'), { apply: true }))

    // Another agent's skin registered without apply (e.g. seeded on reconnect)
    // must not touch the painted theme.
    act(() =>
      ingestBackendSkin(
        { name: 'forest', colors: { background: '#001100', ui_text: '#66ff66' } },
        { apply: false, background: true, profile: 'work' }
      )
    )
    expect(cssVar('--theme-foreground')).toBe('#ff9f0a')
  })

  // The relaunch bug: the persisted pick was a backend skin, and the boot paint
  // ran before the gateway seeded it. `normalizeSkin` could not resolve the
  // name, flattened it to the default, and the connect-time seed (apply: false,
  // by design) never repainted — so the theme "didn't stick" until `/skin`.
  it('paints a persisted backend skin once the connect-time seed makes it resolvable', () => {
    window.localStorage.setItem('hermes-desktop-theme-v2', 'bloomberg')

    render(
      <ThemeProvider>
        <div />
      </ThemeProvider>
    )

    // Boot: nothing resolves 'bloomberg' yet → default paint...
    expect(cssVar('--theme-background-seed')).not.toBe('#000000')

    // ...but the pick survives, so the seed alone repaints it.
    act(() => ingestBackendSkin(bloomberg('#ff9f0a'), { apply: false }))

    expect(cssVar('--theme-background-seed')).toBe('#000000')
    expect(skinPref.resolve('default')).toBe('bloomberg')
  })
})

describe("an agent's own backend skin versus the window-wide pick", () => {
  const forest = { name: 'forest', colors: { background: '#001100', ui_text: '#66ff66' } }
  const painted = () => window.document.documentElement.dataset.hermesTheme

  const show = (profile: string) => act(() => $activeGatewayProfile.set(profile))

  beforeEach(() => {
    window.localStorage.clear()
    __resetBackendSkinSync()
    // A connected window follows the focused agent; without one it keeps the boot paint.
    $connection.set({ mode: 'local', sharedPrimary: true } as HermesConnection)
    $activeGatewayProfile.set('default')
    ingestBackendSkin(forest, { apply: false, background: true, profile: 'work' })
  })

  afterEach(() => {
    cleanup()
    $activeGatewayProfile.set('default')
    $connection.set(null)
  })

  const mount = () =>
    render(
      <ThemeProvider>
        <div />
      </ThemeProvider>
    )

  it('never turns a skin the gateway switched one agent to into a pick for the others', () => {
    mount()

    act(() => ingestBackendSkin({ name: 'default' }, { apply: true, profile: 'default' }))
    show('work')
    expect(painted()).toBe('forest')

    act(() => ingestBackendSkin(bloomberg('#ff9f0a'), { apply: true, profile: 'work' }))
    expect(painted()).toBe('bloomberg')

    show('default')
    expect(painted()).toBe('nous')
    expect(skinPref.stored('default')).toBeNull()
  })

  it('replaces a saved pick for the switched agent alone', () => {
    skinPref.assign('default', 'everforest')
    mount()
    show('work')
    expect(painted()).toBe('everforest')

    act(() => ingestBackendSkin(bloomberg('#ff9f0a'), { apply: true, profile: 'work' }))
    expect(painted()).toBe('bloomberg')

    show('default')
    expect(painted()).toBe('everforest')
  })

  it("keeps the default agent's switch off the window-wide pick until the user picks again", () => {
    skinPref.assign('default', 'everforest')
    mount()

    act(() => ingestBackendSkin(bloomberg('#ff9f0a'), { apply: true, profile: 'default' }))
    expect(painted()).toBe('bloomberg')
    show('other')
    expect(painted()).toBe('everforest')

    act(() => skinPref.assign('default', 'mono'))
    show('default')
    expect(painted()).toBe('mono')
  })

  it("does not count another agent's stock pick as the default agent's own", () => {
    ingestBackendSkin({ name: 'mono', colors: {} }, { apply: false, profile: 'default' })
    skinPref.assign('work', 'nous')
    mount()
    expect(painted()).toBe('mono')

    skinPref.assign('default', 'nous')
    show('work')
    expect(painted()).toBe('nous')
    show('default')
    expect(painted()).toBe('nous')

    // Neither does it take the default agent's own stock pick away.
    act(() => skinPref.assign('work', 'nous'))
    show('work')
    show('default')
    expect(painted()).toBe('nous')
  })

  it("leaves an agent's pick alone when the stock skin it always had is edited", () => {
    skinPref.assign('other', 'midnight', false)
    mount()

    act(() => ingestBackendSkin({ name: 'default' }, { apply: true, background: true, profile: 'other' }))
    show('other')
    expect(painted()).toBe('midnight')
  })

  it('replaces the saved pick of an agent switched while another one is on screen', () => {
    skinPref.assign('default', 'everforest')
    mount()

    const mono = { name: 'mono', colors: {} }
    act(() => ingestBackendSkin(mono, { apply: true, background: true, profile: 'work' }))
    expect(painted()).toBe('everforest')
    show('work')
    expect(painted()).toBe('mono')

    // An edit to that skin's file is not a switch: a pick made since then stays.
    act(() => skinPref.assign('work', 'midnight', false))
    show('default')
    act(() => ingestBackendSkin(mono, { apply: true, background: true, profile: 'work' }))
    show('work')
    expect(painted()).toBe('midnight')
  })

  it('keeps following the gateway after a switch made over an inherited stock theme', () => {
    skinPref.assign('default', 'nous')
    mount()
    show('work')
    act(() => ingestBackendSkin({ name: 'mono', colors: {} }, { apply: true, profile: 'work' }))
    expect(painted()).toBe('mono')
    expect(skinPref.own('work')).toBe(false)

    show('default')
    act(() => ingestBackendSkin({ name: 'slate', colors: {} }, { apply: false, background: true, profile: 'work' }))
    show('work')
    expect(painted()).toBe('slate')
  })

  it('paints the agent skin over an inherited stock theme, never over its own pick', () => {
    skinPref.assign('default', 'nous')
    mount()
    show('work')
    expect(painted()).toBe('forest')

    show('default')
    skinPref.assign('work', 'nous')
    show('work')
    expect(painted()).toBe('nous')
  })
})

describe('ThemeProvider ← local bridge fallback', () => {
  beforeEach(() => {
    window.localStorage.clear()
    __resetBackendSkinSync()
    cleanup()
  })

  it('uses the local bridge skin when a remote gateway has not connected yet', async () => {
    const previous = Object.getOwnPropertyDescriptor(window, 'hermesDesktop')

    try {
      Object.defineProperty(window, 'hermesDesktop', {
        configurable: true,
        value: { localSkin: { profile: 'research', skin: bloomberg('#ff9f0a') } }
      })
      vi.resetModules()

      const [{ ThemeProvider: FreshThemeProvider }, freshSync] = await Promise.all([
        import('./context'),
        import('./backend-sync')
      ])

      expect(freshSync.$backendThemes.get().bloomberg?.name).toBe('bloomberg')

      render(
        <FreshThemeProvider>
          <div />
        </FreshThemeProvider>
      )

      expect(cssVar('--theme-background-seed')).toBe('#000000')
    } finally {
      cleanup()
      window.localStorage.clear()

      if (previous) {
        Object.defineProperty(window, 'hermesDesktop', previous)
      } else {
        Reflect.deleteProperty(window, 'hermesDesktop')
      }

      vi.resetModules()
    }
  })

  it('drops the local bridge skin once the gateway reports the boot profile back on stock', async () => {
    const previous = Object.getOwnPropertyDescriptor(window, 'hermesDesktop')

    try {
      Object.defineProperty(window, 'hermesDesktop', {
        configurable: true,
        value: { localSkin: { profile: 'research', skin: bloomberg('#ff9f0a') } }
      })
      vi.resetModules()

      const [{ ThemeProvider: FreshThemeProvider }, freshSync] = await Promise.all([
        import('./context'),
        import('./backend-sync')
      ])

      render(
        <FreshThemeProvider>
          <div />
        </FreshThemeProvider>
      )
      expect(cssVar('--theme-background-seed')).toBe('#000000')

      // A reconnect (or a background skin.changed) says research is on the stock skin now.
      act(() => freshSync.ingestBackendSkin({ name: 'default' }, { apply: false, profile: 'research' }))

      expect(cssVar('--theme-background-seed')).not.toBe('#000000')
    } finally {
      cleanup()
      window.localStorage.clear()

      if (previous) {
        Object.defineProperty(window, 'hermesDesktop', previous)
      } else {
        Reflect.deleteProperty(window, 'hermesDesktop')
      }

      vi.resetModules()
    }
  })

  it('keeps a saved desktop appearance ahead of the local bridge fallback', async () => {
    const previous = Object.getOwnPropertyDescriptor(window, 'hermesDesktop')

    try {
      window.localStorage.setItem('hermes-desktop-theme-v2', 'everforest')
      Object.defineProperty(window, 'hermesDesktop', {
        configurable: true,
        value: { localSkin: { profile: 'research', skin: bloomberg('#ff9f0a') } }
      })
      vi.resetModules()

      const { ThemeProvider: FreshThemeProvider } = await import('./context')

      render(
        <FreshThemeProvider>
          <div />
        </FreshThemeProvider>
      )

      expect(window.document.documentElement.dataset.hermesTheme).toBe('everforest')
    } finally {
      cleanup()
      window.localStorage.clear()

      if (previous) {
        Object.defineProperty(window, 'hermesDesktop', previous)
      } else {
        Reflect.deleteProperty(window, 'hermesDesktop')
      }

      vi.resetModules()
    }
  })
})

describe('ThemeProvider highlight preview', () => {
  beforeEach(() => {
    window.localStorage.clear()
    __resetBackendSkinSync()
  })

  afterEach(cleanup)

  // Read the live context so the tests drive the real provider, not a mock.
  let ctx: ReturnType<typeof useTheme>

  function Probe() {
    ctx = useTheme()

    return null
  }

  const renderProbe = () =>
    render(
      <ThemeProvider>
        <Probe />
      </ThemeProvider>
    )

  it('paints the previewed theme without persisting it', () => {
    renderProbe()

    const committed = ctx.themeName

    act(() => ctx.previewTheme('everforest', 'dark'))

    expect(cssVar('--theme-foreground')).toBe(everforestTheme.darkColors!.foreground)
    // The commit surface does not change. The context name and the stored
    // preference keep their values.
    expect(ctx.themeName).toBe(committed)
    expect(skinPref.resolve('default')).toBe(committed)
  })

  it('clearThemePreview repaints the committed appearance', () => {
    renderProbe()

    act(() => ctx.previewTheme('everforest', 'dark'))
    expect(cssVar('--theme-foreground')).toBe(everforestTheme.darkColors!.foreground)

    act(() => ctx.clearThemePreview())
    expect(cssVar('--theme-foreground')).not.toBe(everforestTheme.darkColors!.foreground)
  })

  it('a commit replaces the preview and persists', () => {
    renderProbe()

    act(() => ctx.previewTheme('everforest', 'dark'))
    act(() => ctx.setTheme('mono'))

    expect(ctx.themeName).toBe('mono')
    expect(skinPref.resolve('default')).toBe('mono')
    expect(cssVar('--theme-foreground')).not.toBe(everforestTheme.darkColors!.foreground)
  })

  it('ignores a preview of an unknown theme', () => {
    renderProbe()

    const painted = cssVar('--theme-foreground')

    act(() => ctx.previewTheme('does-not-exist', 'dark'))
    expect(cssVar('--theme-foreground')).toBe(painted)
  })
})

describe('ThemeProvider customCSS injection', () => {
  beforeEach(() => {
    window.localStorage.clear()
    __resetBackendSkinSync()
    cleanup()
  })

  it('replaces customCSS in the SAME <style> tag when the active skin changes', () => {
    render(
      <ThemeProvider>
        <div />
      </ThemeProvider>
    )

    act(() => ingestBackendSkin({ ...bloomberg('#ff9f0a'), customCSS: 'a { color: red; }' }, { apply: true }))
    const first = customStyleEl()
    expect(first?.textContent).toBe('a { color: red; }')

    act(() =>
      ingestBackendSkin(
        { name: 'forest', colors: { background: '#001100', ui_text: '#66ff66' }, customCSS: 'b { color: blue; }' },
        { apply: true }
      )
    )

    const second = customStyleEl()
    expect(second).not.toBeNull()
    expect(second?.id).toBe(first?.id) // one tag reused — no accumulation
    expect(second?.textContent).toBe('b { color: blue; }')
  })

  it('removes the style tag when switching to a CSS-less skin', () => {
    render(
      <ThemeProvider>
        <div />
      </ThemeProvider>
    )

    act(() => ingestBackendSkin({ ...bloomberg('#ff9f0a'), customCSS: 'a { color: red; }' }, { apply: true }))
    expect(customStyleEl()).not.toBeNull()

    act(() => ingestBackendSkin(bloomberg('#00ff00'), { apply: true }))

    expect(customStyleEl()).toBeNull()
  })

  it('applies customCSS for a built-in-named user skin without shadowing the built-in palette', () => {
    render(
      <ThemeProvider>
        <div />
      </ThemeProvider>
    )

    act(() =>
      ingestBackendSkin(
        {
          name: 'mono',
          colors: { background: '#ff00ff', ui_text: '#00ff00' },
          customCSS: '.status-bar { background: black; }'
        },
        { apply: true }
      )
    )

    // The user's CSS lands…
    expect(customStyleEl()?.textContent).toBe('.status-bar { background: black; }')
    // …but the palette policy still holds: the backend theme is never
    // registered under a built-in name, so the painted background is the
    // desktop's built-in mono, not the user YAML's #ff00ff.
    expect($backendThemes.get().mono).toBeUndefined()
    expect(cssVar('--theme-background-seed')).not.toBe('#ff00ff')
  })

  it('applies customCSS from a default-named user skin under the desktop default', () => {
    render(
      <ThemeProvider>
        <div />
      </ThemeProvider>
    )

    act(() =>
      ingestBackendSkin(
        { name: 'default', colors: { background: '#123456' }, customCSS: '.chat-input { font-size: 18px; }' },
        { apply: true }
      )
    )

    expect(customStyleEl()?.textContent).toBe('.chat-input { font-size: 18px; }')
  })
})

describe('ThemeProvider theme typography (#41766)', () => {
  beforeEach(() => {
    window.localStorage.clear()
    __resetBackendSkinSync()
    cleanup()
  })

  // The merged typography is DEFAULT ← nous ← theme, so a user theme that sets
  // only the new knobs still inherits the font stacks.
  const bigTypeTheme: DesktopTheme = {
    ...midnightTheme,
    name: 'bigtype',
    label: 'Big Type',
    description: 'Test theme with typography overrides',
    typography: { baseSize: '1.125rem', lineHeight: '1.65', letterSpacing: '0.01em' }
  }

  it('paints baseSize/lineHeight/letterSpacing when the active theme provides them', () => {
    installUserTheme(bigTypeTheme)

    let ctx: ReturnType<typeof useTheme>
    render(
      <ThemeProvider>
        <ThemeProbe onReady={value => (ctx = value)} />
      </ThemeProvider>
    )

    act(() => ctx!.setTheme('bigtype'))

    expect(cssVar('--dt-base-size')).toBe('1.125rem')
    expect(cssVar('--dt-line-height')).toBe('1.65')
    expect(cssVar('--dt-letter-spacing')).toBe('0.01em')
  })

  it('drops the inline vars when switching to a theme without them, restoring the styles.css defaults', () => {
    installUserTheme(bigTypeTheme)

    let ctx: ReturnType<typeof useTheme>
    render(
      <ThemeProvider>
        <ThemeProbe onReady={value => (ctx = value)} />
      </ThemeProvider>
    )

    act(() => ctx!.setTheme('bigtype'))
    expect(cssVar('--dt-base-size')).toBe('1.125rem')

    // Built-ins carry no size/leading/tracking opinion — the inline values must
    // go away so :root's own declarations apply again.
    act(() => ctx!.setTheme('mono'))

    expect(cssVar('--dt-base-size')).toBe('')
    expect(cssVar('--dt-line-height')).toBe('')
    expect(cssVar('--dt-letter-spacing')).toBe('')
  })
})

function ThemeProbe({ onReady }: { onReady: (ctx: ReturnType<typeof useTheme>) => void }) {
  onReady(useTheme())

  return null
}

describe('ThemeProvider boot-failure palette', () => {
  beforeEach(() => {
    window.localStorage.clear()
    __resetBackendSkinSync()
  })

  afterEach(cleanup)

  it.each([true, false])('persists the resolved colours with explicit midground tokens: %s', explicit => {
    const colors = {
      ...midnightTheme.colors,
      foreground: '#123456',
      ring: '#eeeeee',
      midground: explicit ? '#234567' : undefined,
      midgroundForeground: explicit ? '#fedcba' : undefined
    }

    installUserTheme({ ...midnightTheme, name: 'boot-palette', colors, darkColors: colors })
    let ctx: ReturnType<typeof useTheme>
    render(
      <ThemeProvider>
        <ThemeProbe onReady={value => (ctx = value)} />
      </ThemeProvider>
    )

    act(() => ctx!.setTheme('boot-palette'))

    const midground = colors.midground ?? colors.ring
    const snapshot = JSON.parse(window.localStorage.getItem('hermes-boot-palette')!)
    expect(snapshot).toEqual({
      background: window.localStorage.getItem('hermes-boot-background'),
      foreground: colors.foreground,
      accent: midground,
      accentForeground: colors.midgroundForeground ?? readableInk(midground)
    })
    expect(snapshot.accentForeground).toBe(cssVar('--dt-midground-foreground'))
  })

  it('stores no snapshot for a theme whose accent is a var() the notice could not resolve', () => {
    window.localStorage.setItem('hermes-boot-palette', '{"stale":true}')
    const colors = { ...midnightTheme.colors, midground: 'var(--theme-primary)', midgroundForeground: '#161616' }
    installUserTheme({ ...midnightTheme, name: 'boot-palette-var', colors, darkColors: colors })
    let ctx: ReturnType<typeof useTheme>
    render(
      <ThemeProvider>
        <ThemeProbe onReady={value => (ctx = value)} />
      </ThemeProvider>
    )

    act(() => ctx!.setTheme('boot-palette-var'))

    expect(window.localStorage.getItem('hermes-boot-palette')).toBeNull()
    expect(window.localStorage.getItem('hermes-boot-background')).not.toBeNull()
  })
})

it('repaints for a contributed theme, and hands readers nothing new when a tab registers', () => {
  const seen: unknown[] = []

  const Reader = () => {
    seen.push(useTheme())

    return null
  }

  render(
    <ThemeProvider>
      <Reader />
    </ThemeProvider>
  )
  const settled = seen.length
  const stops: (() => void)[] = []

  act(() => void stops.push(registry.register({ area: 'panes', id: 'session-tile:a', render: () => null })))
  expect(seen).toHaveLength(settled)

  act(
    () =>
      void stops.push(
        registry.register({ area: 'themes', data: { ...everforestTheme, name: 'plugin-skin' }, id: 'plugin-skin' })
      )
  )
  stops.forEach(stop => stop())
  expect((seen.at(-1) as ReturnType<typeof useTheme>).availableThemes.map(theme => theme.name)).toContain('plugin-skin')
})
