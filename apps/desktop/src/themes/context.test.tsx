import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'

import { $backendThemes, __resetBackendSkinSync, ingestBackendSkin } from './backend-sync'
import { setChatFontFamilyFromConfig } from './chat-font'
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

  it('applies an activated backend skin', () => {
    render(
      <ThemeProvider>
        <div />
      </ThemeProvider>
    )

    act(() => ingestBackendSkin(bloomberg('#ff9f0a'), { apply: true }))

    expect(cssVar('--theme-foreground')).toBe('#ff9f0a')
    expect(cssVar('--theme-background-seed')).toBe('#000000')
  })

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

    // A different skin registered without apply (e.g. seeded on reconnect)
    // must not touch the painted theme.
    act(() =>
      ingestBackendSkin({ name: 'forest', colors: { background: '#001100', ui_text: '#66ff66' } }, { apply: false })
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

  it('injects customCSS from an applied backend skin', () => {
    render(
      <ThemeProvider>
        <div />
      </ThemeProvider>
    )

    act(() =>
      ingestBackendSkin({ ...bloomberg('#ff9f0a'), customCSS: '.chat-input { font-size: 16px; }' }, { apply: true })
    )

    expect(customStyleEl()?.textContent).toBe('.chat-input { font-size: 16px; }')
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

describe('custom chat font (data-font-chosen)', () => {
  afterEach(() => {
    setChatFontFamilyFromConfig('')
    cleanup()
  })

  it('sets --dt-font-chosen and data-font-chosen="true" when a custom font is configured, and clears both when unset', () => {
    render(
      <ThemeProvider>
        <ThemeProbe onReady={() => {}} />
      </ThemeProvider>
    )

    expect(cssVar('--dt-font-chosen')).toBe('')
    expect(window.document.documentElement.dataset.fontChosen).toBeUndefined()

    act(() => {
      setChatFontFamilyFromConfig('Inter')
    })
    expect(cssVar('--dt-font-chosen')).toBe("'Inter'")
    expect(window.document.documentElement.dataset.fontChosen).toBe('true')

    act(() => {
      setChatFontFamilyFromConfig('Mona Sans')
    })
    expect(cssVar('--dt-font-chosen')).toBe("'Mona Sans'")
    expect(window.document.documentElement.dataset.fontChosen).toBeUndefined()

    act(() => {
      setChatFontFamilyFromConfig('"Oswald"')
    })
    expect(cssVar('--dt-font-chosen')).toBe('"Oswald"')
    expect(window.document.documentElement.dataset.fontChosen).toBeUndefined()

    act(() => {
      setChatFontFamilyFromConfig('Mona Sans, sans-serif')
    })
    expect(cssVar('--dt-font-chosen')).toBe('Mona Sans, sans-serif')
    expect(window.document.documentElement.dataset.fontChosen).toBeUndefined()

    act(() => {
      setChatFontFamilyFromConfig("'Oswald', sans-serif")
    })
    expect(cssVar('--dt-font-chosen')).toBe("'Oswald', sans-serif")
    expect(window.document.documentElement.dataset.fontChosen).toBeUndefined()

    act(() => {
      setChatFontFamilyFromConfig('Inter, sans-serif')
    })
    expect(cssVar('--dt-font-chosen')).toBe('Inter, sans-serif')
    expect(window.document.documentElement.dataset.fontChosen).toBe('true')

    act(() => {
      setChatFontFamilyFromConfig('')
    })
    expect(cssVar('--dt-font-chosen')).toBe('')
    expect(window.document.documentElement.dataset.fontChosen).toBeUndefined()
  })

  it('cascades type.css weights and fallback chains on :root[data-shell="portal"]', () => {
    window.document.documentElement.dataset.shell = 'portal'

    try {
      render(
        <ThemeProvider>
          <ThemeProbe onReady={() => {}} />
        </ThemeProvider>
      )

      const typeCss = readFileSync(resolve(process.cwd(), 'src/app/redesign/tokens/type.css'), 'utf8')
      const portalBlock = typeCss.match(/:root\[data-shell=['"]portal['"]\]\s*\{([^}]*)\}/)?.[1]
      const chosenBlock = typeCss.match(
        /:root\[data-shell=['"]portal['"]\]\[data-font-chosen=['"]true['"]\]\s*\{([^}]*)\}/
      )?.[1]

      expect(portalBlock).toBeDefined()
      expect(chosenBlock).toBeDefined()

      expect(portalBlock).toContain('--portal-weight-regular: 500;')
      expect(portalBlock).toContain('--portal-weight-medium: 600;')
      expect(portalBlock).toContain('--font-weight-normal: 500;')
      expect(portalBlock).toContain('--font-weight-medium: 600;')
      expect(portalBlock).toContain("var(--dt-font-chosen, 'Mona Sans')")
      expect(portalBlock).toContain("var(--dt-font-chosen, 'Oswald')")

      act(() => {
        setChatFontFamilyFromConfig('Inter')
      })

      expect(window.document.documentElement.dataset.fontChosen).toBe('true')
      expect(
        window.document.documentElement.matches(":root[data-shell='portal'][data-font-chosen='true']")
      ).toBe(true)
      expect(chosenBlock).toContain('--portal-weight-regular: 400;')
      expect(chosenBlock).toContain('--portal-weight-medium: 500;')
      expect(chosenBlock).toContain('--font-weight-normal: 400;')
      expect(chosenBlock).toContain('--font-weight-medium: 500;')
    } finally {
      delete window.document.documentElement.dataset.shell
    }
  })
})
