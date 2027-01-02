import { readdirSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { act, cleanup, render } from '@testing-library/react'
import { useEffect } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $accentOverride } from '@/themes/accent-override'
import { __resetBackendSkinSync, ingestBackendSkin } from '@/themes/backend-sync'
import { $chatFontFamily } from '@/themes/chat-font'
import { ThemeProvider, useTheme } from '@/themes/context'
import { BUILTIN_THEME_LIST } from '@/themes/presets'

import { GEOMETRY_VARS, onThemeRepaint, useThemeEpoch } from './use-theme-epoch'

const root = window.document.documentElement
const originalStyle = root.style.cssText
const originalClass = root.className
const disposers: Array<() => void> = []

// One frame, in browser order: the MutationObserver batch, rAF, then the task after the frame.
const frames = new Map<number, FrameRequestCallback>()
let frameId = 0

const runFrame = () => {
  const due = [...frames.values()]
  frames.clear()
  due.forEach(run => run(0))
}

const nextTask = () => new Promise(resolve => setTimeout(resolve))

vi.stubGlobal('requestAnimationFrame', (run: FrameRequestCallback) => {
  frames.set((frameId += 1), run)

  return frameId
})
vi.stubGlobal('cancelAnimationFrame', (id: number) => frames.delete(id))

const flush = async () => {
  await act(async () => {
    await Promise.resolve()
    runFrame()
    await nextTask()
  })
}

/** Every stylesheet token whose value reads chrome geometry, however many aliases deep. */
function geometryAliases(): string[] {
  const src = join(dirname(fileURLToPath(import.meta.url)), '..')

  const css = (readdirSync(src, { recursive: true }) as string[])
    .filter(file => file.endsWith('.css'))
    .map(file => readFileSync(join(src, file), 'utf8').replace(/\/\*[\s\S]*?\*\//g, ''))
    .join('\n')

  const declarations = [...css.matchAll(/(--[\w-]+)\s*:\s*([^;{}]+)/g)].map(([, name, value]) => ({
    name,
    reads: [...value.matchAll(/var\(\s*(--[\w-]+)/g)].map(read => read[1])
  }))

  const geometry = new Set(GEOMETRY_VARS)

  for (let size = 0; size !== geometry.size;) {
    size = geometry.size

    for (const { name, reads } of declarations) {
      if (reads.some(read => geometry.has(read))) {
        geometry.add(name)
      }
    }
  }

  return [...geometry].filter(name => !GEOMETRY_VARS.has(name)).sort()
}

afterEach(async () => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
  $accentOverride.set(null)
  $chatFontFamily.set('')
  __resetBackendSkinSync()
  localStorage.clear()
  root.style.cssText = originalStyle
  root.className = originalClass
  delete root.dataset.hermesMode
  delete root.dataset.hermesTheme
  window.document.getElementById('hermes-desktop-custom-css')?.remove()
  await flush()
})

describe('theme repaint subscriptions', () => {
  it('ignores geometry from the first subscription, coalesces real changes, and survives re-subscription', async () => {
    root.style.setProperty('--theme-primary', '#123456')
    await flush()
    const first = vi.fn()
    const second = vi.fn()
    const stopFirst = onThemeRepaint(first)
    const stopSecond = onThemeRepaint(second)
    disposers.push(stopFirst, stopSecond)

    for (const value of ['10px', '20px', '']) {
      for (const name of ['--workspace-left', '--workspace-right', '--glass-rail-edge']) {
        if (value) {
          root.style.setProperty(name, value)
        } else {
          root.style.removeProperty(name)
        }
      }

      await flush()
    }

    expect(first).not.toHaveBeenCalled()
    expect(second).not.toHaveBeenCalled()

    // Geometry must not hide real style changes in the SAME observer batch.
    root.style.setProperty('--workspace-left', '30px')
    root.style.setProperty('--theme-primary', '#654321')
    root.style.setProperty('--dt-font-sans', 'monospace')
    await flush()
    expect(first).toHaveBeenCalledTimes(1)
    expect(second).toHaveBeenCalledTimes(1)

    stopFirst()
    root.style.setProperty('--theme-primary', '#456789')
    await flush()
    expect(first).toHaveBeenCalledTimes(1)
    expect(second).toHaveBeenCalledTimes(2)
    stopSecond()
    root.style.setProperty('--theme-primary', '#abcdef')
    await flush()
    const resumed = vi.fn()
    disposers.push(onThemeRepaint(resumed))
    root.style.setProperty('--workspace-right', '45px')
    await flush()
    expect(resumed).not.toHaveBeenCalled()
    root.style.setProperty('--theme-primary', '#fedcba')
    await flush()
    expect(resumed).toHaveBeenCalledTimes(1)
    expect(first).toHaveBeenCalledTimes(1)
    expect(second).toHaveBeenCalledTimes(2)
  })

  it('publishes no repaint for chrome geometry written per drag/viewport frame', async () => {
    const repaint = vi.fn()
    disposers.push(onThemeRepaint(repaint))

    const geometry = [
      '--portal-rail-width',
      '--portal-sidebar-width',
      '--portal-band-start',
      '--portal-page-scrollbar-gutter',
      '--developer-tool-panel-width',
      '--titlebar-band-height',
      '--window-native-start',
      '--window-native-top',
      '--window-controls-right',
      '--browser-viewport-height',
      '--browser-viewport-top'
    ]

    for (const name of geometry) {
      for (const value of ['240px', '241px']) {
        root.style.setProperty(name, value)
        await flush()
      }

      root.style.removeProperty(name)
      await flush()
    }

    expect(repaint).toHaveBeenCalledTimes(0)
  })

  it('preserves arbitrary inline styles, removals, priority changes, and root theme attributes', async () => {
    const repaint = vi.fn()
    disposers.push(onThemeRepaint(repaint))

    const mutations = [
      () => root.style.setProperty('--author-token', 'rgb(1, 2, 3)'),
      () => root.style.setProperty('--author-token', 'rgb(1, 2, 3)', 'important'),
      () => root.style.removeProperty('--author-token'),
      () => {
        root.style.fontFamily = 'monospace'
      },
      () => root.style.setProperty('--dt-base-size', '18px'),
      () => root.style.removeProperty('--dt-base-size'),
      () => root.classList.toggle('dark'),
      () => {
        root.dataset.hermesMode = 'dark'
      },
      () => {
        root.dataset.hermesTheme = 'authored'
      },
      // applyTheme uses these writes to announce customCSS-only edits too.
      () => {
        root.dataset.hermesTheme = 'authored'
      }
    ]

    for (const [i, mutate] of mutations.entries()) {
      mutate()
      await flush()
      expect(repaint).toHaveBeenCalledTimes(i + 1)
    }
  })

  it('keeps geometry-driven authored CSS observable without changing its consumers', async () => {
    const style = window.document.createElement('style')
    style.id = 'hermes-desktop-custom-css'
    style.textContent = ':root { --author-width: var(--workspace-left); }'
    window.document.head.append(style)
    const repaint = vi.fn()
    disposers.push(onThemeRepaint(repaint))
    root.style.setProperty('--workspace-left', '37px')
    await flush()
    expect(repaint).toHaveBeenCalledOnce()
    style.remove()
    root.style.setProperty('--workspace-left', '38px')
    await flush()
    expect(repaint).toHaveBeenCalledOnce()
  })

  it('repaints a geometry-reading skin once per rail-drag move, and a palette change at once', async () => {
    const style = window.document.createElement('style')
    style.id = 'hermes-desktop-custom-css'
    style.textContent = ':root { --author-pad: calc(var(--portal-rail-width) / 10); }'
    window.document.head.append(style)
    const repaint = vi.fn()
    disposers.push(onThemeRepaint(repaint))

    // Each move: the rail's layout effect writes before rAF, the workspace ResizeObserver after it.
    for (let i = 0; i < 20; i += 1) {
      root.style.setProperty('--portal-rail-width', `${240 + i}px`)
      await Promise.resolve()
      runFrame()
      root.style.setProperty('--workspace-left', `${240 + i}px`)
      await Promise.resolve()
      await nextTask()
      // An idle frame before the next move: a slow drag must not split one move in two.
      runFrame()
      await nextTask()
    }

    expect(repaint).toHaveBeenCalledTimes(20)

    // A palette change publishes on its own observer batch, without waiting for a frame.
    root.style.setProperty('--theme-primary', '#102030')
    await Promise.resolve()
    expect(repaint).toHaveBeenCalledTimes(21)
    await flush()
    expect(repaint).toHaveBeenCalledTimes(21)
  })

  it.each([
    ['before its frame', () => {}],
    ['between its frame and the task after it', runFrame]
  ])('drops a deferred geometry repaint when the last listener leaves %s', async (_window, advance) => {
    const style = window.document.createElement('style')
    style.id = 'hermes-desktop-custom-css'
    style.textContent = ':root { --author-pad: calc(var(--portal-rail-width) / 10); }'
    window.document.head.append(style)
    const gone = vi.fn()
    const stop = onThemeRepaint(gone)
    root.style.setProperty('--portal-rail-width', '250px')
    await Promise.resolve()
    advance()
    stop()

    // A consumer mounting now has just read fresh styles: the old move is not its news.
    const mounted = vi.fn()
    disposers.push(onThemeRepaint(mounted))
    await flush()
    expect(mounted).toHaveBeenCalledTimes(0)
    expect(gone).toHaveBeenCalledTimes(0)

    root.style.setProperty('--portal-rail-width', '251px')
    await flush()
    expect(mounted).toHaveBeenCalledTimes(1)
  })

  it('ignores geometry under authored CSS that never reads it (a palette-only skin like Portal)', async () => {
    const style = window.document.createElement('style')
    style.id = 'hermes-desktop-custom-css'
    style.textContent = ':root { --ui-bg-chrome: var(--theme-background-seed); }'
    window.document.head.append(style)
    const repaint = vi.fn()
    disposers.push(onThemeRepaint(repaint))
    root.style.setProperty('--workspace-left', '41px')
    await flush()
    expect(repaint).not.toHaveBeenCalled()
    root.style.setProperty('--theme-primary', '#102030')
    await flush()
    expect(repaint).toHaveBeenCalledOnce()
  })

  it('repaints a skin that reads geometry through any built-in stylesheet alias', async () => {
    const aliases = geometryAliases()
    expect(aliases).toEqual(expect.arrayContaining(['--portal-rail-reserve', '--portal-panel-width']))

    const style = window.document.createElement('style')
    style.id = 'hermes-desktop-custom-css'
    window.document.head.append(style)
    const repaint = vi.fn()
    disposers.push(onThemeRepaint(repaint))
    const missed: string[] = []

    for (const [i, alias] of aliases.entries()) {
      repaint.mockClear()
      style.textContent = `body { --dt-primary: rgb(calc(var(${alias}) / 1px) 0 0); }`
      root.style.setProperty('--portal-rail-width', `${80 + i}px`)
      await flush()

      if (repaint.mock.calls.length !== 1) {
        missed.push(alias)
      }
    }

    expect(missed).toEqual([])
  })

  it('publishes no geometry repaint under any built-in skin, whose CSS reads no geometry', async () => {
    const skins = BUILTIN_THEME_LIST.filter(theme => theme.customCSS)
    expect(skins.map(theme => theme.name)).toContain('portal')

    const style = window.document.createElement('style')
    style.id = 'hermes-desktop-custom-css'
    window.document.head.append(style)
    const repaint = vi.fn()
    disposers.push(onThemeRepaint(repaint))

    for (const [i, skin] of skins.entries()) {
      style.textContent = skin.customCSS!
      root.style.setProperty('--portal-rail-width', `${80 + i}px`)
      root.style.setProperty('--portal-sidebar-width', `${240 + i}px`)
      await flush()
    }

    expect(repaint).toHaveBeenCalledTimes(0)
  })

  it('reads the provider paint after mount, skin/mode/font/accent changes, and same-palette customCSS edits', async () => {
    let setTheme!: (name: string) => void
    let setDarkMode!: () => void
    const paints = vi.fn()
    let mounts = 0
    let unmounts = 0

    function Controls() {
      const theme = useTheme()
      setTheme = theme.setTheme
      setDarkMode = () => theme.setMode('dark')

      return null
    }

    function Consumer() {
      const epoch = useThemeEpoch()
      useEffect(() => {
        mounts += 1

        return () => {
          unmounts += 1
        }
      }, [])
      useEffect(() => {
        paints({
          skin: root.dataset.hermesTheme,
          mode: root.dataset.hermesMode,
          primary: root.style.getPropertyValue('--theme-primary'),
          font: root.style.getPropertyValue('--dt-font-sans'),
          css: window.document.getElementById('hermes-desktop-custom-css')?.textContent
        })
      }, [epoch])

      return null
    }

    render(
      <ThemeProvider>
        <Controls />
        <Consumer />
      </ThemeProvider>
    )
    await flush()
    expect(paints).toHaveBeenLastCalledWith(
      expect.objectContaining({ skin: root.dataset.hermesTheme, mode: root.dataset.hermesMode })
    )

    await act(async () => setTheme('everforest'))
    await flush()
    expect(paints).toHaveBeenLastCalledWith(expect.objectContaining({ skin: 'everforest' }))
    await act(async () => setDarkMode())
    await flush()
    expect(paints).toHaveBeenLastCalledWith(expect.objectContaining({ mode: 'dark' }))
    await act(async () => $chatFontFamily.set('Theme Regression Font'))
    await flush()
    expect(paints).toHaveBeenLastCalledWith(
      expect.objectContaining({ font: expect.stringContaining('Theme Regression Font') })
    )
    const beforeAccent = paints.mock.lastCall![0].primary
    await act(async () => $accentOverride.set('#1234ab'))
    await flush()
    expect(paints.mock.lastCall![0].primary).not.toBe(beforeAccent)
    await act(async () => $accentOverride.set(null))

    const skin = {
      name: 'epoch-regression',
      colors: { background: '#000000', ui_text: '#eeeeee', ui_accent: '#ff8000' }
    }

    await act(async () => ingestBackendSkin({ ...skin, customCSS: 'body { font-weight: 400; }' }, { apply: true }))
    await flush()
    await act(async () => ingestBackendSkin({ ...skin, customCSS: 'body { font-weight: 600; }' }, { apply: true }))
    await flush()
    expect(paints).toHaveBeenLastCalledWith(expect.objectContaining({ css: 'body { font-weight: 600; }' }))
    expect(mounts).toBe(1)
    expect(unmounts).toBe(0)
  })
})
