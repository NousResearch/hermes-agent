import { PORTAL_SHELL_RELEASE_ENABLED } from '@hermes/shared/portal-shell-flag'

// Inlined: the notice shows when renderer assets may not load, so the wing cannot be a second request.
import wingUrl from '../assets/catalog-wing-retro.svg?inline'
import { readLocaleHint } from '../i18n/locale-hint'

import { isTransparentWindow } from './transparent-windows'
const SHELL_CHOICE_KEY = 'hermes.desktop.agentShell.v1'

/** Remember classic through this machine's shared store before the reload: the preload's boot
 *  snapshot would otherwise restore the redesign (the thing that failed) on the next load. */
function rememberClassic(): Promise<unknown> {
  try {
    localStorage.setItem(SHELL_CHOICE_KEY, 'false')
  } catch {
    // Blocked storage: the shared store and the forced query below still hold.
  }

  const written = window.hermesDesktop?.uiPreferences?.write({ values: { [SHELL_CHOICE_KEY]: 'false' } })

  return written?.catch(() => undefined) ?? Promise.resolve()
}

/** The same page forced into classic for one load: a store write that did not land cannot trap the
 *  user again. `location.replace` (not `history.replaceState`) because a native window is file://. */
function classicUrl(): string {
  try {
    const url = new URL(window.location.href)
    url.searchParams.set('shell', 'classic')

    return url.toString()
  } catch {
    return window.location.href
  }
}

type BootPalette = Record<'accent' | 'accentForeground' | 'background' | 'foreground', string>

/** The theme's snapshot that themes/boot-palette.ts writes, or null. Kept here rather than
 *  imported, so the renderer entry never needs another chunk before it can show this notice. */
export function readBootPalette(): BootPalette | null {
  try {
    const value: unknown = JSON.parse(localStorage.getItem('hermes-boot-palette') ?? 'null')
    const fields = ['accent', 'accentForeground', 'background', 'foreground'] as const

    const standalone = (field: (typeof fields)[number]) => {
      const color: unknown = (value as Partial<BootPalette>)[field]

      return typeof color === 'string' && color.trim() !== '' && !/var\(/i.test(color)
    }

    return typeof value === 'object' && value !== null && fields.every(standalone) ? (value as BootPalette) : null
  } catch {
    return null
  }
}

/** The brand wing, as `.brand-wing` (styles.css) draws it: restated inline because that
 *  stylesheet may be what failed to load. The drawing is optional: a mask that fails to
 *  load paints nothing, and the notice below it stands on its own. */
function brandWing(): HTMLElement {
  const wing = document.createElement('div')
  wing.setAttribute('aria-hidden', 'true')
  Object.assign(wing.style, {
    aspectRatio: '1008.72 / 433.61',
    color: '#0000f2',
    flexShrink: '0',
    isolation: 'isolate',
    margin: '0 0 24px',
    position: 'relative',
    width: 'min(48rem, 100%, 80vh)'
  })

  // The wing in the brand blue, then its green and red fringes: [colour, left %, top %].
  const layers = [
    ['currentColor', 48.262, 45.957],
    ['#79f200', 48.262 + 0.558, 45.957 + 1.296],
    ['#f20000', 48.262 - 0.928, 45.957 - 0.862]
  ] as const

  layers.forEach(([background, left, top], index) => {
    const drawing = document.createElement('div')
    Object.assign(drawing.style, {
      ...(index > 0 && { mixBlendMode: 'color-dodge', opacity: '0.45' }),
      aspectRatio: '78.1 / 156.92',
      background,
      left: `${left}%`,
      mask: `url("${wingUrl}") center / contain no-repeat`,
      maskMode: 'luminance',
      position: 'absolute',
      rotate: '45deg',
      top: `${top}%`,
      translate: '-50% -50%',
      width: '50.142%'
    })
    wing.append(drawing)
  })

  return wing
}

// Keep this independent of the app graph: its JavaScript or CSS may have failed to load.
export function showBootFailure(
  error: unknown,
  reload: (url?: string) => void = url => (url ? location.replace(url) : location.reload())
): void {
  console.error('Hermes failed to load', error)

  const root = document.getElementById('root')

  // A transparent window (the pet, the wake indicator) is click-through or too small for a
  // notice, and would only paint it over the user's desktop: there the cause is logged alone.
  if (!root || root.hasChildNodes() || isTransparentWindow()) {
    return
  }

  // With the theme's snapshot the notice paints its own background as well as its ink, so the
  // pair holds whatever the app's stylesheet did or did not paint behind it. Without one it
  // inherits the page's colours.
  const palette = readBootPalette()
  const notice = document.createElement('main')
  const russian = /^ru(?:[-_]|$)/i.test(readLocaleHint() || navigator.language)
  notice.lang = russian ? 'ru' : 'en'
  Object.assign(notice.style, {
    ...(palette && {
      background: palette.background,
      color: palette.foreground,
      inset: '0',
      overflow: 'auto',
      position: 'fixed'
    }),
    alignItems: 'center',
    boxSizing: 'border-box',
    colorScheme: 'inherit',
    display: 'flex',
    flexDirection: 'column',
    font: '16px/1.5 system-ui, sans-serif',
    justifyContent: 'center',
    minHeight: '100vh',
    padding: '24px',
    textAlign: 'center'
  })

  // Keep this copy in the entry chunk so recovery survives a broken app graph.
  const heading = document.createElement('h1')
  heading.textContent = russian ? 'Не удалось открыть приложение «Hermes»' : 'Hermes couldn’t load'
  heading.style.cssText = 'color: inherit; font-size: 1.125rem; font-weight: 600; margin: 0'

  const message = document.createElement('p')
  message.textContent = russian ? 'Часть приложения не загрузилась. Попробуйте открыть окно ещё раз.' : 'Part of the app didn’t load; reloading usually fixes it.'
  message.style.cssText = 'font-size: 0.875rem; opacity: 0.7; margin: 16px 0; max-width: 36em'

  const buttonChrome = (filled: boolean) => ({
    font: '500 0.875rem/1.25rem system-ui, sans-serif',
    color: filled ? palette?.accentForeground ?? 'inherit' : 'inherit',
    background: filled ? palette?.accent ?? 'transparent' : 'transparent',
    border: filled && palette ? 'none' : '1px solid currentColor',
    borderRadius: '2.5px',
    padding: '8px 20px',
    cursor: 'pointer'
  })

  const button = document.createElement('button')
  button.type = 'button'
  button.textContent = russian ? 'Загрузить снова' : 'Reload'
  Object.assign(button.style, buttonChrome(true))
  button.addEventListener('click', () => reload())

  const actions = document.createElement('div')
  Object.assign(actions.style, {
    display: 'flex',
    flexWrap: 'wrap',
    gap: '12px',
    justifyContent: 'center'
  })
  actions.append(button)

  if (PORTAL_SHELL_RELEASE_ENABLED) {
    // The escape hatch for a crash before React can show its own boundary: remember classic and
    // reload into it.
    const classicButton = document.createElement('button')
    classicButton.type = 'button'
    classicButton.textContent = russian ? 'Открыть классический интерфейс' : 'Start in classic'
    Object.assign(classicButton.style, buttonChrome(false))
    classicButton.addEventListener('click', () => {
      // The IPC write is already queued to main; the forced query covers the reload itself.
      void rememberClassic()
      reload(classicUrl())
    })
    actions.append(classicButton)
  }
  const alert = document.createElement('div')
  alert.setAttribute('role', 'alert')
  alert.append(heading, message)
  notice.append(brandWing(), alert, actions)
  root.append(notice)
}
