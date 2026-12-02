// Inlined: the notice shows when renderer assets may not load, so the wing cannot be a second request.
import wingUrl from '../assets/catalog-wing-retro.svg?inline'
import { readLocaleHint } from '../i18n/locale-hint'

import { isTransparentWindow } from './transparent-windows'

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
export function showBootFailure(error: unknown, reload: () => void = () => location.reload()): void {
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

  const button = document.createElement('button')
  button.type = 'button'
  button.textContent = russian ? 'Загрузить снова' : 'Reload'
  Object.assign(button.style, {
    font: '500 0.875rem/1.25rem system-ui, sans-serif',
    color: palette?.accentForeground ?? 'inherit',
    background: palette?.accent ?? 'transparent',
    border: palette ? 'none' : '1px solid currentColor',
    borderRadius: '2.5px',
    padding: '8px 20px',
    cursor: 'pointer'
  })
  button.addEventListener('click', () => reload())

  const alert = document.createElement('div')
  alert.setAttribute('role', 'alert')
  alert.append(heading, message)
  notice.append(brandWing(), alert, button)
  root.append(notice)
}
