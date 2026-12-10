// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { installRendererAnimationPauseState, RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE } from './renderer-loop-pause'

describe('installRendererAnimationPauseState', () => {
  afterEach(() => {
    document.documentElement.removeAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)
    vi.restoreAllMocks()
  })

  it('keeps visible animations running across blur and focus, and cleans up its root state', () => {
    let focused = true
    vi.spyOn(document, 'hasFocus').mockImplementation(() => focused)

    const dispose = installRendererAnimationPauseState()
    expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)

    focused = false
    window.dispatchEvent(new Event('blur'))
    expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)

    focused = true
    window.dispatchEvent(new Event('focus'))
    expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)

    focused = false
    window.dispatchEvent(new Event('blur'))
    dispose()
    expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)
  })
})

describe('hidden window CSS animation pause contract', () => {
  const cssText = readFileSync(resolve(process.cwd(), 'src/styles.css'), 'utf8')

  const pauseRule = (): string => {
    const match = cssText.match(
      /:root\[data-renderer-animations-paused\] \* \{[\s\S]*?animation-play-state:\s*paused\s*!important;[\s\S]*?\}/
    )
    expect(match).not.toBeNull()
    expect(cssText).toMatch(
      /:root\[data-renderer-animations-paused\] \*::before,\s*:root\[data-renderer-animations-paused\] \*::after \{[\s\S]*?animation-play-state:\s*paused\s*!important;/
    )
    return match![0]
  }

  afterEach(() => {
    document.documentElement.removeAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)
    document.body.innerHTML = ''
    document.head.querySelector('style[data-renderer-pause-rule]')?.remove()
  })

  it('pauses arbitrary core and plugin-injected animations when data-renderer-animations-paused is set', () => {
    const style = document.createElement('style')
    style.dataset.rendererPauseRule = 'true'
    style.textContent = `
      .custom-plugin-pulse { animation-play-state: running; }
      ${pauseRule()}
    `
    document.head.appendChild(style)

    document.body.innerHTML = '<div class="custom-plugin-pulse" id="plugin-node"></div>'
    const node = document.getElementById('plugin-node')!

    expect(getComputedStyle(node).animationPlayState).toBe('running')

    document.documentElement.setAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE, '')
    expect(getComputedStyle(node).animationPlayState).toBe('paused')
  })
})
