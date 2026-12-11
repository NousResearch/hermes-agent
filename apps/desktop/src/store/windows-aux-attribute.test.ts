// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

const root = window.document.documentElement

/** Load the module fresh for `search`: the window-kind readers memoise their first answer. */
async function installFor(search: string) {
  window.history.replaceState({}, '', `/${search}#/`)
  vi.resetModules()
  const windows = await import('./windows')

  windows.installAuxWindowAttribute()

  return windows
}

describe('installAuxWindowAttribute', () => {
  afterEach(() => {
    root.removeAttribute('data-aux-window')
    window.history.replaceState({}, '', '/')
  })

  it.each(['?win=secondary', '?win=secondary&watch=1', '?win=hud', '?win=browser&tab=t1'])(
    'marks <html> in an auxiliary window (%s)',
    async search => {
      const { AUX_WINDOW_ATTRIBUTE } = await installFor(search)

      expect(root.hasAttribute(AUX_WINDOW_ATTRIBUTE)).toBe(true)
    }
  )

  it.each(['', '?profile=default', '?peer=1'])('leaves the main and peer windows alone (%s)', async search => {
    const { AUX_WINDOW_ATTRIBUTE } = await installFor(search)

    expect(root.hasAttribute(AUX_WINDOW_ATTRIBUTE)).toBe(false)
  })

  it('is the attribute the portal shell stylesheet keys its auxiliary-window clearance on', async () => {
    const { AUX_WINDOW_ATTRIBUTE } = await import('./windows')
    const css = readFileSync(resolve(import.meta.dirname, '../app/redesign/portal-shell.css'), 'utf8')

    expect(css).toContain(`:root[data-shell='portal'][${AUX_WINDOW_ATTRIBUTE}] [data-slot='layout-cover']`)
  })
})
