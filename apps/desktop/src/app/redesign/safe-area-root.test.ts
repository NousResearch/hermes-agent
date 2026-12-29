// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { afterEach, expect, it } from 'vitest'

// The root is fixed to its safe-area insets. With a height of its own (styles.css gives it 100%) the
// bottom inset loses, and the composer ends below the screen by the top inset.
const css = readFileSync(resolve(process.cwd(), 'src/app/redesign/portal-shell.css'), 'utf8')
const rules = css.match(/^html\[[^{]*\[data-portal-safe-area\][^{]*#root[^{]*\{[^}]*\}/gm) ?? []

afterEach(() => {
  document.head.replaceChildren()
  document.body.replaceChildren()
})

it.each([undefined, 'open'])('sizes the inset app root from its insets (keyboard: %s)', keyboard => {
  const style = document.createElement('style')
  style.textContent = `#root { height: 100%; }\n${rules.join('\n')}`
  document.head.append(style)
  Object.assign(document.documentElement.dataset, { hermesDesktopHost: 'browser', shell: 'portal', portalSafeArea: '' })

  if (keyboard) {
    document.documentElement.dataset.virtualKeyboard = keyboard
  }

  const root = document.createElement('div')
  root.id = 'root'
  document.body.append(root)

  expect(getComputedStyle(root).position).toBe('fixed')
  expect(getComputedStyle(root).height).toBe('auto')
})
