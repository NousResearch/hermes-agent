import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { expect, it } from 'vitest'

// A narrow sheet's live pane body is a separate box anchored to a slot inside the sheet. jsdom resolves
// neither the cascade nor anchor(), so this compares the two rules with each other: when the schemes
// differ the anchor is lost and the preview is 0px high.
const css = readFileSync(resolve(process.cwd(), 'src/app/redesign/portal-shell.css'), 'utf8')

const declared = (selector: string, property: string) => {
  const start = css.indexOf(`:root[data-shell='portal'] ${selector} {`)
  const body = start < 0 ? '' : css.slice(start, css.indexOf('}', start))

  return body.match(new RegExp(`\\s${property}:\\s*([^;]+);`))?.[1]
}

it.each(['position', 'z-index'])('gives a narrow sheet and its live pane body the same %s', property => {
  const sheet = declared('[data-narrow-overlay]', property)

  expect(sheet).toBeDefined()
  expect(declared('[data-pane-host][data-pane-overlay]', property)).toBe(sheet)
})
