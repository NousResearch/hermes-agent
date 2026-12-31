import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

// Self-drawn window controls on Windows/Linux must stay clickable above every sheet, modal and
// boot/blocking surface. This compares the z-index token rungs to each other (a relationship, not
// a pinned value); jsdom cannot resolve the cascade, so the token file is read.

const stripComments = (source: string) => source.replace(/\/\*[\s\S]*?\*\//g, '')
const rung = (css: string, name: string) => {
  const match = css.match(new RegExp(`${name}:\\s*(\\d+);`))

  if (!match) {
    throw new Error(`missing ${name}`)
  }

  return Number(match[1])
}

describe('caption cluster paint order', () => {
  const globals = stripStyles()

  it('stays reachable above every sheet, modal and boot/blocking surface', () => {
    const controls = rung(globals, '--z-window-controls')

    for (const rungName of [
      '--z-modal',
      '--z-over-modal',
      '--z-over-modal-content',
      '--z-switcher',
      '--z-connecting',
      '--z-onboarding',
      '--z-onboarding-popover',
      '--z-setup',
      '--z-crash'
    ]) {
      expect(controls).toBeGreaterThan(rung(globals, rungName))
    }
  })
})

function stripStyles(): string {
  return stripComments(readFileSync(resolve(process.cwd(), 'src', 'styles.css'), 'utf8'))
}
