import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

const SRC = resolve(process.cwd(), 'src')
const read = (path: string) => readFileSync(resolve(SRC, path), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')

const GLYPHS = read('components/ui/portal-status-glyph.css')
const MOTION = read('app/redesign/tokens/motion.css')

/** A token's declared value in the redesign's motion scale. */
function token(name: string): string {
  const value = MOTION.match(new RegExp(`${name}\\s*:\\s*([^;]+);`))?.[1]?.trim()

  expect(value, `${name} in tokens/motion.css`).toBeTruthy()

  return value as string
}

const resolveVar = (value: string) => value.replace(/var\((--[\w-]+)\)/g, (_, name: string) => token(name))

/** Updates per second the glyph's turn makes: its step count over its period. A smooth (non-step)
 *  timing function updates on every display frame, so it has no rate of its own. */
function updatesPerSecond(selector: string): null | number {
  const body = GLYPHS.match(new RegExp(`\\${selector}\\s*\\{([^}]*)\\}`))?.[1] ?? ''
  const animation = resolveVar(body.match(/animation\s*:\s*([^;]+);/)?.[1] ?? '')
  const period = animation.match(/(\d+(?:\.\d+)?)(m?s)\b/)
  const steps = animation.match(/steps\((\d+)/)

  if (!period || !steps) {
    return null
  }

  const seconds = Number(period[1]) / (period[2] === 'ms' ? 1000 : 1)

  return Number(steps[1]) / seconds
}

describe('the live status glyph', () => {
  it.each(['.portal-indicator-spin', '.portal-indicator-orbit'])(
    '%s turns at a fixed ~24 updates a second, never once per display frame',
    selector => {
      // HADESK-759: a `linear` turn repainted the 11px glyph on every frame, so a 144Hz screen kept a
      // third to half of a renderer core busy for as long as a chat sat in `background`.
      const rate = updatesPerSecond(selector)

      expect(rate, `${selector} uses a steps() timing function`).not.toBeNull()
      expect(rate).toBeGreaterThanOrEqual(20)
      expect(rate).toBeLessThanOrEqual(30)
    }
  )
})
