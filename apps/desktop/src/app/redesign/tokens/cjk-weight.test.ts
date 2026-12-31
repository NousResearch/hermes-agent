import { readdirSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { expect, it } from 'vitest'

const TOKENS = dirname(fileURLToPath(import.meta.url))

const css = [
  join(TOKENS, '../../../styles.css'),
  ...readdirSync(TOKENS)
    .filter(f => f.endsWith('.css'))
    .map(f => join(TOKENS, f))
]
  .map(file => readFileSync(file, 'utf8'))
  .join('\n')

const token = (name: string) => Number(new RegExp(`${name}: (\\d+);`).exec(css)?.[1])

/** The weight ranges a family declares, lightest first. */
const ranges = (family: string) =>
  [...css.matchAll(/@font-face \{([^}]*)\}/g)]
    .map(([, body]) => body)
    .filter(body => body.includes(`font-family: '${family}'`) && !body.includes('font-style: italic'))
    .map(body => /font-weight: (\d+)(?: (\d+))?;/.exec(body)!)
    .map(([, from, to = from]) => [Number(from), Number(to)] as const)
    .sort((a, b) => a[0] - b[0])

/** The weight a face draws for a request over 500 (CSS Fonts 4 §5.2: in range, else heavier, else lighter). */
function drawn(family: string, want: number): number {
  const all = ranges(family)

  return all.some(([from, to]) => from <= want && want <= to)
    ? want
    : (all.find(([from]) => from > want)?.[0] ?? all.at(-1)![1])
}

it('draws a label at 600 in the bundled faces while Asian text keeps its regular face until real emphasis', () => {
  const label = token('--portal-weight-medium')
  const emphasis = token('--portal-weight-semibold')

  expect(token('--font-weight-medium')).toBe(label)

  for (const family of ['Mona Sans', 'Oswald', 'Noto Sans Thai']) {
    expect(drawn(family, label), family).toBe(600)
    expect(drawn(family, emphasis), family).toBe(600)
  }

  for (const family of ['Portal JP', 'Portal SC', 'Portal TC', 'Portal KR', 'Portal Hangul']) {
    const [regular, bold] = ranges(family)

    expect(label, family).toBeLessThanOrEqual(regular[1])
    expect(emphasis, family).toBeGreaterThanOrEqual(bold[0])
  }
})
