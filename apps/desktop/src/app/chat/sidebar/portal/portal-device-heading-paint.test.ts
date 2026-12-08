import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const SIDEBAR_CSS = readFileSync(join(dirname(fileURLToPath(import.meta.url)), 'portal-sidebar.css'), 'utf8')

/** Collapse whitespace so a selector or value can be matched however the formatter wraps it. */
const flat = (text: string) => text.replace(/\s+/g, ' ').trim()

/** Every style rule (top level or inside an at-rule) as [selector, body], comments stripped. */
const RULES: Array<[string, string]> = [
  ...SIDEBAR_CSS.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/(?<=^|[{}])\s*([^{}@]+?)\s*\{([^{}]*)\}/g)
].map(match => [flat(match[1]!), match[2]!])

/** The declarations of the one rule with exactly this selector. */
function ruleBody(selector: string): string {
  const bodies = RULES.filter(([candidate]) => candidate === flat(selector)).map(([, body]) => body)

  expect(bodies, selector).toHaveLength(1)

  return bodies[0]!
}

/** A declaration's value, or undefined when the rule does not set it. */
function declaration(body: string, property: string): string | undefined {
  const match = body.match(new RegExp(`(?:^|;|\\n)\\s*${property.replace(/[-]/g, '\\-')}\\s*:\\s*([^;]+);`))

  return match ? flat(match[1]!) : undefined
}

/** Split a comma list at depth 0 (commas inside var()/linear-gradient() stay put). */
function layers(value: string): string[] {
  const out: string[] = []
  let depth = 0
  let start = 0

  for (let index = 0; index < value.length; index++) {
    const char = value[index]

    if (char === '(') {
      depth++
    } else if (char === ')') {
      depth--
    } else if (char === ',' && depth === 0) {
      out.push(value.slice(start, index).trim())
      start = index + 1
    }
  }

  out.push(value.slice(start).trim())

  return out
}

const STATES = ":is(:hover, :has(:focus-visible), :has(.portal-machine-status[data-state='open']))"
const PRESSED = ':has(> :is(.portal-machine-row, .portal-machine-status):active)'

const OPEN = ".portal-sidebar [data-slot='gateway-group'][data-open='true'] > [data-slot='gateway-heading']"
const FOLDED_HOVER = `.portal-sidebar [data-slot='gateway-heading']${STATES}`
const FOLDED_PRESS = `[data-slot='gateway-heading']${PRESSED}`
const OPEN_HOVER = `${OPEN}${STATES}`
const OPEN_PRESS = `${OPEN}${PRESSED}`

/** The background-color an open heading paints in a state: its head-state token, resolved. */
function openHeadState(selector: string): string {
  const state = declaration(ruleBody(selector), '--portal-machine-head-state')

  expect(state, selector).toBeDefined()

  return state!
}

describe('HADESK-591 device heading paint across fold and unfold', () => {
  it('paints the open heading’s opaque sticky surface as image layers, never as background-color', () => {
    const background = declaration(ruleBody(OPEN), 'background')

    expect(background).toBeDefined()

    const stack = layers(background!)
    // Every layer of the shorthand is an image: a bare colour as the last layer would become the
    // heading's background-color, which the hover transition then eases into the folded state.
    expect(stack.every(layer => /^(linear-gradient\(|var\(--artwork-panel-noise\))/.test(layer))).toBe(true)
    // The sticky heading still covers what scrolls beneath it: the flattened sidebar surface, the
    // card's fill and the panel noise, with the state wash on top.
    expect(stack).toEqual([
      'linear-gradient(var(--portal-machine-head-state), var(--portal-machine-head-state))',
      'linear-gradient(var(--portal-sidebar-machine-fill), var(--portal-sidebar-machine-fill))',
      'var(--artwork-panel-noise)',
      'linear-gradient(var(--portal-sidebar-background), var(--portal-sidebar-background))'
    ])
    expect(declaration(ruleBody(OPEN), 'position')).toBe('sticky')
  })

  it('gives the open heading the same background-color a folded heading has in every state', () => {
    // background-color is declared after the shorthand, so the shorthand's reset cannot win.
    const body = ruleBody(OPEN)

    expect(body.indexOf('background-color:')).toBeGreaterThan(body.indexOf('background:'))
    expect(declaration(body, 'background-color')).toBe('var(--portal-machine-head-state)')

    // Rest: neither form paints a colour of its own.
    expect(openHeadState(OPEN)).toBe('transparent')
    expect(declaration(ruleBody(".portal-sidebar [data-slot='gateway-heading']"), 'background')).toBeUndefined()

    // Hover / keyboard focus / open dropdown: the pointer resting on the caret through a toggle.
    expect(openHeadState(OPEN_HOVER)).toBe(declaration(ruleBody(FOLDED_HOVER), 'background'))

    // Press on the name row or the status.
    expect(openHeadState(OPEN_PRESS)).toBe(declaration(ruleBody(FOLDED_PRESS), 'background'))
  })

  it('keeps the heading’s eased hover, which is what turned a colour swap into a flash', () => {
    const transitioned = RULES.find(
      ([selector, body]) =>
        selector.includes("[data-slot='gateway-heading']") && declaration(body, 'transition') !== undefined
    )

    expect(transitioned).toBeDefined()
    expect(declaration(transitioned![1], 'transition')).toMatch(/background-color var\(--portal-motion-fast\)/)
  })
})
