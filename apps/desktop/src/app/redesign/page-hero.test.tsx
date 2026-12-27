import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { expect, it } from 'vitest'

const css = readFileSync(resolve(__dirname, 'page-hero.css'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')

const selectors = [...css.matchAll(/(?<=^|[{}])\s*([^{}@]+?)\s*\{[^{}]*\}/g)].map(match => match[1]!.trim())

// The sheet applies to every page. A `~` rule whose subject matches a highlighted token makes the browser
// walk all the tokens before it, for each token: a line of n tokens costs n² steps and the window freezes.
it('never tests text spans against their earlier siblings', () => {
  const siblingRules = selectors.filter(selector => selector.includes('~'))

  expect(siblingRules.length).toBeGreaterThan(0)

  for (const selector of siblingRules) {
    const token = document.createElement('span')

    expect(token.matches(selector.split('~').at(-1)!.trim())).toBe(false)
  }
})

it('lifts the content after the hero above the artwork', () => {
  const lift = selectors.find(selector => selector.includes('~'))!

  document.documentElement.dataset.shell = 'portal'
  document.body.innerHTML = '<nav></nav><div class="portal-page-hero"></div><header></header><section><p></p></section>'

  expect([...document.querySelectorAll(lift)].map(element => element.localName)).toEqual(['header', 'section'])
  delete document.documentElement.dataset.shell
})
