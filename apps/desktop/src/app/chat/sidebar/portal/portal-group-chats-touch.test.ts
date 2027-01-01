import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { expect, it } from 'vitest'

// The touch strip's geometry is a media-query layout the DOM cannot report, and a regression there
// covers the last Group chats row with the sash (HADESK-1546). Read the stylesheet instead, the way
// the other redesign stylesheet invariants do.
const RAW = readFileSync(resolve(process.cwd(), 'src/app/chat/sidebar/portal/portal-sidebar.css'), 'utf8')
const CSS = RAW.replace(/\/\*[\s\S]*?\*\//g, '')
  .replace(/\s+/g, ' ')
  .trim()
const TOUCH = '@media (hover: none), (pointer: coarse)'
const STRIP = ".portal-sidebar [data-slot='group-chats-section'][data-open='true']"

interface Rule {
  body: string
  context: string[]
  prelude: string
}

/** Every leaf rule in source order, each carrying the at-rules it sits inside. */
function rulesOf(css: string): Rule[] {
  const rules: Rule[] = []
  const stack: string[] = []
  let prelude = ''
  let index = 0

  while (index < css.length) {
    const char = css[index]

    if (char === '{') {
      const head = prelude.trim()

      prelude = ''

      if (head.startsWith('@')) {
        stack.push(head)
        index++
        continue
      }

      let depth = 1
      let end = index + 1

      for (; end < css.length && depth > 0; end++) {
        depth += css[end] === '{' ? 1 : css[end] === '}' ? -1 : 0
      }

      rules.push({ body: css.slice(index + 1, end - 1), context: [...stack], prelude: head })
      index = end
      continue
    }

    if (char === '}') {
      stack.pop()
      prelude = ''
      index++
      continue
    }

    prelude += char
    index++
  }

  return rules
}

const RULES = rulesOf(CSS)
const declares = (body: string, property: string) => new RegExp(`(^|;)\\s*${property}\\s*:`).test(body)

const specificity = (prelude: string) => [
  (prelude.match(/#[\w-]+/g) ?? []).length,
  (prelude.match(/\.[\w-]+/g) ?? []).length,
  (prelude.match(/\[[^\]]+\]/g) ?? []).length
]
const compare = (left: number[], right: number[]) => left.reduce((acc, part, at) => acc || part - right[at], 0)

/** The compound a selector actually styles: the last one, with `:is()`/`:not()` bodies flattened. */
const subjectOf = (prelude: string) =>
  prelude
    .replace(/\([^()]*\)/g, '')
    .split(/[\s>+~]+/)
    .filter(Boolean)
    .at(-1) ?? ''

const touchRule = RULES.find(rule => rule.prelude === STRIP && rule.context.includes(TOUCH))!

it('reserves the sash strip under every open Group chats, not only beside an open Pinned', () => {
  expect(touchRule, `no ${STRIP} rule inside ${TOUCH}`).toBeTruthy()

  // Touch puts the sash on the section's own bottom edge; the reservation must cover the row above
  // it whether Pinned is open, collapsed, or an empty shelf.
  expect(touchRule.body).toContain('min-height: calc(var(--portal-section-floor) + var(--portal-touch-target));')
  expect(touchRule.body).toContain('padding-block-end: var(--portal-touch-target);')
  expect(RULES.filter(rule => rule.context.includes(TOUCH)).map(rule => rule.prelude)).not.toContain(
    `.portal-sidebar [data-slot='pinned-section'][data-open='true'] ~ ${STRIP}`
  )
})

it('no rule that reaches an open Group chats outranks the touch reservation', () => {
  // A rule with one attribute more than the reservation — the pinned-sibling `min-height` copies
  // this PR used to carry — won silently and left the section at its caption, with the 44px strip
  // padding on top of it: every row hidden. Rules that exclude the open section with `:not(...)`
  // cannot reach it, so only those are allowed above.
  const reachable = RULES.filter(
    rule =>
      // The rule's own subject, never a section it walks past on the way to Agents.
      subjectOf(rule.prelude).includes("[data-slot='group-chats-section']") &&
      !subjectOf(rule.prelude).includes(':not') &&
      rule.prelude !== STRIP &&
      declares(rule.body, 'min-height') &&
      (rule.context.length === 0 ||
        rule.context.some(at => at.includes('(hover: none)') || at.includes('(pointer: coarse)')))
  )

  const beaten = reachable.filter(rule => {
    const delta = compare(specificity(rule.prelude), specificity(STRIP))

    // Equal weight is fine while the reservation comes later: it is the one that ends up applied.
    return delta > 0 || (delta === 0 && RULES.indexOf(rule) > RULES.indexOf(touchRule))
  })

  expect(beaten.map(rule => rule.prelude)).toEqual([])
})
