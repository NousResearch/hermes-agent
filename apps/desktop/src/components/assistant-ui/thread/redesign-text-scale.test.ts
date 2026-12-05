import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

import { parseCssBlocks } from '@/lib/design-tokens'

// The shipped redesign transcript stylesheet (vitest does not load CSS modules).
const here = dirname(fileURLToPath(import.meta.url))
const transcript = parseCssBlocks(readFileSync(join(here, 'redesign.css'), 'utf8'))

/** styles.css derives these from the chat text scale; a redesign rule that sets them is the size. */
const SCALED_TOKENS = [
  '--conversation-tool-font-size',
  '--conversation-caption-font-size',
  '--conversation-line-height'
]
/** The transcript's own text steps, each `calc(<step> * var(--chat-text-scale, 1))`. */
const SCALED_STEPS = [
  '--portal-conversation-meta-size',
  '--portal-conversation-body-size',
  '--portal-conversation-meta-line'
]

const blocks = (block = transcript): { prelude: string; decls: { prop: string; value: string }[] }[] =>
  block.children.flatMap(child => [child, ...blocks(child)])

const conversationRules = blocks().filter(block =>
  /\[data-slot='aui_thread-content'\]|\[data-room-transcript\]/.test(block.prelude)
)

describe('the redesigned transcript and the chat text scale (HADESK-254)', () => {
  it('derives its own text steps from the chat text scale', () => {
    const steps = new Map(conversationRules.flatMap(rule => rule.decls).map(decl => [decl.prop, decl.value]))

    for (const name of SCALED_STEPS) {
      expect(steps.get(name), name).toMatch(/\* var\(--chat-text-scale, 1\)\)$/)
    }
  })

  it('never pins a tool row, caption or line to a size the chat text scale cannot move', () => {
    const pinned = conversationRules.flatMap(rule =>
      rule.decls
        .filter(decl => SCALED_TOKENS.includes(decl.prop))
        .filter(decl => !/--chat-text-scale|--portal-conversation-|--conversation-/.test(decl.value))
        .map(decl => `${rule.prelude.replace(/\s+/g, ' ')} { ${decl.prop}: ${decl.value} }`)
    )

    expect(pinned).toEqual([])
  })
})
