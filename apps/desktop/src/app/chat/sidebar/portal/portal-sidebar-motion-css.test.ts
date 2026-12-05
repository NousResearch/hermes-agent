import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

const SIDEBAR_CSS = readFileSync(resolve(process.cwd(), 'src/app/chat/sidebar/portal/portal-sidebar.css'), 'utf8')
const MOTION_TOKENS = readFileSync(resolve(process.cwd(), 'src/app/redesign/tokens/motion.css'), 'utf8')

describe('HADESK-436 sidebar motion CSS', () => {
  it('crossfades hover and selection on isolated layers without moving the row', () => {
    expect(MOTION_TOKENS).toMatch(/--portal-motion-base: 180ms;/)
    expect(SIDEBAR_CSS).toMatch(/\.portal-session-row \{[^}]*isolation: isolate;/)
    expect(SIDEBAR_CSS).toMatch(
      /\.portal-session-row::before,\n\.portal-session-row::after \{[^}]*inset: 0;[^}]*opacity: 0;[^}]*transition: opacity var\(--portal-motion-base\) ease-in-out;/
    )
    expect(SIDEBAR_CSS).toMatch(/\.portal-session-row:hover::before \{\n {2}opacity: 1;/)
    expect(SIDEBAR_CSS).toMatch(/\.portal-session-row\[aria-current='page'\]/)
  })

  it('keeps the caret a non-rotating flip and reserves the count slot', () => {
    expect(SIDEBAR_CSS).toMatch(/\.portal-caret-flip/)
    expect(SIDEBAR_CSS).toMatch(/\.portal-machine-count \{[^}]*width: 3\.5rem;/)
    expect(SIDEBAR_CSS).not.toMatch(/\.portal-agent-collapse\[aria-expanded='true'\] svg \{\n {2}transform: rotate/)
  })

  it('clips the device and agent bodies and draws the outline above the card', () => {
    expect(SIDEBAR_CSS).toMatch(/\.portal-agent-body-clip,\n\.portal-machine-agents-clip \{[^}]*overflow: hidden;/)
    expect(SIDEBAR_CSS).toMatch(/\.portal-agent-outline \{[^}]*pointer-events: none;/)
    expect(SIDEBAR_CSS).toMatch(/\.portal-agent-outline rect \{[^}]*stroke-dasharray: 1;[^}]*stroke-dashoffset: 1;/)
  })

  it('turns the crossfade off for reduced motion and the renderer pause flag', () => {
    expect(SIDEBAR_CSS).toMatch(
      /@media \(prefers-reduced-motion: reduce\) \{\n {2}\.portal-session-row::before,\n {2}\.portal-session-row::after \{\n {4}transition: none;/
    )
    expect(SIDEBAR_CSS).toMatch(
      /:root\[data-renderer-animations-paused\] \.portal-session-row::before,\n:root\[data-renderer-animations-paused\] \.portal-session-row::after \{\n {2}transition: none;/
    )
  })
})
