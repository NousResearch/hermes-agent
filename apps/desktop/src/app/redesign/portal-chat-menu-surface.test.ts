// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

/**
 * HADESK-592: the chat's menus had no visible edge on dark — the shared menu surface was the
 * page-elevated fill (#0D0D1E) with its border-width zeroed, which sits inside the conversation
 * stage (#0E0E23). The model picker stays distinct because it floats on the raised #202033 with
 * a 1px perimeter stroke. Every chat menu is a Radix dropdown/context surface, so the fix
 * belongs in the shared surface rule: dark takes the picker's fill, stroke and shadow; light
 * keeps the white borderless surface and classic never matches the portal gate.
 *
 * The four surfaces this ticket names:
 *  1. "Open in this panel" — dropdown-menu-content (portal-panel-add-menu)
 *  2. the chat toolbar's View dropdown — dropdown-menu-content (portal-chat-view-menu)
 *  3. the right-sidebar overflow (Hide right sidebar / Layout editor) — dropdown-menu-content
 *  4. a conversation tab's right-click menu and its submenus — context-menu-content / -sub-content
 */

const flat = (text: string) => text.replace(/\s+/g, ' ').trim()

interface Rule {
  body: string
  selector: string
}

/** Every style rule (top level or inside an at-rule), comments stripped. */
function rules(css: string): Rule[] {
  return [
    ...css.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/(?<=^|[{}])\s*([^{}@]+?)\s*\{([^{}]*)\}/g)
  ].map(match => ({ body: match[2]!, selector: flat(match[1]!) }))
}

/** A declaration's value, or undefined when the rule does not set it. */
function declaration(body: string, property: string): string | undefined {
  const match = body.match(new RegExp(`(?:^|;|\\n)\\s*${property.replaceAll('-', '\\-')}\\s*:\\s*([^;]+);`))

  return match ? flat(match[1]!) : undefined
}

function tokenBlock(css: string, selector: string): Map<string, string> {
  const body = rules(css)
    .filter(rule => rule.selector === selector)
    .map(rule => rule.body)
    .join(';')
  const tokens = new Map<string, string>()

  for (const match of body.matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) {
    tokens.set(match[1]!, flat(match[2]!))
  }

  return tokens
}

const FLOATING_CSS = readFileSync(resolve(__dirname, 'portal-floating.css'), 'utf8')
const COLOR_CSS = readFileSync(resolve(__dirname, 'tokens/color.css'), 'utf8')
const RAW_CSS = readFileSync(resolve(__dirname, 'tokens/raw.css'), 'utf8')
const SHAPE_CSS = readFileSync(resolve(__dirname, 'tokens/shape.css'), 'utf8')
const PORTAL_SHELL_CSS = readFileSync(resolve(__dirname, 'portal-shell.css'), 'utf8')
const CHAT_IDENTITY_CSS = readFileSync(
  resolve(__dirname, '../../components/chat-identity-chip.css'),
  'utf8'
)
const MESSAGE_REACTIONS_TSX = readFileSync(
  resolve(__dirname, '../../components/assistant-ui/thread/message-reactions.tsx'),
  'utf8'
)

const FLOATING_RULES = rules(FLOATING_CSS)

const ROOT = ":root[data-shell='portal']"
const LIGHT = ":root[data-shell='portal']:not(.dark)"
const DARK = ":root[data-shell='portal'].dark"

const darkTokens = tokenBlock(COLOR_CSS, ROOT)
const lightTokens = tokenBlock(COLOR_CSS, LIGHT)
const rawTokens = tokenBlock(RAW_CSS, ROOT)
const darkShape = tokenBlock(SHAPE_CSS, ROOT)
const lightShape = tokenBlock(SHAPE_CSS, LIGHT)

/** The one shared HADESK-592 rule: dark-scoped, on the menu surface group. */
const CHAT_MENU_RULE = FLOATING_RULES.find(
  rule =>
    rule.selector.startsWith(DARK) &&
    rule.selector.includes("[data-slot='dropdown-menu-content']") &&
    rule.selector.includes("[data-slot='context-menu-content']")
)

/** The model-picker reference (HADESK-532) this ticket says to copy. */
const PICKER_RULE = FLOATING_RULES.find(
  rule =>
    rule.selector.includes("[data-model-picker-surface='true']") &&
    declaration(rule.body, 'background-color') === 'var(--portal-surface-floating)'
)

/** The un-scoped surface rule every portal menu/popover starts from. */
const BASE_SURFACE_RULE = FLOATING_RULES.find(
  rule =>
    rule.selector.startsWith(":root[data-shell='portal'] :is(") &&
    rule.selector.includes("[data-slot='dropdown-menu-content']") &&
    declaration(rule.body, 'background-color') === 'var(--portal-surface-elevated)'
)

/** The rule that removes the menu stroke outside the picker. */
const BASE_MENU_RULE = FLOATING_RULES.find(
  rule =>
    rule.selector.startsWith(":root[data-shell='portal'] :is(") &&
    rule.selector.includes("[data-slot='dropdown-menu-content']") &&
    declaration(rule.body, 'border-width') === '0'
)

const MENU_SLOTS = [
  'dropdown-menu-content',
  'dropdown-menu-sub-content',
  'context-menu-content',
  'context-menu-sub-content'
] as const

/** The four menus, rendered as their primitives render them, with the classes their callers pass. */
const CHAT_MENUS: Array<[string, string]> = [
  ['Open in this panel', '<div data-slot="dropdown-menu-content" class="portal-panel-add-menu"></div>'],
  ['the View dropdown', '<div data-slot="dropdown-menu-content" class="portal-chat-view-menu"></div>'],
  ['the right-sidebar overflow', '<div data-slot="dropdown-menu-content" class="portal-panel-add-menu"></div>'],
  ['a conversation tab menu', '<div data-slot="context-menu-content" class="w-max min-w-40"></div>'],
  ['its Appearance submenu', '<div data-slot="context-menu-sub-content"></div>'],
  ['its Move to project submenu', '<div data-slot="context-menu-sub-content"></div>'],
  ['a dropdown submenu such as View’s', '<div data-slot="dropdown-menu-sub-content"></div>']
]

function matchesInShell(shell: 'classic' | 'portal', dark: boolean, html: string): boolean[] {
  document.documentElement.setAttribute('data-shell', shell)
  document.documentElement.classList.toggle('dark', dark)
  document.body.innerHTML = html

  return [...document.body.children].map(node => node.matches(CHAT_MENU_RULE!.selector))
}

afterEach(() => {
  document.documentElement.removeAttribute('data-shell')
  document.documentElement.classList.remove('dark')
  document.body.innerHTML = ''
})

describe('HADESK-592 chat menus take the model picker’s dark floating surface', () => {
  it('defines one dark-only shared rule for every dropdown, context and popover surface', () => {
    expect(CHAT_MENU_RULE, 'missing the dark shared menu surface rule').toBeDefined()
    expect(CHAT_MENU_RULE!.selector).not.toContain(':not(.dark)')

    for (const slot of MENU_SLOTS) {
      expect(CHAT_MENU_RULE!.selector).toContain(`[data-slot='${slot}']`)
    }

    expect(CHAT_MENU_RULE!.selector).toContain("[data-slot='select-content']")
    expect(CHAT_MENU_RULE!.selector).toContain(
      "[data-slot='popover-content']:not([data-variant='accent'])"
    )
  })

  it('uses exactly the model picker’s surface, stroke and shadow tokens, never a raw colour', () => {
    expect(PICKER_RULE, 'missing the model picker surface rule').toBeDefined()
    expect(CHAT_MENU_RULE).toBeDefined()

    const surface = declaration(CHAT_MENU_RULE!.body, 'background-color')
    const border = declaration(CHAT_MENU_RULE!.body, 'border')
    const shadow = declaration(CHAT_MENU_RULE!.body, 'box-shadow')

    expect(surface).toBe('var(--portal-surface-floating)')
    expect(border).toBe('1px solid var(--portal-stroke-floating-menu)')
    expect(shadow).toBe('var(--portal-shadow-floating)')
    expect(declaration(CHAT_MENU_RULE!.body, '--popover-surface')).toBe(
      'var(--portal-surface-floating)'
    )
    expect(declaration(CHAT_MENU_RULE!.body, 'backdrop-filter')).toBe('none')

    expect(declaration(PICKER_RULE!.body, 'background-color')).toBe(surface)
    expect(declaration(PICKER_RULE!.body, 'border')).toBe(border)
    expect(declaration(PICKER_RULE!.body, 'box-shadow')).toBe(shadow)

    // The rule reads the design system, not a colour literal.
    expect(CHAT_MENU_RULE!.body).not.toMatch(/#[0-9a-f]{3,8}\b|rgba?\(|hsla?\(/i)
  })

  it('resolves the dark tokens to the raised floating fill, the 14% rim and the dark drop shadow', () => {
    expect(darkTokens.get('--portal-surface-floating')).toBe('var(--portal-raw-floating-dark)')
    expect(rawTokens.get('--portal-raw-floating-dark')).toBe('#202033')
    expect(darkTokens.get('--portal-stroke-floating-menu')).toBe('var(--portal-raw-ink-14)')
    expect(rawTokens.get('--portal-raw-ink-14')).toBe(
      'color-mix(in srgb, var(--ui-base) 14%, transparent)'
    )
    expect(darkShape.get('--portal-shadow-floating')).toBe('0 8px 24px var(--portal-raw-shadow-50)')

    // The old page-elevated fill is what blended into the stage; menus no longer use it on dark.
    expect(darkTokens.get('--portal-surface-elevated')).toBe('var(--portal-raw-elevated-dark)')
    expect(rawTokens.get('--portal-raw-elevated-dark')).toBe('#0d0d1e')
  })

  it('leaves light mode on its borderless white surface and the light shadow', () => {
    expect(lightTokens.get('--portal-surface-floating')).toBe('var(--portal-surface-elevated)')
    expect(lightTokens.get('--portal-surface-elevated')).toBe('var(--portal-raw-elevated-light)')
    expect(rawTokens.get('--portal-raw-elevated-light')).toBe('#ffffff')
    expect(lightShape.get('--portal-shadow-floating')).toBe(
      '0 1px 2px var(--portal-raw-shadow-4), 0 8px 24px var(--portal-raw-shadow-8)'
    )

    // The base (light) rules are untouched: elevated fill and no menu stroke.
    expect(BASE_SURFACE_RULE, 'missing the base surface rule').toBeDefined()
    expect(declaration(BASE_SURFACE_RULE!.body, 'background-color')).toBe(
      'var(--portal-surface-elevated)'
    )
    expect(BASE_MENU_RULE, 'missing the borderless menu rule').toBeDefined()
    expect(declaration(BASE_MENU_RULE!.body, 'border-width')).toBe('0')

    // The dark rule must come after the border-width reset to win the cascade.
    expect(FLOATING_RULES.indexOf(CHAT_MENU_RULE!)).toBeGreaterThan(
      FLOATING_RULES.indexOf(BASE_MENU_RULE!)
    )

    // Light resolves the picker fill to the same elevated white through the token chain.
    expect(lightTokens.get('--portal-surface-floating')).toBe('var(--portal-surface-elevated)')
    expect(rawTokens.get('--portal-raw-elevated-light')).toBe('#ffffff')
  })

  it('matches all four chat menus and their submenus on dark', () => {
    const html = CHAT_MENUS.map(([, markup]) => markup).join('')
    const dark = matchesInShell('portal', true, html)

    expect(dark).toEqual(CHAT_MENUS.map(() => true))
  })

  it('never matches in light mode', () => {
    const html = CHAT_MENUS.map(([, markup]) => markup).join('')
    const light = matchesInShell('portal', false, html)

    expect(light).toEqual(CHAT_MENUS.map(() => false))
  })

  it('never matches the classic shell', () => {
    const html = CHAT_MENUS.map(([, markup]) => markup).join('')
    const classic = matchesInShell('classic', true, html)

    expect(classic).toEqual(CHAT_MENUS.map(() => false))
  })

  it('gates every rule that touches a menu surface on the portal shell', () => {
    const menuRules = FLOATING_RULES.filter(rule =>
      MENU_SLOTS.some(slot => rule.selector.includes(`[data-slot='${slot}']`))
    )

    expect(menuRules.length).toBeGreaterThan(0)

    for (const rule of menuRules) {
      expect(rule.selector, rule.selector).toContain(ROOT)
    }
  })
})

describe('HADESK-592 menu rows and sticky headers inherit the raised floating surface', () => {
  it('paints the emoji picker’s sticky category header from the local popover surface', () => {
    expect(MESSAGE_REACTIONS_TSX).toMatch(
      /CategoryHeader:[\s\S]*?className="bg-\(--popover-surface\)[^"]*"/
    )
    expect(MESSAGE_REACTIONS_TSX).not.toMatch(/CategoryHeader:[\s\S]*?bg-\(--ui-bg-elevated\)/)
    // The local surface override keeps Classic on its own elevated fill.
    expect(MESSAGE_REACTIONS_TSX).toContain('[--popover-surface:var(--ui-bg-elevated)]')
  })

  it('lifts the tab-overflow rows on the floating hover token, never the chrome hover token', () => {
    const portalShellRules = rules(PORTAL_SHELL_CSS)
    const highlightedRow = portalShellRules.find(rule =>
      rule.selector.endsWith(".portal-tab-overflow-row[data-highlighted='true']")
    )
    const closeAll = portalShellRules.find(rule =>
      rule.selector.endsWith('.portal-tab-overflow-close-all:hover')
    )

    expect(highlightedRow, 'missing the tab-overflow highlighted row').toBeDefined()
    expect(closeAll, 'missing the tab-overflow Close all row').toBeDefined()
    expect(declaration(highlightedRow!.body, 'background-color')).toBe(
      'var(--portal-surface-floating-hover)'
    )
    expect(declaration(closeAll!.body, 'background-color')).toBe(
      'var(--portal-surface-floating-hover)'
    )
    expect(highlightedRow!.body).not.toContain('--portal-surface-chrome-hover')
    expect(closeAll!.body).not.toContain('--portal-surface-chrome-hover')
  })

  it('lifts the agent-chip menu rows on the floating hover token', () => {
    const chipRow = rules(CHAT_IDENTITY_CSS).find(rule =>
      rule.selector.includes('.chat-agent-chip-menu-item:hover')
    )

    expect(chipRow, 'missing the agent-chip menu row hover').toBeDefined()
    expect(chipRow!.selector).toContain('.chat-agent-chip-menu-item:focus-visible')
    expect(declaration(chipRow!.body, 'background-color')).toBe(
      'var(--portal-surface-floating-hover)'
    )
    expect(chipRow!.body).not.toContain('--portal-surface-chrome-hover')
  })

  it('resolves the floating hover to the 7% ink step on both modes’ floating fill', () => {
    expect(darkTokens.get('--portal-surface-floating-hover')).toBe('var(--portal-raw-ink-7)')
    expect(lightTokens.get('--portal-surface-floating-hover')).toBe('var(--portal-raw-ink-7)')
    expect(rawTokens.get('--portal-raw-ink-7')).toBe(
      'color-mix(in srgb, var(--ui-base) 7%, transparent)'
    )
    // The token sits on the raised surface both modes read for menus and popovers.
    expect(darkTokens.get('--portal-surface-floating')).toBe('var(--portal-raw-floating-dark)')
    expect(lightTokens.get('--portal-surface-floating')).toBe('var(--portal-surface-elevated)')
  })
})
