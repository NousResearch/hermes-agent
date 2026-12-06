import { readdirSync, readFileSync, statSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

// The Portal design system's composition guard (HADESK-446).
//
// `scripts/check_desktop_design_tokens.py` judges design VALUES (a raw colour, a literal radius, an
// undefined token). It cannot see a composition defect, because every value involved is legal on its
// own: a `border-radius: 0` on a card's child, a field whose stroke is stripped, a row that pads
// itself off the card's text edge. Those are the defects the three screenshots on Providers & Keys
// showed, and this file is their structural guard — it runs in the JS/TS CI job beside the token
// guard, so a Portal surface cannot regress into an inset sharp-cornered box, a ghost field or a
// row that floats off the card edge without a test going red.

const SRC = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
// Stylesheets whose rules only redesign markup can match (`scripts/check_desktop_design_tokens.py`
// `_REDESIGN_ONLY`): their classes and hooks are emitted only on the redesign's branch of the TSX, so
// every rule in them is judged, with or without a `data-shell='portal'` gate. Without this list the
// legs the screenshots came from — global-overviews.css above all — were never actually checked.
const REDESIGN_ONLY = [
  /^app\/redesign\/[^/]+\.css$/,
  /^app\/redesign\/design-system\/[^/]+\.css$/,
  /^app\/chat\/sidebar\/portal\/[^/]+\.css$/,
  /^components\/assistant-ui\/thread\/redesign\.css$/,
  /^app\/agent-settings\/[^/]+\.css$/,
  /^app\/settings\/(global-overviews|appearance-overview|portal-safety-fields|agent-config-fields)\.css$/,
  /^app\/routines\/[^/]+\.css$/,
  /^app\/overlays\/panel\.css$/,
  /^app\/(library\/library|messaging\/messaging|session-import\/session-import|page-search-shell)\.css$/,
  /^app\/capabilities\/ui\/(capability-search|page)\.css$/,
  /^app\/discovery\/discovery\.css$/,
  /^app\/chat\/(stage|items\/chat-items)\.css$/,
  /^components\/(onboarding\/surface|ui\/pixel-icon)\.css$/
]
const TOKENS = path.join('app', 'redesign', 'tokens')
const FIELD_CONTRACT_FILE = 'app/redesign/portal-controls.css'
// The files that AUTHOR the card and control geometry; their spacing is the contract's own.
const CONTRACT_FILES = new Set([FIELD_CONTRACT_FILE, 'app/redesign/page-section.css'])

// One borderless rounded surface per card. A child of one of these may only lose its radius as a
// full-bleed band (the card clips it to its own corners) or as a borderless, surface-less row.
const CARD_FAMILY = [
  'portal-card',
  'global-settings-card',
  'agent-settings-card',
  'global-settings-disclosure',
  'provider-keys-card',
  'credential-keys-card',
  'portal-provider-list',
  'agent-capability-rows'
]
const CARD_ALT = CARD_FAMILY.join('|')
const CARD_CHILD = new RegExp(String.raw`\.(?:${CARD_ALT})\b[^{}]*>`)
const SECTION_HEAD = /\.(?:portal-section-head|global-settings-section-head|global-settings-disclosure-title)\b/
const FULL_BLEED = /calc\(\s*-1\s*\*\s*var\(\s*--portal-settings-inset\s*\)\s*\)/
// A field the contract owns, by its own identity selector. `input` nested under a wrapper that
// draws the chrome (`.conn-search input`) is that wrapper's field, not a second contract subject.
const FIELD_SLOT = /\[data-slot=['"](?:input|input-group|textarea)['"]\]/
const UTILITY_SNIFF = /\[class[~*]=['"](?:border|rounded|bg-)/
const CONTROL_RADII = ['--portal-radius-control', '--portal-radius-chip']
// A property that draws a box's stroke. Never a radius: `border-radius` is shape, not stroke.
const STROKE_PROPS = /^border(?:-(?:width|style|color|top|right|bottom|left|inline|block))*$/
const BARE_OPT_OUT = /\[data-field=['"]bare['"]\]/
const SPACING_PROPS = ['margin', 'padding', 'gap']
const ZERO = /^0(?:px|rem|em|%)?$/
const LENGTH = /(?<![\w.#-])-?\d*\.?\d+(px|rem|em)\b/

interface Rule {
  file: string
  line: number
  selector: string
  /** Carries the same `/* token-exempt: <why> *\/` marker the Python guard honours. */
  exempt: boolean
  decls: { line: number; prop: string; value: string }[]
}

const EXEMPT = '\u0000token-exempt\u0000'

function cssFiles(dir: string): string[] {
  const out: string[] = []
  for (const entry of readdirSync(dir)) {
    if (entry === 'node_modules') {
      continue
    }
    const full = path.join(dir, entry)
    if (statSync(full).isDirectory()) {
      out.push(...cssFiles(full))
    } else if (entry.endsWith('.css')) {
      out.push(full)
    }
  }
  return out
}

function rel(file: string): string {
  return path.relative(SRC, file).split(path.sep).join('/')
}

/** Rules with their declarations, comments stripped. Enough for the invariants below. */
function parse(file: string, text: string): Rule[] {
  const rules: Rule[] = []
  // A `token-exempt` comment becomes a sentinel so its rule can be recognised (a plain strip would
  // lose it); every other comment is blanked, keeping line numbers.
  const source = text.replace(/\/\*[\s\S]*?\*\//g, match =>
    match.includes('token-exempt') ? EXEMPT : match.replace(/[^\n]/g, ' ')
  )
  const re = /([^{}]+)\{([^{}]*)\}/g
  let match: RegExpExecArray | null
  while ((match = re.exec(source)) !== null) {
    const raw = match[1]
    const at = raw.indexOf(EXEMPT)
    const exempt = at >= 0 && raw.slice(0, at).trim() === ''
    const selector = raw.replace(EXEMPT, '').replace(/\s+/g, ' ').trim()
    if (!selector || selector.startsWith('@')) {
      continue
    }
    const line = source.slice(0, match.index).split('\n').length
    const decls = match[2]
      .split(';')
      .map(part => part.trim())
      .filter(Boolean)
      .map(part => {
        const at = part.indexOf(':')
        return { line, prop: part.slice(0, at).trim().toLowerCase(), value: part.slice(at + 1).trim() }
      })
    rules.push({ decls, exempt, file, line, selector })
  }
  return rules
}

function portalRules(): Rule[] {
  return cssFiles(SRC)
    .filter(file => !rel(file).startsWith(TOKENS))
    .flatMap(file => {
      const name = rel(file)
      const whole = REDESIGN_ONLY.some(rx => rx.test(name))
      const text = readFileSync(file, 'utf8')
      const gated = /data-shell=['"]?portal/.test(text)
      if (!whole && !gated) {
        return []
      }
      return parse(file, text)
        .filter(rule => !rule.exempt)
        .filter(rule => whole || /data-shell=['"]?portal/.test(rule.selector))
    })
}

function has(rule: Rule, predicate: (prop: string, value: string) => boolean): boolean {
  return rule.decls.some(decl => predicate(decl.prop, decl.value))
}

const isZero = (value: string) => ZERO.test(value.trim())

const isStroke = (prop: string) => STROKE_PROPS.test(prop)

/** The rule genuinely stops drawing a surface: the stroke AND the fill both go. Removing only one
 *  still leaves a box, so a flat corner on it is still a flat box inside a round card. */
function surfaceRemoved(rule: Rule): boolean {
  const strokeGone = rule.decls.some(d => isStroke(d.prop) && isZero(d.value.split(' ')[0]))
  const fillGone = rule.decls.some(
    d => (d.prop === 'background' || d.prop === 'background-color') && ['none', 'transparent', '0 0'].includes(d.value.trim().toLowerCase())
  )
  return strokeGone && fillGone
}

/** A partial radius: at least one corner is square and at least one is not. */
function isFlat(value: string): boolean {
  const corners = value.split('/')[0].split(' ').filter(Boolean)
  if (corners.length < 2) {
    return false
  }
  const flat = corners.map(isZero)
  return flat.some(Boolean) && !flat.every(Boolean)
}

/** The rule IS the explicit bare opt-out. A selector that merely excludes bare
 *  (`[data-slot='input']:not([data-field='bare'])`) is still a rule stripping the contract's field. */
function optsOutOfChrome(selector: string): boolean {
  for (const match of selector.matchAll(new RegExp(BARE_OPT_OUT, 'g'))) {
    if (!selector.slice(0, match.index).trimEnd().endsWith(':not(')) {
      return true
    }
  }
  return false
}

const describeRule = (rule: Rule) => `${rel(rule.file)}:${rule.line}  ${rule.selector.slice(0, 110)}`

describe('Portal design system — card and field composition', () => {
  const rules = portalRules()

  it('finds the Portal CSS it is meant to guard', () => {
    expect(rules.length).toBeGreaterThan(400)
    expect(rules.some(rule => rule.selector.includes('.portal-card'))).toBe(true)
    expect(rules.some(rule => rule.selector.includes("[data-slot='input']"))).toBe(true)
  })

  it('never draws a flat-cornered box inside a rounded card', () => {
    const offenders = rules
      .filter(rule => CARD_CHILD.test(rule.selector))
      .filter(rule => !has(rule, (_prop, value) => FULL_BLEED.test(value)))
      .filter(rule => !surfaceRemoved(rule))
      .filter(rule => has(rule, (prop, value) => /^border(-[a-z]+)*-radius$/.test(prop) && isZero(value)))
      .map(describeRule)
    expect(offenders, 'use a full-bleed band or declare the row borderless/transparent').toEqual([])
  })

  it('never squares a corner of a box inside a rounded card', () => {
    const offenders = rules
      .filter(rule => CARD_CHILD.test(rule.selector))
      .filter(rule => !has(rule, (_prop, value) => FULL_BLEED.test(value)))
      .filter(rule => has(rule, (prop, value) => /^border(-[a-z]+)*-radius$/.test(prop) && isFlat(value)))
      .map(describeRule)
    expect(offenders, 'a row either bleeds or keeps the card’s radius').toEqual([])
  })

  it('never draws an inset filled, rounded surface inside a card', () => {
    const offenders = rules
      .filter(rule => CARD_CHILD.test(rule.selector))
      .filter(rule => !has(rule, (_prop, value) => FULL_BLEED.test(value)))
      .filter(rule =>
        has(
          rule,
          (prop, value) =>
            /^border(-[a-z]+)*-radius$/.test(prop) && value.startsWith('var(') && !value.split(' ').every(part => isZero(part))
        )
      )
      .filter(rule =>
        has(
          rule,
          (prop, value) =>
            (prop.startsWith('background') && !['none', 'transparent', '0 0'].includes(value.trim().toLowerCase())) ||
            (prop.startsWith('border') && (prop === 'border' || prop.endsWith('width')) && !isZero(value.split(' ')[0])) ||
            (prop === 'box-shadow' && value !== 'none')
        )
      )
      .map(describeRule)
    expect(offenders, 'a card holds one surface; a row bleeds instead of drawing its own box').toEqual([])
  })

  it('never sniffs a Tailwind utility class to decide a field’s chrome', () => {
    const offenders = rules.filter(rule => UTILITY_SNIFF.test(rule.selector))
    expect(offenders.map(describeRule), 'opt out of the field chrome with [data-field="bare"]').toEqual([])
  })

  it('defines every field’s radius from the control step, in the one contract file', () => {
    const offenders = rules
      .filter(rule => FIELD_SLOT.test(rule.selector))
      .flatMap(rule =>
        rule.decls
          .filter(decl => /^border(-[a-z]+)*-radius$/.test(decl.prop) && decl.value.includes('var('))
          .filter(decl => !CONTROL_RADII.some(token => decl.value.includes(token)))
          .map(decl => `${describeRule(rule)}  ${decl.prop}: ${decl.value}`)
      )
    expect(offenders, 'a field takes --portal-radius-control (or --portal-radius-chip)').toEqual([])
  })

  it('never strips a field’s stroke or fill outside the explicit bare opt-out', () => {
    const offenders = rules
      .filter(rule => FIELD_SLOT.test(rule.selector) && !optsOutOfChrome(rule.selector))
      .flatMap(rule =>
        rule.decls
          .filter(decl => {
            if (isStroke(decl.prop)) {
              return isZero(decl.value.split(' ')[0])
            }
            return (
              (decl.prop === 'background' || decl.prop === 'background-color') &&
              ['none', 'transparent'].includes(decl.value.trim().toLowerCase())
            )
          })
          .map(decl => `${describeRule(rule)}  ${decl.prop}: ${decl.value}`)
      )
    expect(offenders, 'a field reads the contract; [data-field="bare"] is the one opt-out').toEqual([])
  })

  it('keeps a card row’s inline padding symmetric', () => {
    const offenders = rules
      .filter(rule => CARD_CHILD.test(rule.selector) || SECTION_HEAD.test(rule.selector))
      .flatMap(rule =>
        rule.decls
          .filter(decl => decl.prop === 'padding-inline')
          .filter(decl => {
            const parts = decl.value.split(' ').filter(Boolean)
            return parts.length === 2 && isZero(parts[0]) !== isZero(parts[1])
          })
          .map(decl => `${describeRule(rule)}  padding-inline: ${decl.value}`)
      )
    expect(offenders, 'a row hugs one card edge and floats off the other').toEqual([])
  })

  it('states a card’s and a section head’s spacing as tokens, not literals', () => {
    const offenders = rules
      .filter(rule => !CONTRACT_FILES.has(rel(rule.file)))
      .filter(rule => CARD_CHILD.test(rule.selector) || SECTION_HEAD.test(rule.selector))
      .flatMap(rule =>
        rule.decls
          .filter(decl => SPACING_PROPS.some(prop => decl.prop.startsWith(prop)))
          .filter(decl => LENGTH.test(decl.value.replace(/var\([^)]*\)/g, '')))
          .map(decl => `${describeRule(rule)}  ${decl.prop}: ${decl.value}`)
      )
    expect(offenders, 'a card’s rhythm and its header-to-first-child gap come from tokens').toEqual([])
  })

  it('keeps the field contract in one place', () => {
    const declaring = new Set(
      rules
        .filter(rule => FIELD_SLOT.test(rule.selector))
        .filter(rule =>
          has(rule, (prop, value) => /^border(-[a-z]+)*-radius$/.test(prop) && value.includes('--portal-radius-control'))
        )
        .map(rule => rel(rule.file))
    )
    expect([...declaring].sort()).toEqual([FIELD_CONTRACT_FILE])
  })

  it('derives every Portal radius from a shape token', () => {
    const offenders = rules
      .flatMap(rule =>
        rule.decls
          .filter(decl => /^border(-[a-z]+)*-radius$/.test(decl.prop))
          .filter(decl => LENGTH.test(decl.value.replace(/var\([^)]*\)/g, '')))
          .map(decl => `${describeRule(rule)}  ${decl.prop}: ${decl.value}`)
      )
      .filter(entry => !entry.includes('agent-sheet'))
    expect(offenders, 'read --portal-radius-* from tokens/shape.css').toEqual([])
  })
})
