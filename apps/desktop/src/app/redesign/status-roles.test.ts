import { readdirSync, readFileSync, statSync } from 'node:fs'
import { dirname, join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

import { parseCssBlocks } from '@/lib/design-tokens'

// The ds- status utilities (HADESK-188) live in tokens/tailwind.css and are worn by shared
// components, so they must resolve in both shells and both modes. Vitest hands CSS imports over
// empty, so the cascade is rebuilt here from the shipped files' text.
const SRC = join(dirname(fileURLToPath(import.meta.url)), '../..')
const read = (rel: string) => readFileSync(join(SRC, rel), 'utf8')

const TOKEN_FILES = ['raw', 'color', 'type', 'space', 'shape', 'motion', 'layers', 'bridge', 'sidebar', 'tailwind']
const SHEETS = [read('styles.css'), ...TOKEN_FILES.map(stem => read(`app/redesign/tokens/${stem}.css`))]

interface Rule {
  prelude: string
  decls: { prop: string; value: string }[]
}

type Block = ReturnType<typeof parseCssBlocks>

function rules(block: Block, out: Rule[] = []): Rule[] {
  for (const child of block.children) {
    out.push({ prelude: child.prelude, decls: child.decls })
    rules(child, out)
  }

  return out
}

const ALL_RULES = SHEETS.flatMap(css => rules(parseCssBlocks(css)))

type Shell = 'classic' | 'portal'
type Mode = 'light' | 'dark'

// The root-level selectors that hold for a shell and mode, lowest specificity first (a later one
// wins). `@theme inline` is where Tailwind's `--color-*` utilities are declared.
function appliesTo(shell: Shell, mode: Mode): string[] {
  const portal = "[data-shell='portal']"

  return [
    '@theme inline',
    ':root',
    ...(mode === 'dark' ? [':root.dark'] : []),
    ...(shell === 'portal'
      ? [
          `:root${portal}`,
          ...(mode === 'dark' ? [`:root.dark${portal}`] : [`:root${portal}:not(.dark)`]),
          `:root${portal} body`
        ]
      : [])
  ]
}

function environment(shell: Shell, mode: Mode): Map<string, string> {
  const env = new Map<string, string>()

  for (const selector of appliesTo(shell, mode)) {
    for (const rule of ALL_RULES.filter(r => r.prelude === selector)) {
      for (const decl of rule.decls) {
        if (decl.prop.startsWith('--')) {
          env.set(decl.prop, decl.value)
        }
      }
    }
  }

  return env
}

/** Expands every `var(--x, fallback)` the way the browser does; `chain` records each property read. */
function resolve(value: string, env: Map<string, string>, chain: string[], depth = 0): string {
  if (depth > 40) {
    throw new Error(`var() cycle resolving ${chain.join(' → ')}`)
  }

  const start = value.indexOf('var(')

  if (start < 0) {
    return value
  }

  let level = 0
  let end = start + 4

  for (; end < value.length; end += 1) {
    if (value[end] === '(') {
      level += 1
    } else if (value[end] === ')') {
      if (level === 0) {
        break
      }

      level -= 1
    }
  }

  const inner = value.slice(start + 4, end)
  const comma = inner.indexOf(',')
  const name = (comma < 0 ? inner : inner.slice(0, comma)).trim()
  const fallback = comma < 0 ? undefined : inner.slice(comma + 1).trim()
  const own = env.get(name)
  let replacement: string

  if (own !== undefined) {
    chain.push(name)
    replacement = resolve(own, env, chain, depth + 1)
  } else if (fallback !== undefined) {
    replacement = resolve(fallback, env, chain, depth + 1)
  } else {
    throw new Error(`${name} is undefined and has no fallback`)
  }

  return resolve(value.slice(0, start) + replacement + value.slice(end + 1), env, chain, depth + 1)
}

function luminance(hex: string): number {
  const full = hex.length === 4 ? `#${[...hex.slice(1)].map(c => c + c).join('')}` : hex
  const [r, g, b] = [1, 3, 5].map(i => parseInt(full.slice(i, i + 2), 16) / 255)
  const lin = (c: number) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4)

  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
}

function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x)

  return (hi + 0.05) / (lo + 0.05)
}

const ROLES = {
  success: { portal: '--portal-status-online', classic: '--ui-green' },
  warning: { portal: '--portal-status-attention', classic: '--ui-status-warning' },
  danger: { portal: '--portal-text-danger', classic: '--dt-destructive' }
} as const

const CASES = (['classic', 'portal'] as const).flatMap(shell =>
  (['light', 'dark'] as const).flatMap(mode =>
    (Object.keys(ROLES) as (keyof typeof ROLES)[]).map(role => ({ mode, role, shell }))
  )
)

// Classic's card seeds (#fcfcfc light, #161618 dark) stand in for the surface the ink sits on.
const SURFACE: Record<Mode, string> = { dark: '#161618', light: '#fcfcfc' }

describe('ds- status utilities', () => {
  it.each(CASES)('ds-$role resolves to its $shell role in $mode', ({ mode, role, shell }) => {
    const env = environment(shell, mode)
    const chain: string[] = []
    const value = resolve(`var(--color-ds-${role})`, env, chain)

    expect(value).not.toMatch(/var\(/)
    expect(chain).toContain(ROLES[role][shell])

    if (shell === 'classic') {
      // No portal token exists outside the redesign; the classic fallback must carry it alone.
      expect(chain.filter(name => name.startsWith('--portal-'))).toEqual([])
    }

    const hex = value.match(/^#[0-9a-f]{3,8}$/i)?.[0]

    if (hex) {
      // Status inks colour icons and short labels: at least the 3:1 non-text floor on the card.
      expect(contrast(hex, SURFACE[mode])).toBeGreaterThanOrEqual(3)
    }
  })

  it.each(['classic', 'portal'] as const)('each status role differs between light and dark in %s', shell => {
    for (const role of Object.keys(ROLES) as (keyof typeof ROLES)[]) {
      const light = resolve(`var(--color-ds-${role})`, environment(shell, 'light'), [])
      const dark = resolve(`var(--color-ds-${role})`, environment(shell, 'dark'), [])

      // Classic's danger is the skin's --dt-destructive (written per mode by themes/context.tsx); the
      // stylesheet default is one value, so only success and warning are checked here.
      if (!(shell === 'classic' && role === 'danger')) {
        expect({ role, value: dark }).not.toEqual({ role, value: light })
      }
    }
  })
})

// Raw Tailwind status palette utilities (`text-emerald-600`, `dark:bg-amber-500/15`, …) bypass the
// status roles. The ones left are deliberate non-status colour, each listed with its reason; a new
// one should use `ds-success` / `ds-warning` / `ds-danger` instead.
const RAW_STATUS_PALETTE =
  /(?<![\w-])(?:[\w[\]&>:-]*:)?-?(?:text|bg|border(?:-[trblxy])?|ring|ring-offset|fill|stroke|outline|decoration|from|to|via|divide|shadow|accent|caret)-(?:emerald|green|lime|amber|yellow|orange|red|rose)-\d{2,3}(?:\/\d+)?(?![\w-])/g

const DELIBERATE: Record<string, { count: number; why: string }> = {
  'app/chat/right-rail/preview-file.tsx': { count: 4, why: 'line-selection highlight, not a status' },
  'app/command-center/index.tsx': { count: 2, why: 'the token chart’s output series' },
  'app/right-sidebar/review/file-tree.tsx': { count: 1, why: 'git “modified” glyph beside the diff palette' },
  'components/assistant-ui/thread/message-reactions.tsx': { count: 7, why: 'emoji picker cell tints' },
  'components/assistant-ui/tool/fallback.tsx': { count: 4, why: 'diff +/− line counts' },
  'components/provider-status-chip.tsx': { count: 4, why: 'warning on the theme-inverted tooltip bubble' },
  'components/ui/badge.tsx': { count: 6, why: 'owned by HADESK-181' },
  'lib/ansi.ts': { count: 12, why: 'ANSI terminal colours' },
  'plugins/hermes-bots/screen-hero.tsx': { count: 3, why: 'live dot on the always-black caption scrim' },
  'plugins/hermes-bots/screen-pane.tsx': { count: 5, why: 'banners and hold ring over the always-black remote screen' }
}

function sourceFiles(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name)

    if (statSync(path).isDirectory()) {
      sourceFiles(path, out)
    } else if (/\.tsx?$/.test(name) && !/\.test\.tsx?$/.test(name)) {
      out.push(path)
    }
  }

  return out
}

describe('raw status palette utilities', () => {
  it('appear only where the colour is deliberately not a status', () => {
    const found: Record<string, number> = {}

    for (const path of sourceFiles(SRC)) {
      const count = readFileSync(path, 'utf8').match(RAW_STATUS_PALETTE)?.length ?? 0

      if (count) {
        found[relative(SRC, path)] = count
      }
    }

    expect(found).toEqual(Object.fromEntries(Object.entries(DELIBERATE).map(([file, { count }]) => [file, count])))
  })
})
