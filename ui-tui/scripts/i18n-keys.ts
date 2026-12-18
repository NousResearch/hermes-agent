#!/usr/bin/env -S pnpm exec tsx
// Emit <repo>/locales/_keys.tui.json: the sorted flat key list of the bundled
// TUI English catalog, and <repo>/locales/_placeholders.tui.json: its
// function-valued keys and `{name}`-carrying strings (`placeholderIndex`).
// `hermes plugins validate` checks a pack's `<lang>.tui.yaml` keys against the
// first; community language data is filtered against both before it is
// cached. Both are committed. Run directly: `pnpm run i18n:keys` (add
// `--check` to verify only).

import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { en } from '../src/i18n/en.js'
import { flattenKeys, placeholderIndex } from '../src/i18n/keys.js'

const here = dirname(fileURLToPath(import.meta.url))
const keys = flattenKeys(en)
const { named, positional } = placeholderIndex(en)

const placeholders = {
  surface: 'tui',
  positional: [...positional].sort(),
  named: Object.fromEntries(
    Object.keys(named)
      .sort()
      .map(key => [key, named[key]])
  )
}

const files: [string, string][] = [
  [resolve(here, '../../locales/_keys.tui.json'), JSON.stringify(keys, null, 2) + '\n'],
  [resolve(here, '../../locales/_placeholders.tui.json'), JSON.stringify(placeholders, null, 2) + '\n']
]

for (const [target, body] of files) {
  if (process.argv.includes('--check')) {
    let current = ''

    try {
      current = readFileSync(target, 'utf8')
    } catch {
      current = ''
    }

    if (current !== body) {
      console.error(`${target} is stale — run \`pnpm run i18n:keys\` in ui-tui/`)
      process.exit(1)
    }

    console.log(`${target} is fresh`)
  } else {
    writeFileSync(target, body)
    console.log(`wrote ${target}`)
  }
}
