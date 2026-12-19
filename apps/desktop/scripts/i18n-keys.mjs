#!/usr/bin/env node
// Emit the Desktop catalog's key set for language-pack validation.
//
// `hermes plugins validate` checks a pack's `<lang>.desktop.yaml` keys against
// `locales/_keys.desktop.json` (repo root, committed). This script derives that
// file from `src/i18n/en.ts` plus the redesigned shell's copy modules (under
// `redesign.<namespace>.*`, from `src/i18n/redesign-copy-keys.ts`) — every
// leaf's dotted path, sorted; function-valued entries are keys too (a pack
// overrides them with a positional `{0}`/`{1}` string). Beside it,
// `locales/_placeholders.desktop.json` lists the function-valued keys and the
// string keys whose English text carries `{name}` tokens (`placeholderIndex`).
// Community language data is filtered against both before it is cached. Run via
// `pnpm run i18n:keys` and commit the result (`--check` verifies);
// the build never writes it — a dirty checkout would break `hermes update`.
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'
import { isMain, repoRoot, workspaceTool } from '../../../scripts/build/frontend-common.mjs'

export const SURFACE = 'desktop'

/** Sorted dotted leaf paths. Mirrors `flattenMessageKeys` in apps/shared. */
export function flattenKeys(tree, prefix = '') {
  const isRecord = value => typeof value === 'object' && value !== null && !Array.isArray(value)
  if (!isRecord(tree)) return prefix ? [prefix] : []
  const keys = []
  for (const [key, value] of Object.entries(tree)) {
    const path = prefix ? `${prefix}.${key}` : key
    if (isRecord(value)) keys.push(...flattenKeys(value, path))
    else keys.push(path)
  }
  return keys.sort()
}

export function renderKeysFile(keys) {
  return `${JSON.stringify({ surface: SURFACE, keys }, null, 2)}\n`
}

const BRACE_TOKEN = /\{([A-Za-z0-9_]+)\}/g

/** What a pack string may interpolate per key. `positional`: function leaves,
 *  whose override is filled with positional `{0}`/`{1}` call arguments (the
 *  arity lives in the call site's type, not the value, so it is not bounded
 *  here). `named`: string leaves whose English text carries `{name}` tokens a
 *  call site replaces; any other string leaf renders a `{token}` verbatim.
 *  Mirrors `placeholderIndex` in ui-tui/src/i18n/keys.ts. */
export function placeholderIndex(tree, prefix = '', index = { positional: [], named: {} }) {
  for (const [key, value] of Object.entries(tree)) {
    const path = prefix ? `${prefix}.${key}` : key
    if (typeof value === 'object' && value !== null && !Array.isArray(value)) {
      placeholderIndex(value, path, index)
    } else if (typeof value === 'function') {
      index.positional.push(path)
    } else if (typeof value === 'string') {
      const names = [...new Set(Array.from(value.matchAll(BRACE_TOKEN), match => match[1]))].sort()
      if (names.length) index.named[path] = names
    }
  }
  return index
}

export function renderPlaceholdersFile({ positional, named }) {
  const sortedNamed = Object.fromEntries(Object.keys(named).sort().map(key => [key, named[key]]))
  return `${JSON.stringify({ surface: SURFACE, positional: [...positional].sort(), named: sortedNamed }, null, 2)}\n`
}

/** Bundle one i18n entry (it imports app modules through the `@/` alias) into
 *  one ESM file the emitter can import in plain Node. */
async function loadI18nModule(source, entry) {
  const app = join(source, 'apps/desktop')
  const { build } = await import(pathToFileURL(workspaceTool(source, 'apps/desktop', 'esbuild')).href)
  const outdir = join(app, 'build/i18n-keys')
  mkdirSync(outdir, { recursive: true })
  const outfile = join(outdir, `${entry.replace(/\.ts$/, '')}-${process.pid}.mjs`)
  const shared = join(source, 'apps/shared')
  const { exports: sharedExports } = JSON.parse(readFileSync(join(shared, 'package.json'), 'utf8'))
  const alias = {
    // Every `@hermes/shared/<x>` subpath the package exports: the redesign's copy modules reach
    // deeper into the app than en.ts does.
    ...Object.fromEntries(
      Object.entries(sharedExports)
        .filter(([subpath]) => subpath !== '.')
        .map(([subpath, file]) => [`@hermes/shared/${subpath.slice(2)}`, join(shared, file)])
    ),
    '@hermes/shared/translucency': join(shared, 'src/translucency.ts'),
    '@hermes/shared': join(shared, 'src/index.ts'),
    '@': join(app, 'src')
  }

  await build({
    entryPoints: [join(app, 'src/i18n', entry)],
    bundle: true,
    format: 'esm',
    platform: 'node',
    target: 'node22',
    jsx: 'automatic',
    alias,
    // Stylesheets and assets some transitive app modules import are irrelevant
    // to the catalog's shape.
    loader: { '.css': 'empty', '.svg': 'empty', '.png': 'empty', '.woff2': 'empty' },
    logLevel: 'silent',
    outfile
  })
  try {
    return await import(pathToFileURL(outfile).href)
  } finally {
    rmSync(outfile, { force: true })
  }
}

/** Write (or with `check`, verify) the key list at `out` and the placeholder map
 *  beside it, `_placeholders.desktop.json`. Returns `out`. */
export async function emitDesktopKeys({ source = repoRoot, out, check = false } = {}) {
  source = resolve(source)
  out = resolve(out ?? join(source, 'locales', `_keys.${SURFACE}.json`))
  const { en } = await loadI18nModule(source, 'en.ts')
  const { redesignCopyEnglish } = await loadI18nModule(source, 'redesign-copy-keys.ts')
  const { enRedesign } = await loadI18nModule(source, 'redesign/en.ts')
  const tree = { ...en, redesign: { ...redesignCopyEnglish(), catalog: enRedesign } }
  const files = [
    [out, renderKeysFile(flattenKeys(tree))],
    [join(dirname(out), `_placeholders.${SURFACE}.json`), renderPlaceholdersFile(placeholderIndex(tree))]
  ]
  for (const [file, rendered] of files) {
    if (check) {
      let current = ''
      try {
        current = readFileSync(file, 'utf8')
      } catch {
        // A missing file is drift too.
      }
      if (current !== rendered) {
        throw new Error(`${file} is out of date with src/i18n/en.ts or the redesign copy modules — run \`pnpm run i18n:keys\` in apps/desktop and commit it`)
      }
    } else {
      mkdirSync(dirname(file), { recursive: true })
      writeFileSync(file, rendered)
    }
  }
  return out
}

if (isMain(import.meta.url)) {
  const { values } = parseArgs({
    options: { source: { type: 'string' }, out: { type: 'string' }, check: { type: 'boolean', default: false } }
  })
  const out = await emitDesktopKeys(values)
  console.log(`${values.check ? 'verified' : 'wrote'} ${out}`)
}
