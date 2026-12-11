import assert from 'node:assert/strict'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { test } from 'vitest'

import { directIconImports, rewriteIconBarrelImports } from './direct-icon-imports.mjs'

const desktopDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const iconCwd = fs.existsSync(path.join(desktopDir, 'node_modules/lucide-react/package.json'))
  ? desktopDir
  : path.resolve(desktopDir, '../../.build/webapp-workspace/apps/desktop')
const hasIconDeps = fs.existsSync(path.join(iconCwd, 'node_modules/lucide-react/package.json'))

test('rewriteIconBarrelImports rewrites named and aliased imports, strips comments, and preserves type imports', () => {
  const exportsByPkg = {
    '@tabler/icons-react': new Map([
      ['IconCheck', { imported: 'default', specifier: '@tabler/icons-react/dist/esm/icons/IconCheck.mjs' }],
      ['IconX', { imported: 'default', specifier: '@tabler/icons-react/dist/esm/icons/IconX.mjs' }],
    ]),
    '@icons-pack/react-simple-icons': new Map([
      ['SiGithub', { imported: 'default', specifier: '@icons-pack/react-simple-icons/icons/SiGithub.mjs' }],
      ['SiGithubHex', { imported: 'defaultColor', specifier: '@icons-pack/react-simple-icons/icons/SiGithub.mjs' }],
    ]),
  }
  const source = [
    "import type { Icon } from '@tabler/icons-react'",
    "import {",
    "  // comment inside import",
    "  IconCheck,",
    "  IconX as CloseIcon,",
    "  type IconProps,",
    "} from '@tabler/icons-react'",
    "import { SiGithub, SiGithubHex as GH_HEX } from '@icons-pack/react-simple-icons'",
  ].join('\n')

  const out = rewriteIconBarrelImports(source, pkg => exportsByPkg[pkg] ?? null)
  assert.ok(out !== null)
  assert.equal(out.split('\n').length, source.split('\n').length)
  assert.match(out, /^import type \{ Icon \} from '@tabler\/icons-react'/m)
  assert.match(out, /import IconCheck from "@tabler\/icons-react\/dist\/esm\/icons\/IconCheck\.mjs";/)
  assert.match(out, /import CloseIcon from "@tabler\/icons-react\/dist\/esm\/icons\/IconX\.mjs";/)
  assert.match(out, /import type \{ IconProps \} from "@tabler\/icons-react";/)
  assert.match(out, /import SiGithub from "@icons-pack\/react-simple-icons\/icons\/SiGithub\.mjs";/)
  assert.match(out, /import \{ defaultColor as GH_HEX \} from "@icons-pack\/react-simple-icons\/icons\/SiGithub\.mjs";/)

  // A single-line comment mentioning a barrel import stays inside the comment (no injected newlines).
  const commented = "// import { IconCheck, IconX } from '@tabler/icons-react'\nexport const ok = 1\n"
  const rewrittenComment = rewriteIconBarrelImports(commented, pkg => exportsByPkg[pkg] ?? null)
  assert.ok(rewrittenComment !== null)
  assert.equal(rewrittenComment.split('\n')[0].startsWith('// '), true)
  assert.equal(rewrittenComment.split('\n')[1], 'export const ok = 1')
})

test('rewriteIconBarrelImports leaves unknown exports and namespace imports untouched', () => {
  const exportsByPkg = {
    'lucide-react': new Map([
      ['Check', { imported: 'default', specifier: 'lucide-react/dist/esm/icons/check.js' }],
    ]),
  }
  const unknown = "import { Check, createLucideIcon } from 'lucide-react'"
  assert.equal(rewriteIconBarrelImports(unknown, pkg => exportsByPkg[pkg] ?? null), null)

  const ns = "import * as Icons from 'lucide-react'"
  assert.equal(rewriteIconBarrelImports(ns, pkg => exportsByPkg[pkg] ?? null), null)
})

test.skipIf(!hasIconDeps)('directIconImports resolves real per-icon subpaths for all three icon packages', () => {
  const plugin = directIconImports({ cwd: iconCwd })
  const req = createRequire(path.join(iconCwd, 'package.json'))
  const sample = [
    "import { IconCheck } from '@tabler/icons-react'",
    "import { SiGithub, SiGithubHex } from '@icons-pack/react-simple-icons'",
    "import { ExternalLink, Info } from 'lucide-react'",
  ].join('\n')
  const res = plugin.transform.handler(sample)
  assert.ok(res && typeof res.code === 'string')
  const specifiers = [...res.code.matchAll(/from "([^"]+)"/g)].map(m => m[1])
  assert.equal(specifiers.length, 5)
  for (const spec of specifiers) {
    assert.ok(fs.existsSync(req.resolve(spec)), `expected resolved icon file for ${spec}`)
  }
})
