import fs from 'node:fs'
import { createRequire } from 'node:module'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { expect, test } from 'vitest'

import { directIconImports, rewriteIconBarrelImports } from '../scripts/build/direct-icon-imports.mjs'

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const desktopDir = path.join(repo, 'apps/desktop')
const webDir = path.join(repo, 'web')
const hasDesktopIcons = fs.existsSync(path.join(desktopDir, 'node_modules/lucide-react/package.json'))
const hasWebIcons = fs.existsSync(path.join(webDir, 'node_modules/lucide-react/package.json'))

test('rewriteIconBarrelImports rewrites named and aliased imports, strips inline comments, preserves type imports and line count', () => {
  const exportsByPkg = {
    '@tabler/icons-react': new Map([
      ['IconCheck', { imported: 'default', specifier: '@tabler/icons-react/dist/esm/icons/IconCheck.mjs' }],
      ['IconX', { imported: 'default', specifier: '@tabler/icons-react/dist/esm/icons/IconX.mjs' }],
    ]),
    '@icons-pack/react-simple-icons': new Map([
      ['SiGithub', { imported: 'default', specifier: '@icons-pack/react-simple-icons/icons/SiGithub.mjs' }],
      ['SiGithubHex', { imported: 'defaultColor', specifier: '@icons-pack/react-simple-icons/icons/SiGithub.mjs' }],
    ]),
    'lucide-react': new Map([
      ['Check', { imported: 'default', specifier: 'lucide-react/dist/esm/icons/check.js' }],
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
    "import { Check, createLucideIcon } from 'lucide-react'",
    "export const line = 10",
  ].join('\n')

  const out = rewriteIconBarrelImports(source, pkg => exportsByPkg[pkg] ?? null)
  expect(out).not.toBeNull()
  expect(out.split('\n')).toHaveLength(source.split('\n').length)
  expect(out).toMatch(/^import type \{ Icon \} from '@tabler\/icons-react'/m)
  expect(out).toContain('import IconCheck from "@tabler/icons-react/dist/esm/icons/IconCheck.mjs";')
  expect(out).toContain('import CloseIcon from "@tabler/icons-react/dist/esm/icons/IconX.mjs";')
  expect(out).toContain('import type { IconProps } from "@tabler/icons-react";')
  expect(out).toContain('import SiGithub from "@icons-pack/react-simple-icons/icons/SiGithub.mjs";')
  expect(out).toContain('import { defaultColor as GH_HEX } from "@icons-pack/react-simple-icons/icons/SiGithub.mjs";')
  expect(out).toContain('import Check from "lucide-react/dist/esm/icons/check.js";')
  expect(out).toContain('import { createLucideIcon } from "lucide-react";')
  expect(out.split('\n')[9]).toBe('export const line = 10')
})

test('rewriteIconBarrelImports ignores commented-out imports, type-only imports, namespace imports, and all-unknown imports', () => {
  const exportsByPkg = {
    '@tabler/icons-react': new Map([
      ['IconCheck', { imported: 'default', specifier: '@tabler/icons-react/dist/esm/icons/IconCheck.mjs' }],
    ]),
    'lucide-react': new Map([
      ['Check', { imported: 'default', specifier: 'lucide-react/dist/esm/icons/check.js' }],
    ]),
  }
  const get = pkg => exportsByPkg[pkg] ?? null
  expect(rewriteIconBarrelImports("// import { IconCheck } from '@tabler/icons-react'\nexport const ok = 1\n", get)).toBeNull()
  expect(rewriteIconBarrelImports("import type { LucideProps } from 'lucide-react'", get)).toBeNull()
  expect(rewriteIconBarrelImports("import * as Icons from 'lucide-react'", get)).toBeNull()
  expect(rewriteIconBarrelImports("import { UnknownThing } from 'lucide-react'", get)).toBeNull()
})

test.skipIf(!hasDesktopIcons)('directIconImports resolves real per-icon subpaths for all three desktop icon packages', () => {
  const plugin = directIconImports({ cwd: desktopDir })
  expect(plugin.apply).toBe('build')
  const req = createRequire(path.join(desktopDir, 'package.json'))
  const sample = [
    "import { IconCheck } from '@tabler/icons-react'",
    "import { SiGithub, SiGithubHex } from '@icons-pack/react-simple-icons'",
    "import { ExternalLink, Info } from 'lucide-react'",
  ].join('\n')
  const res = plugin.transform.handler(sample)
  expect(res && typeof res.code === 'string').toBe(true)
  const specifiers = [...res.code.matchAll(/from "([^"]+)"/g)].map(m => m[1])
  expect(specifiers).toHaveLength(5)
  for (const spec of specifiers) {
    expect(fs.existsSync(req.resolve(spec)), `expected resolved icon file for ${spec}`).toBe(true)
  }
})

test.skipIf(!hasWebIcons)('directIconImports resolves real lucide-react per-icon subpaths from web/', () => {
  const plugin = directIconImports({ cwd: webDir })
  const req = createRequire(path.join(webDir, 'package.json'))
  const sample = "import { Check, BarChart3 as ChartIcon } from 'lucide-react'"
  const res = plugin.transform.handler(sample)
  expect(res && typeof res.code === 'string').toBe(true)
  const specifiers = [...res.code.matchAll(/from "([^"]+)"/g)].map(m => m[1])
  expect(specifiers).toHaveLength(2)
  for (const spec of specifiers) {
    expect(fs.existsSync(req.resolve(spec)), `expected resolved icon file for ${spec}`).toBe(true)
  }
})
