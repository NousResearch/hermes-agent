import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { build } from 'esbuild'
import { expect, test } from 'vitest'

const desktopRoot = path.resolve(import.meta.dirname, '..')

const entryReachable = async (entryRel) => {
  const outdir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-wb-'))

  try {
    const result = await build({
      bundle: true,
      entryPoints: [path.join(desktopRoot, entryRel)],
      format: 'esm',
      metafile: true,
      outdir,
      packages: 'external',
      platform: 'browser',
      splitting: true,
      tsconfig: path.join(desktopRoot, 'tsconfig.json'),
      loader: { '.avif': 'file', '.css': 'empty', '.jpg': 'file', '.png': 'file', '.svg': 'file', '.ttf': 'file', '.webp': 'file', '.woff': 'file', '.woff2': 'file' }
    })
    const entryOut = Object.values(result.metafile.outputs).find(o => o.entryPoint)
    const inputs = Object.keys(entryOut?.inputs ?? {})
    const staticImports = (entryOut?.imports ?? []).filter(i => i.kind !== 'dynamic-import').map(i => i.path)

    return { inputs, staticImports }
  } finally {
    fs.rmSync(outdir, { recursive: true, force: true })
  }
}

// Verify transitive entry graphs (not source text) keep lazy modules off the eager path.
test('CodeEditor entry chunk does not statically pull @codemirror/*', async () => {
  const { staticImports } = await entryReachable('src/components/chat/code-editor.tsx')
  expect(staticImports.some(p => p.startsWith('@codemirror/'))).toBe(false)
})

test('design-system palette row does not statically pull design-system-copy.ts', async () => {
  const { inputs } = await entryReachable('src/app/redesign/design-system/palette.ts')
  expect(inputs.some(p => p.endsWith('design-system-copy.ts'))).toBe(false)
})

test('PreviewTilePane wrapper does not statically pull right-rail/preview', async () => {
  const { inputs } = await entryReachable('src/app/chat/preview-tile.tsx')
  expect(inputs.some(p => p.includes('right-rail/preview'))).toBe(false)
})
