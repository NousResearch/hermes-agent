import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { brotliDecompressSync, gunzipSync } from 'node:zlib'
import { afterEach, beforeEach, expect, test } from 'vitest'
import { precompress } from '../scripts/build/frontend-common.mjs'

let product
beforeEach(() => {
  product = mkdtempSync(join(tmpdir(), 'precompress-'))
})
afterEach(() => {
  rmSync(product, { recursive: true, force: true })
})

test('compressible assets get exact Brotli and gzip copies; nothing else does', async () => {
  const code = 'export const answer = 42\n'.repeat(400)
  mkdirSync(join(product, 'assets/nested'), { recursive: true })
  for (const name of ['assets/app.js', 'assets/nested/theme.css']) writeFileSync(join(product, name), code)
  // The entry page is rewritten per request; a picture is dense already; a stub gains nothing.
  for (const name of ['index.html', 'assets/art.avif']) writeFileSync(join(product, name), code)
  writeFileSync(join(product, 'assets/stub.js'), 'x')

  await precompress(product)

  const copies = readdirSync(product, { recursive: true }).map(name => name.replaceAll('\\', '/')).filter(name => /\.(br|gz)$/.test(name))
  expect(copies.sort()).toEqual([
    'assets/app.js.br', 'assets/app.js.gz', 'assets/nested/theme.css.br', 'assets/nested/theme.css.gz',
  ])
  expect(brotliDecompressSync(readFileSync(join(product, 'assets/app.js.br'))).toString()).toBe(code)
  expect(gunzipSync(readFileSync(join(product, 'assets/app.js.gz'))).toString()).toBe(code)
})
