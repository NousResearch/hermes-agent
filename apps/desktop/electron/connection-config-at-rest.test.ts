import fs from 'node:fs'
import path from 'node:path'

import ts from 'typescript'
import { expect, test } from 'vitest'

// connection.json holds the remote gateway token (#77486) next to its URL and SSH host/user/keyPath.
// The owner-only primitives are unit-tested in hardening.test.ts; what keeps the file owner-only is
// that main.ts routes connection.json through them. main.ts imports electron and cannot load under
// Node, so its two call sites are checked in its source, printed without comments: a commented-out
// call must not count.
const MAIN = ts
  .createPrinter({ removeComments: true })
  .printFile(
    ts.createSourceFile(
      'main.ts',
      fs.readFileSync(path.join(import.meta.dirname, 'main.ts'), 'utf8'),
      ts.ScriptTarget.Latest
    )
  )

function functionBody(name: string): string {
  const start = MAIN.indexOf(`function ${name}(`)
  expect(start, `main.ts no longer defines ${name}`).toBeGreaterThanOrEqual(0)
  const open = MAIN.indexOf('{', MAIN.indexOf(')', start))
  let depth = 0

  for (let index = open; index < MAIN.length; index += 1) {
    depth += MAIN[index] === '{' ? 1 : MAIN[index] === '}' ? -1 : 0

    if (depth === 0) {
      return MAIN.slice(open, index + 1)
    }
  }

  throw new Error(`unbalanced braces in ${name}`)
}

test('every connection.json write goes out owner-only', () => {
  expect(functionBody('writeDesktopConnectionConfig')).toMatch(
    /writeSecretFileAtomic\(\s*DESKTOP_CONNECTION_CONFIG_PATH\b/
  )
  // Any other write lands at the umask default (0644) and keeps it.
  expect(MAIN).not.toMatch(
    /\b(?:writeFileSync|writeFile|writeFileAtomic|renameSync)\(\s*DESKTOP_CONNECTION_CONFIG_PATH\b/
  )
})

test('a connection.json left group-readable is tightened on read, before it is parsed', () => {
  const read = functionBody('readDesktopConnectionConfig')
  const tighten = read.indexOf('tightenSecretFileMode(DESKTOP_CONNECTION_CONFIG_PATH)')

  expect(tighten, 'readDesktopConnectionConfig no longer tightens connection.json').toBeGreaterThanOrEqual(0)
  // A truncated file still holds the token bytes, and its parse error falls back to local mode
  // without writing back: tightening after JSON.parse would skip exactly that file, for good.
  expect(tighten).toBeLessThan(read.indexOf('JSON.parse('))
})
