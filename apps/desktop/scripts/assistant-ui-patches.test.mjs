import fs from 'node:fs'
import { createRequire } from 'node:module'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

import { tailBoundedRemend } from '@assistant-ui/react-streamdown'
import { createTapRoot, flushTapSync } from '@assistant-ui/tap'
import { useMemo, useState } from '@assistant-ui/tap/react-shim'
import { describe, expect, it } from 'vitest'

import { applyAssistantUiPatches, ASSISTANT_UI_PATCHES, assistantUiPatches, patchedFileOf } from './assistant-ui-patches.mjs'

const APP = fileURLToPath(new URL('..', import.meta.url))
const PNPM = path.resolve(APP, '../../node_modules/.pnpm')

/** Every installed copy of a package file: a nested duplicate would ship too. */
function installedCopies(name) {
  const [scope, pkg] = name.split('/')

  return fs
    .readdirSync(PNPM)
    .filter(entry => entry.startsWith(`${scope}+${pkg}@`))
    .map(entry => path.join(PNPM, entry, 'node_modules', name))
    .filter(file => fs.existsSync(file))
}

describe('assistant-ui patches', () => {
  it.each(Object.keys(ASSISTANT_UI_PATCHES))('applies to the one installed copy of %s', name => {
    const copies = installedCopies(name)

    expect(copies).toHaveLength(1)
    expect(patchedFileOf(copies[0])).toBe(name)
    expect(patchedFileOf(`${copies[0].replaceAll('/', '\\')}?v=1`)).toBe(name)

    const source = fs.readFileSync(copies[0], 'utf8')
    const { code } = assistantUiPatches().transform.handler(source, copies[0])

    expect(code).not.toBe(source)
  })

  it('leaves every other module alone and refuses source it no longer matches', () => {
    const { handler } = assistantUiPatches().transform
    const [name] = Object.keys(ASSISTANT_UI_PATCHES)

    expect(handler('x', '/a/node_modules/@assistant-ui/store/dist/index.js')).toBeNull()
    expect(() => applyAssistantUiPatches(name, 'rewritten upstream')).toThrow(/no longer matches its patch/)
  })

  it('gives descendants a new store context exactly when clientRef or emit changes', () => {
    const name = '@assistant-ui/store/dist/useAui.js'
    const code = applyAssistantUiPatches(name, fs.readFileSync(installedCopies(name)[0], 'utf8'))
    const body = /const useRootClientResource = ([\s\S]*?\n\});\n/.exec(code)[1].slice(0, -1)
    const contexts = []

    // The shipped function itself, with its context provider observed.
    const useRootClientResource = new Function(
      'useMemo',
      'useAssistantTapContextProvider',
      'useClientResource',
      `return ${body}}`
    )(
      useMemo,
      (value, fn) => {
        contexts.push(value)

        return fn()
      },
      element => element
    )

    let setProps
    const first = { element: { methods: {}, state: 0 }, emit: () => {}, clientRef: {} }

    const root = createTapRoot(() => {
      const [props, set] = useState(first)
      setProps = set

      return useRootClientResource(props)
    })

    root.subscribe(() => {})
    const update = next => flushTapSync(() => setProps(next))

    const flushed = { ...first, element: { methods: {}, state: 1 } }
    update(flushed)
    expect(root.getValue().state).toBe(1)
    expect(new Set(contexts).size).toBe(1)

    const emit = () => {}
    update({ ...flushed, emit })
    expect(contexts.at(-1)).toEqual({ clientRef: first.clientRef, emit })
    expect(new Set(contexts).size).toBe(2)

    const clientRef = {}
    update({ ...flushed, emit, clientRef })
    expect(contexts.at(-1).clientRef).toBe(clientRef)
    expect(new Set(contexts).size).toBe(3)
  })
  describe('tail repair', () => {
    // The patched function with its `remend` observed; Node loads the package itself unpatched.
    async function loadPatched() {
      const name = '@assistant-ui/react-streamdown/dist/remend.js'
      const [file] = installedCopies(name)
      const require = createRequire(fs.realpathSync(file))
      const load = async id => import(pathToFileURL(require.resolve(id)).href)
      const { htmlBlockNames, htmlRawNames } = await load('micromark-util-html-tag-name')
      const { default: remend } = await import(pathToFileURL(path.join(path.dirname(fs.realpathSync(file)), '../../../remend/dist/index.js')).href)
      const runs = []

      const body = applyAssistantUiPatches(name, fs.readFileSync(file, 'utf8'))
        .replace(/^import .*\n/gm, '')
        .replace(/^export .*\n/gm, '')

      const repair = new Function('remend', 'htmlBlockNames', 'htmlRawNames', `${body}\nreturn tailBoundedRemend`)(
        (text, options) => {
          runs.push(text)

          return remend(text, options)
        },
        htmlBlockNames,
        htmlRawNames
      )

      return { repair, runs }
    }

    const SECTION = [
      '## Heading',
      '',
      'Prose with `code`, **bold**, [a link](https://example.com), $a^2$ and about ~20 to 30~40 percent.',
      '',
      '- > 5 is a comparison',
      '- item `open',
      '',
      '```ts',
      'const x = 1 < 2 ? `a` : 3',
      '```',
      '',
      '> quoted ~~~ text',
      '> ```',
      '> quoted code',
      '',
      '$$',
      '\\int x',
      '$$',
      '<details>',
      '<summary>raw ~1~2</summary>',
      '',
      '1. > 7 and an unbalanced ` tick',
      '',
      '~~~~',
      '```',
      '~~~~',
      'trailing space ',
      '',
      ''
    ].join('\n')

    it('returns the bytes the package returns at every step of interleaved streams', async () => {
      const { repair } = await loadPatched()

      const replies = [
        SECTION.repeat(9),
        `Another reply.\n\n${SECTION.repeat(8)}`,
        `${SECTION.repeat(7)}\`\`\`py\nopen fence\n${'x = 1\n'.repeat(60)}`,
        `${'Only prose, - > 3 and ~4~5.\n\n'.repeat(100)}$$\nopen math`,
        SECTION.repeat(4).replace(/~~~~|```/g, '')
      ]

      const longest = Math.max(...replies.map(reply => reply.length))

      for (let end = 1; end < longest + 13; end += 13) {
        for (const reply of replies) {
          const text = reply.slice(0, end)

          expect(repair(text)).toBe(tailBoundedRemend(text))
        }
      }

      // An edit inside settled text, and explicit options, never see kept runs.
      const edited = replies[0].replace('about ~20', 'nearly ~99')
      expect(repair(edited)).toBe(tailBoundedRemend(edited))
      expect(repair(replies[0], { comparisonOperators: false })).toBe(
        tailBoundedRemend(replies[0], { comparisonOperators: false })
      )
    })

    it('repairs only the growing tail, not the settled runs before it', async () => {
      const { repair, runs } = await loadPatched()
      const reply = SECTION.repeat(12)
      repair(reply)
      expect(runs.length).toBeGreaterThan(12)

      // The first word settles the run before it.
      repair(`${reply}o`)

      for (const word of ['one', 'one two', 'one two three']) {
        runs.length = 0
        repair(`${reply}${word}`)
        expect(runs).toEqual([word])
      }
    })
  })
})
