import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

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
})
