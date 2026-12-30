// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'

import { codeRanges } from './runtime-loader'
import { staticPluginId } from './static-plugin-id'

const read = (source: string) => staticPluginId(source, codeRanges(source))

describe('staticPluginId', () => {
  it.each([
    ['an object', `export default { id: 'alpha', register() {} }`],
    [
      'a later property, after nested ones',
      `export default { panes: [{ id: 'x' }], f() { return { id: 'y' } }, id: "alpha" }`
    ],
    ['a quoted key and a comment', `export default { /* id: 'x' */ 'id': 'alpha' }`],
    ['a name', `const plugin = { id: 'alpha' }\nexport default plugin`],
    ['a bundled export', `var plugin_default = { id: "alpha" };\nexport { other, plugin_default as default };`],
    [
      'a bundled export of a named one',
      `var plugin = { id: "alpha" };\nvar plugin_default = plugin;\nexport {\n  plugin_default as default\n};`
    ],
    ['a call around it', `export default definePlugin({ id: 'alpha' })`],
    ['a constant', `const ID = 'alpha'\nexport default { name: 'n', id: ID }`],
    ['a shorthand constant', `const id = 'alpha'\nexport default { id, register() {} }`],
    ['a comment that ends the file', `export default { id: 'alpha' } // id: 'x'`]
  ])('finds the id in %s', (_what, source) => {
    expect(read(source)).toBe('alpha')
  })

  it.each([
    ['a computed id', `export default { id: make('alpha') }`],
    ['an interpolated id', 'export default { id: `a${b}` }'],
    ['an id only in a contribution', `export default { panes: [{ id: 'alpha' }] }`],
    ['no default export', `const plugin = { id: 'alpha' }`],
    ['names that go in a circle', `var a = b;\nvar b = a;\nexport default a`],
    ['a broken file', `export default {`],
    ['an empty file', ``]
  ])('answers null for %s', (_what, source) => {
    expect(read(source)).toBeNull()
  })
})
