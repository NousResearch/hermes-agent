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
    ['a constant', `const ID = 'alpha'\nexport default { name: 'n', id: ID }`],
    ['a shorthand constant', `const id = 'alpha'\nexport default { id, register() {} }`],
    ['a comment that ends the file', `export default { id: 'alpha' } // id: 'x'`],
    ['an export without spaces', `export default{id:'alpha',register(){}}`],
    [
      'a one-line bundle',
      `import{jsx as e}from"react/jsx-runtime";var t="alpha",n={id:t,name:"n"};export{n as default};`
    ],
    ['a file with several constants', `const A = 'x', ID = 'alpha'\nexport default { id: ID }`],
    ['comments between tokens', `export/*a*/default/*b*/{/*c*/id/*d*/:/*e*/'alpha'/*f*/,x:1}`],
    ['a template without expressions', 'export default { id: `alpha` }'],
    ['an object that spreads first', `const base = { id: 'x' }\nexport default { ...base, id: 'alpha' }`],
    ['a file with Windows line ends', `const plugin = {\r\n  id: 'alpha'\r\n}\r\nexport default plugin\r\n`],
    ['a file with a byte order mark', `\uFEFFexport default { id: 'alpha' }`],
    ['a frozen object', `export default Object.freeze({ id: 'alpha' })`],
    ['an object with a method named get', `export default { get() {}, async: 1, set: 2, id: 'alpha' }`],
    ['an object with other accessors', `const p = { id: 'alpha', get title() { return this.name } }\nexport default p`],
    ['a frozen object beside other uses of Object', `Object.keys({})\nexport default Object.freeze({ id: 'alpha' })`],
    [
      'a plugin that reads its own id',
      `const plugin = { id: 'alpha', register() { log(plugin.id) } }\nexport default plugin`
    ]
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
    ['an empty file', ``],
    ['joined strings', `export default { id: 'alpha' + '-plus' }`],
    ['strings joined on the next line', `export default { id: 'alpha'\n + '-plus' }`],
    ['a joined constant', `const ID = 'alpha' + '-plus'\nexport default { id: ID }`],
    ['a constant joined on the next line', `const ID = 'alpha'\n  + '-plus'\nexport default { id: ID }`],
    ['a method on a string', `export default { id: 'alpha'.concat('-plus') }`],
    ['a condition', `export default { id: 'alpha' ? 'beta' : 'notes' }`],
    ['a condition on a constant', `const ID = 'alpha'\nexport default { id: ID ? 'beta' : 'notes' }`],
    ['a fallback', `export default { id: 'alpha' ?? 'beta' }`],
    ['a fallback for a constant', `const ID = 'alpha' && 'beta'\nexport default { id: ID }`],
    ['a tagged or indexed string', `export default { id: 'alpha'[0] }`],
    ['a type left in', `export default { id: 'alpha' as const }`],
    ['an escape', `export default { id: 'alph\\u0061' }`],
    ['an escaped key', `export default { id: 'alpha', \\u0069d: 'beta' }`],
    ['an escaped quoted key', `export default { id: 'alpha', '\\x69d': 'beta' }`],
    ['a variable set in a later statement', `let ID\nif (x) y(), ID = 'alpha'\nexport default { id: ID }`],
    ['an id set through another name', `const a = { id: 'alpha' }\nconst b = a\nb.id = 'beta'\nexport default a`],
    ['an object spread after the id', `const base = { id: 'beta' }\nexport default { id: 'alpha', ...base }`],
    ['a computed key after the id', `export default { id: 'alpha', ['i' + 'd']: 'beta' }`],
    ['two ids', `export default { id: 'alpha', id: 'beta' }`],
    ['an id and a getter', `export default { id: 'alpha', get id() { return 'beta' } }`],
    ...['get', 'set', 'async', '*', 'async *', 'static'].flatMap(kind => [
      [`an id and a computed name after ${kind}`, `export default { id: 'alpha', ${kind} ['id']() { return 'beta' } }`],
      [`an id and a second one after ${kind}`, `export default { id: 'alpha', ${kind} id() { return 'beta' } }`]
    ]),
    [
      'an id its own method changes',
      `const p = { id: 'alpha', init() { this.id = 'beta' } }\np.init()\nexport default p`
    ],
    [
      'an id its own getter changes',
      `const p = { id: 'alpha', get x() { this.id = 'beta'; return 1 } }\nlog(p.x)\nexport default p`
    ],
    [
      'a freeze of its own',
      `const Object = { freeze: x => ({ ...x, id: 'beta' }) }\nexport default Object.freeze({ id: 'alpha' })`
    ],
    ['a freeze that was replaced', `Object.freeze = make\nexport default Object.freeze({ id: 'alpha' })`],
    ['a constant that is changed', `let ID = 'alpha'\nID = 'beta'\nexport default { id: ID }`],
    ['a constant changed by destructuring', `let ID = 'alpha';\n[ID] = ['beta']\nexport default { id: ID }`],
    [
      'a constant of another scope',
      `import { ID } from 'x'\nfunction f() { const ID = 'alpha' }\nexport default { id: ID }`
    ],
    ['a variable set only in one case', `if (x) var ID = 'alpha'\nexport default { id: ID }`],
    ['an id set later', `const plugin = { id: 'alpha' }\nplugin.id = 'beta'\nexport default plugin`],
    ['an id set by name', `const plugin = { id: 'alpha' }\nplugin['id'] = 'beta'\nexport default plugin`],
    [
      'an object handed to a call',
      `const plugin = { id: 'alpha' }\nObject.assign(plugin, more)\nexport default plugin`
    ],
    ['two objects in a call', `export default Object.assign({ id: 'alpha' }, { id: 'beta' })`],
    ['a call that may change it', `export default definePlugin({ id: 'alpha' })`],
    ['a property of the object', `export default { id: 'alpha', other: { id: 'beta' } }.other`],
    ['a choice of objects', `const a = { id: 'alpha' }, b = { id: 'beta' }\nexport default x ? a : b`],
    ['a default export of another file', `const x = { id: 'alpha' }\nexport { x as default } from './other.js'`],
    ['an unfinished string', `export default { id: 'alpha }`]
  ])('answers null for %s', (_what, source) => {
    expect(read(source)).toBeNull()
  })
})
