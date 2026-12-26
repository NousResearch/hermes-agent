"""For the forms the reader documents, the Desktop id read from ``plugin.js`` source is the one the app would see
after importing the file; for what it recognises as outside them it says why it cannot tell."""

import pytest
from hypothesis import example, given, strategies as st

from hermes_cli.plugin_naming import Unresolved, desktop_id, read_desktop_id

# The body documented plugins carry: contribution ids that must never be mistaken for the plugin id.
REGISTER = """
  register(ctx) {
    ctx.register({ id: 'pane', area: 'panes', render: () => jsx(Pane, {}) })
    ctx.register({ id: `chip-${n}`, area: 'statusBar.right' })
  }
"""

LITERAL = {
    "documented object literal": (
        "import { host } from '@hermes/plugin-sdk'\n"
        "const nested = { id: 'other' }\n"
        "export default {\n  id: 'hello', // must match the folder name\n  name: 'Hello'," + REGISTER + "}\n"),
    "id after the register method": "export default {" + REGISTER + ", id: \"hello\" }",
    "quoted and bracketed keys": "export default { 'name': 'x', ['id']: 'hello' }",
    "template without expressions": "export default { id: `hello` }",
    "escaped characters": r"export default { id: 'h\x65l\u006c\u{6f}' }",
    "string constant without semicolons": (
        "const ID = 'hello'\nconst LABEL = `${ID}:x`\nexport default {\n  id: ID,\n  name: LABEL\n}\n"),
    "shorthand property": "const id = 'hello', name = 'Hello'\nexport default { id, name, register(ctx) {} }",
    "constant exported where it is declared": "export const ID = 'hello'\nexport default { id: ID }",
    "named object exported on its own line": "const plugin = {\n  id: 'hello'\n}\nexport default plugin\nfoo()\n",
    "bundler export list": "var plugin_default = { id: \"hello\" };\nexport {\n  helper,\n  plugin_default as default\n};",
    "minified alias chain": (
        "var a=1,e=\"hello\",t=e,mb={name:\"x\",id:t,register(e){let t=e;t=2;e=3}};function r(t){t=5}export{r as z,mb as default};"),
    "frozen object": "const p = Object.freeze({ id: 'hello' })\nexport default p",
    "field of a constant object": "const META = { id: 'hello', v: 1 }\nexport default { ...META, id: META.id }",
    "spread that brings the id": "const base = { id: 'hello' }\nexport default { name: 'x', ...base }",
    "spread that has no id": "const base = { name: 'x' }\nexport default { id: 'hello', ...base }",
    "id after a spread whose id refers to a missing property": (
        "const META = { v: 1 }\nexport default { id: 'a', ...{ id: META.nope }, id: 'hello' }"),
    "id after an id that refers to a missing property": (
        "const META = { v: 1 }\nexport default { id: META.nope, id: 'hello' }"),
    "export list before the declaration": "export { p as default }\nconst p = { id: 'hello' }",
    "export list before the declaration of a var": "export {p as default}; var p={id:'hello'}",
    "id after a constant that is read before its declaration": (
        "var b = { ...a, id: 'hello' }\nvar a = { id: 'x' }\nexport default b"),
    "repeated key, the last one counts": "export default { id: 'first', id: 'hello' }",
    "an export inside comments, strings and patterns": (
        "// export default { id: 'comment' }\n/* export default { id: 'block' } */\n"
        "const s = \"export default { id: 'string' }\", q = /[/'\"`{]/g, d = 4 / 2 / 1\n"
        "const t = `export default { id: 'text' } ${s ? `}${d}` : '{'}`\n"
        "if (s) /['{]/.test(t)\nconst half = (d) / 2 + \"'/\"\n"
        "export default { id: 'hello' }"),
    "another scope reuses the name": (
        "let ID = 'hello'\nconst f = ID => { ID = 'a' }\nconst g = (x, ID) => (ID = x)\n"
        "function h() { if (1) { var ID; } ID = 'b' }\nconst o = {}; o.ID = 'c'\n"
        "export default { id: ID }"),
    "several names for one object": (
        "var plugin = { id: 'hello' };\nvar plugin_default = plugin;\n"
        "export { helper, plugin, plugin_default as default };"),
    "uses that cannot change the object": (
        "const plugin = { id: 'hello', name: 'x' }\nconst label = plugin.name, first = plugin['name'][0]\n"
        "const copy = { ...plugin }, other = { plugin: 1 }\nclass A { plugin() {} }\n"
        "xs.forEach(plugin => g(plugin))\nclass B { m() { return plugin.name } of() {} }\nconst { plugin: q } = z\n"
        "function f(plugin) { g(plugin); plugin.id = 'b' }\nexport default plugin"),
    "escaped names that have nothing to do with the id": (
        r"const T = { \u00f8: 1 }; export default { id: 'hello', name: T.\u00f8 }"),
    "first line for a shell": "#!/usr/bin/env node\nexport default { id: 'hello' }",
    "arrow parameter reuses the name inside a call": (
        "let ID = 'hello'\nxs.forEach(ID => ID = 'x')\nexport default { id: ID }"),
    "default value of a parameter with that name": (
        "let ID = 'hello'\nconst f = (ID = 'x') => ID\nfunction g({ a: [ID = 'y'] }) {}\nexport default { id: ID }"),
    "brace of a function on the next line": (
        "const ID = 'hello'\nfunction f(ID)\n{ ID = 'x' }\nexport default { id: ID }"),
    "brace of a catch block on the next line": (
        "const ID = 'hello'\ntry { x() } catch (ID)\n{ ID = 'x' }\nexport default { id: ID }"),
    "scopes that reuse the name around a choice, a class and a generator": (
        "let ID = 'hello'\nconst f = ID => ID ? 1 : ID = 2\nclass A extends B { m(ID) { ID = 3 } }\n"
        "function g(ID) { ID = 4 }\nfunction* h(ID)\n{ ID = 5 }\n"
        "const o = { A: class extends B {}, m(ID) { ID = 6 } }\nexport default { id: ID }"),
    "catch parameter with the name of the object": (
        "const p = { id: 'hello' }\ntry { x() } catch (p)\n{ g(p) }\nexport default p"),
    "object handed on after an asynchronous function of that name": (
        "const p = { id: 'hello' }\nfunction s() { async function p() {}; fix(p) }\ns()\nexport default p"),
    "object handed on after a function of that name on its own line": (
        "const p = { id: 'hello' }\nfunction s() { const a = 1\n function p() {}\n fix(p) }\ns()\nexport default p"),
    "constant declared after a choice that starts with an arrow block": (
        "const g = DEV ? () => { }\n  : 0, ID = 'hello'\nexport default { id: ID }"),
    "parameter with that name after a pattern": (
        "let ID = 'hello'\nfunction f([a], ID) { ID = 'x' }\nf([1], 2)\nexport default { id: ID }"),
    "var that is the body of a branch that is taken": (
        "if (true) var a = { id: 'hello' }\nexport default { id: 'y', ...a }"),
    "var with a label": "l: var a = { id: 'hello' }\nexport default { id: 'y', ...a }",
}

UNRESOLVED = {
    "function call": ("export default { id: makeId('hello') }", Unresolved.COMPUTED),
    "concatenation": ("const P = 'he'\nexport default { id: P + 'llo' }", Unresolved.COMPUTED),
    "concatenation on the next line": ("const ID = 'he'\n  + 'llo'\nexport default { id: ID }", Unresolved.COMPUTED),
    "choice": ("export default { id: DEV ? 'a' : 'b' }", Unresolved.COMPUTED),
    "getter": ("export default { get id() { return 'hello' } }", Unresolved.COMPUTED),
    "number": ("export default { id: 42 }", Unresolved.COMPUTED),
    "imported constant": ("import { ID } from './id.js'\nexport default { id: ID }", Unresolved.COMPUTED),
    "undeclared name": ("export default { id: ID }", Unresolved.COMPUTED),
    "circular aliases": ("var a = b, b = a\nexport default { id: a }", Unresolved.COMPUTED),
    "constant that reads itself": ("var a = { ...a }\nexport default { id: 'x', ...a }", Unresolved.COMPUTED),
    "object that spreads one which spreads it back": (
        "var b = { ...a }\nvar a = { ...b, id: 'hello' }\nexport default { ...a, ...b }", Unresolved.COMPUTED),
    "object read before its declaration": (
        "var b = a\nvar a = { id: 'x' }\nexport default { id: 'y', ...b }", Unresolved.COMPUTED),
    "string read before its declaration": ("var s = t\nvar t = 'x'\nexport default { id: s }", Unresolved.COMPUTED),
    "export before the declaration of what it spreads": (
        "export default { id: 'y', ...b }\nvar b = { id: 'x' }", Unresolved.COMPUTED),
    "string read by the export before its declaration": (
        "export default {id: ID}; var ID='late'", Unresolved.COMPUTED),
    "constant read before its declaration": (
        "const s = t\nconst t = 'x'\nexport default { id: s }", Unresolved.COMPUTED),
    "constants that read one another in a circle": (
        "var o0 = {...o1}\nvar o1 = {id: o2.id}\nvar o2 = {id: o0.v}\nexport default {...o1, id: o2.id}",
        Unresolved.COMPUTED),
    "unknown spread after the id": ("export default { id: 'hello', ...extra() }", Unresolved.COMPUTED),
    "unknown computed key after the id": ("export default { id: 'hello', [key()]: 'x' }", Unresolved.COMPUTED),
    "spread whose id refers to a missing property": (
        "const META = { v: 1 }\nconst base = { id: META.nope }\nexport default { id: 'a', ...base }", Unresolved.NOT_FOUND),
    "spread in place whose id refers to a missing property": (
        "const META = { v: 1 }\nexport default { id: 'a', ...{ id: META.nope } }", Unresolved.NOT_FOUND),
    "spread with a key that refers to a missing property": (
        "const META = { __proto__: { nope: 'id' } }\nexport default { id: 'a', ...{ [META.nope]: 'b' } }", Unresolved.NOT_FOUND),
    "wrapper that may change the id": (
        "const wrap = p => ({ ...p, id: 'other' })\nexport default wrap({ id: 'hello' })", Unresolved.COMPUTED),
    "id changed after the declaration": (
        "const plugin = { id: 'hello' }\nplugin.id = 'other'\nexport default plugin", Unresolved.COMPUTED),
    "object handed to Object.assign": (
        "const plugin = { id: 'hello' }\nObject.assign(plugin, extra)\nexport default plugin", Unresolved.COMPUTED),
    "re-export": ("export { default } from './main.js'", Unresolved.COMPUTED),
    "re-export under a name that also exists here": (
        "const plugin = { id: 'hello' }\nexport { plugin as default } from './main.js'", Unresolved.COMPUTED),
    "function made from Object.freeze": ("export default Object.freeze.bind({ id: 'a' })", Unresolved.COMPUTED),
    "freeze of another object": (
        "const o = { freeze: () => ({ id: 'b' }) }\nexport default o.freeze({ id: 'a' })", Unresolved.COMPUTED),
    "freeze that is not read from Object": (
        "const freeze = () => ({ id: 'b' })\nexport default Object && freeze({ id: 'a' })", Unresolved.COMPUTED),
    "class instance": ("export default new Plugin()", Unresolved.COMPUTED),
    "template with expressions": ("const P = 'he'\nexport default { id: `${P}llo` }", Unresolved.TEMPLATE),
    "constant built from a template": (
        "const ID = `x-${VERSION}`\nexport default { id: ID }", Unresolved.TEMPLATE),
    "reassigned variable": ("let ID = 'hello'\nif (DEV) ID = 'dev'\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned inside a function": (
        "let ID = 'hello'\nfunction f() { ID = 'dev' }\nf()\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned on the line after a function with a parameter of that name": (
        "let ID = 'hello'\nconst f = ID => ID.length\nID = 'dev'\nexport default { id: ID }", Unresolved.SEVERAL),
    "declared twice": ("var ID = 'a'\nvar ID = 'b'\nexport default { id: ID }", Unresolved.SEVERAL),
    "declared again after the export": (
        "var ID = 'a'\nexport default { id: ID }\nvar ID = 'b'", Unresolved.SEVERAL),
    "two default exports": ("export default { id: 'a' }\nexport default { id: 'b' }", Unresolved.SEVERAL),
    "no default export": ("export const plugin = { id: 'hello' }", Unresolved.NOT_FOUND),
    "no id": ("export default { name: 'hello'," + REGISTER + "}", Unresolved.NOT_FOUND),
    "empty id": ("export default { id: '' }", Unresolved.NOT_FOUND),
    "empty file": ("", Unresolved.NOT_FOUND),
    "CommonJS": ("module.exports = { id: 'hello' }", Unresolved.NOT_FOUND),
    "escape outside Unicode": (r"export default { id: '\u{110000}' }", Unresolved.UNREADABLE),
    "unbalanced brackets": ("export default { id: 'hello' ", Unresolved.UNREADABLE),
    "unterminated string": ("const s = 'abc\nexport default { id: 'hello' }", Unresolved.UNREADABLE),
    "unterminated comment": ("export default { id: 'hello' }\n/* and so on\nto the end\n", Unresolved.UNREADABLE),
    "name that is read alone and then from the object it reads": (
        "var a = { v: 'x', id: b.id }\nvar b = { id: a.v }\nexport default { ...b, id: 'z', ...a }", Unresolved.COMPUTED),
    "name that is read through two others and then from the object it reads": (
        "var a = { v: 'x', id: b.id }\nvar b = { ...c }\nvar c = { id: a.v }\nexport default { ...c, ...b, id: 'z', ...a }",
        Unresolved.COMPUTED),
    "object changed through another name": (
        "const p = { id: 'a' }\nconst q = p\nq.id = 'b'\nexport default p", Unresolved.COMPUTED),
    "object handed to a function": (
        "const p = { id: 'a' }\nfunction fix(o) { o.id = 'b' }\nfix(p)\nexport default p", Unresolved.COMPUTED),
    "object handed to a function before a block": (
        "const p = { id: 'a' }\nfix(p)\n{ done() }\nexport default p", Unresolved.COMPUTED),
    "object handed over as a default value": (
        "const p = { id: 'a' }\nfunction fix(o = p) { o.id = 'b' }\nfix()\nexport default p", Unresolved.COMPUTED),
    "object placed in another object": (
        "const p = { id: 'a' }\nconst all = { p }\nall.p.id = 'b'\nexport default p", Unresolved.COMPUTED),
    "id deleted": (
        "const p = { id: 'a' }\ndelete p.id\nexport default p", Unresolved.COMPUTED),
    "id set by Reflect.set": (
        "const p = { id: 'a' }\nReflect.set(p, 'id', 'b')\nexport default p", Unresolved.COMPUTED),
    "id set in parentheses": (
        "const p = { id: 'a' }\n;(p.id) = 'b'\nexport default p", Unresolved.COMPUTED),
    "id set by destructuring": (
        "const p = { id: 'a' }\n;[p.id] = ['b']\nexport default p", Unresolved.COMPUTED),
    "id set by a loop": (
        "const p = { id: 'a' }\nfor (p.id of ['b']) {}\nexport default p", Unresolved.COMPUTED),
    "id deleted in parentheses": (
        "const p = { id: 'a' }\ndelete (p.id)\nexport default p", Unresolved.COMPUTED),
    "own method called as a template tag": (
        "const p = { id: 'a', fix() { this.id = 'b' } }\np.fix`x`\nexport default p", Unresolved.COMPUTED),
    "own method called": (
        "const p = { id: 'a', fix() { this.id = 'b' } }\np.fix()\nexport default p", Unresolved.COMPUTED),
    "changed object behind an alias": (
        "const p = { id: 'a' }\nconst q = p\nfix(p)\nexport { q as default }", Unresolved.COMPUTED),
    "changed object that supplies the id": (
        "const p = { id: 'a' }\nfix(p)\nexport default { id: p.id }", Unresolved.COMPUTED),
    "key spelled with an escape": (
        r"export default { id: 'a', \u0069d: 'b' }", Unresolved.COMPUTED),
    "object declared under an escaped spelling": (
        r"const \u0070 = { id: 'a' }; fix(p); export default \u0070", Unresolved.COMPUTED),
    "Object declared in the file": (
        "const Object = { freeze: () => ({ id: 'b' }) }\nexport default Object.freeze({ id: 'a' })", Unresolved.COMPUTED),
    "reassigned in a default value": (
        "let ID = 'a'\nfunction f(x = [ID = 'b']) {}\nf()\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned in a default value inside a pattern": (
        "let ID = 'a'\nfunction f() { const { x = (ID = 'b') } = {} }\nf()\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned beside a method that declares the name": (
        "let ID = 'a'\nfunction f() { const o = { m() { var ID } }; ID = 'b' }\nf()\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned by an array pattern": (
        "let ID = 'a'\n;[ID] = ['b']\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned by a loop": (
        "let ID = 'a'\nfor (ID of ['b']) {}\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned by an asynchronous loop": (
        "let ID = 'a'\nfor await (ID of ['b']) {}\nexport default { id: ID }", Unresolved.SEVERAL),
    "redeclared by a loop": (
        "var ID = 'a'\nfor (var ID of ['b']) {}\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned by a pattern in a loop": (
        "let ID = 'a'\nfor ([ID] of [['b']]) {}\nexport default { id: ID }", Unresolved.SEVERAL),
    "compound assignment": (
        "let ID = 'a'\nID += 'b'\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned under an escaped spelling": (
        r"let ID = 'a'; \u0049D = 'b'; export default { id: ID }", Unresolved.SEVERAL),
    "reassigned under a spelling with a code point escape": (
        r"let ID = 'a'; I\u{44} = 'b'; export default { id: ID }", Unresolved.SEVERAL),
    "increment": (
        "let ID = 'a'\nID++\nexport default { id: ID }", Unresolved.SEVERAL),
    "own method called inside a spread": (
        "const p = { id: 'a', fix() { this.id = 'b'; return {} } }\nconst z = { ...p.fix() }\nexport default p", Unresolved.COMPUTED),
    "id set inside a spread": (
        "const p = { id: 'a' }\nconst z = { ...p.id = 'b' }\nexport default p", Unresolved.COMPUTED),
    "object handed to a function in a class heritage": (
        "const p = { id: 'a' }\nfunction fix(o) { o.id = 'b'; return Object }\nclass K extends fix(p) {}\nexport default p", Unresolved.COMPUTED),
    "object handed to a function in a choice after an arrow": (
        "const p = { id: 'a' }\nfunction fix(o) { o.id = 'b' }\nconst g = false ? p => 1 : fix(p)\nexport default p", Unresolved.COMPUTED),
    "object handed to a function after an arrow that ends in .default": (
        "const p = { id: 'a' }\nfunction fix(o) { o.id = 'b' }\nconst pick = p => p.default\nfix(p)\nexport default p", Unresolved.COMPUTED),
    "object handed to a function after an arrow with a block body": (
        "const p = { id: 'a' }\nfunction fix(o) { o.id = 'b' }\nconst f = p => { }\n(() => { fix(p) })()\nexport default p", Unresolved.COMPUTED),
    "object handed to a function beside a key named import": (
        "const p = { id: 'a' }\nfunction fix(o) { o.id = 'b' }\nconst api = { import: () => fix(p), label: 'x' }\napi.import()\nexport default p", Unresolved.COMPUTED),
    "object handed to a function beside a named function expression": (
        "const p = { id: 'a' }\nfunction fix(o) { o.id = 'b' }\nfunction setup() { const h = function p() {}; fix(p) }\nsetup()\nexport default p", Unresolved.COMPUTED),
    "reassigned in a class heritage": (
        "let ID = 'a'\nclass K extends (ID = 'b', Object) {}\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned in a choice after an arrow": (
        "let ID = 'a'\nconst g = false ? ID => 1 : ID = 'b'\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned after an arrow that ends in .default": (
        "let ID = 'a'\nconst pick = ID => ID.default\nID = 'b'\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned after an arrow with a block body": (
        "let ID = 'a'\nconst f = ID => { ID = 'x' }\n(() => { ID = 'b' })()\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned beside a key named import": (
        "let ID = 'a'\nconst api = { import: () => { ID = 'b' }, label: 'x' }\napi.import()\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned beside a named function expression": (
        "let ID = 'a'\nfunction setup() { const h = function ID() {}; ID = 'b' }\nsetup()\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned beside a named class expression": (
        "let ID = 'a'\nfunction setup() { const h = class ID {}; ID = 'b' }\nsetup()\nexport default { id: ID }", Unresolved.SEVERAL),
    "redeclared in a catch block": (
        "var ID = 'a'\ntry { throw 1 } catch (e) { var ID = 'b' }\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned beside a named asynchronous function expression": (
        "let ID = 'a'\nfunction f() { const h = async function ID() {}; ID = 'b' }\nf()\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned after an arrow with a block body and a call": (
        "let ID = 'a'\nfunction f() { const g = () => {}\n(h)(), ID = 'b' }\nf()\nexport default { id: ID }", Unresolved.SEVERAL),
    "object handed to a method named catch before a block": (
        "const p = { id: 'a' }\ntask.catch(p)\n{ done() }\nexport default p", Unresolved.COMPUTED),
    "object handed to a function in a product before a block": (
        "const p = { id: 'a' }\nconst n = 2 * fix(p)\n{ done() }\nexport default p", Unresolved.COMPUTED),
    "own method called with ?.": (
        "const p = { id: 'a', fix() { this.id = 'b' } }\np.fix?.()\nexport default p", Unresolved.COMPUTED),
    "own method called as a template tag with expressions": (
        "const p = { id: 'a', fix() { this.id = 'b' } }\np.fix`${1}`\nexport default p", Unresolved.COMPUTED),
    "reassigned by a loop over keys": (
        "let ID = 'a'\nfor (ID in { b: 1 }) {}\nexport default { id: ID }", Unresolved.SEVERAL),
    "redeclared by a pattern in a loop": (
        "var ID = 'a'\nfor (var [ID] of [['b']]) {}\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned by an object pattern": (
        "let ID = 'a';\n({ x: ID } = { x: 'b' })\nexport default { id: ID }", Unresolved.SEVERAL),
    "increment before the name": (
        "let ID = 'a'\n++ID\nexport default { id: ID }", Unresolved.SEVERAL),
    "decrement": (
        "let ID = 'a'\nID--\nexport default { id: ID }", Unresolved.SEVERAL),
    "logical assignment": (
        "let ID = 'a'\nID &&= 'b'\nexport default { id: ID }", Unresolved.SEVERAL),
    "Object declared as a function": (
        "function Object() {}\nObject.freeze = () => ({ id: 'b' })\nexport default Object.freeze({ id: 'a' })", Unresolved.COMPUTED),
    "Object assigned": (
        "Object = { freeze: () => ({ id: 'b' }) }\nexport default Object.freeze({ id: 'a' })", Unresolved.COMPUTED),
    "redeclared in a block": (
        "var ID = 'a'\nif (true) { var ID = 'b' }\nexport default { id: ID }", Unresolved.SEVERAL),
    "reassigned in a switch": (
        "let ID = 'a'\nswitch (ID = 'b') { default: }\nexport default { id: ID }", Unresolved.SEVERAL),
    "object handed to a method named function before a block": (
        "const p = { id: 'a' }\nconst api = { function: fix }\napi.function(p)\n{ }\nexport default p", Unresolved.COMPUTED),
    "string followed by a stray colon": (
        "let ID = 'a' :\nexport default { id: ID }", Unresolved.COMPUTED),
    "object followed by a stray colon": (
        "const p = { id: 'a' } : 1\nexport default p", Unresolved.COMPUTED),
}

# Shapes from "Known limits" in the docstring of the reader: what it answers today, which is not what the app would see.
KNOWN_LIMITS = {
    "known limit: var after an if that is false": (
        "if (false) var a = { id: 'x' }\nexport default { id: 'y', ...a }", "x"),
    "known limit: string var after an if that is false": (
        "if (false) var ID = 'x'\nexport default { id: ID }", "x"),
    "known limit: var after an else that is not reached": (
        "if (true) ; else var a = { id: 'x' }\nexport default { id: 'y', ...a }", "x"),
    "known limit: var in a while loop that never runs": (
        "while (false) var a = { id: 'x' }\nexport default { id: 'y', ...a }", "x"),
    "known limit: var in a for loop that never runs": (
        "for (const n of []) var a = { id: 'x' }\nexport default { id: 'y', ...a }", "x"),
    "known limit: division after a method named if": (
        "const o = { if: (n) => n }\nlet ID = 'a'\nconst h = o.if(4) / 2; ID = 'b'; 1 / 2\nexport default { id: ID }", "a"),
    "known limit: division after a method named while": (
        "const o = { while: (n) => n }\nlet ID = 'a'\nconst h = o.while(4) / 2; ID = 'b'; 1 / 2\nexport default { id: ID }", "a"),
    "known limit: division after a class expression": (
        "let ID = 'a'\nconst h = class {} / 2; ID = 'b'; 1 / 2\nexport default { id: ID }", "a"),
    "known limit: carriage return in a template": ("export default { id: `a\rb` }", "a\rb"),
    "known limit: escape for half a character": (r"export default { id: 'a\ud800' }", "a\ufffd"),
}


@pytest.mark.parametrize("source", LITERAL.values(), ids=LITERAL.keys())
def test_a_literal_id_is_read(source):
    found = read_desktop_id(source)
    assert (found.id, found.unresolved) == ("hello", None), found.detail


@pytest.mark.parametrize(("source", "reason"), UNRESOLVED.values(), ids=UNRESOLVED.keys())
def test_an_id_that_only_running_the_file_would_tell_is_unresolved(source, reason):
    found = read_desktop_id(source)
    assert (found.id, found.unresolved) == (None, reason)
    assert found.detail


@pytest.mark.parametrize(("source", "literal"), KNOWN_LIMITS.values(), ids=KNOWN_LIMITS.keys())
def test_a_shape_under_known_limits_is_read_as_documented(source, literal):
    assert read_desktop_id(source).id == literal


def test_a_character_spelled_as_two_escapes_is_one_character():
    assert read_desktop_id(r"export default { id: '\ud83d\ude00' }").id == "\U0001f600"


def _around(body):
    return f"const p = {{ id: 'hello' }}\n{body}\nexport default p"


def _arrow_chain(n):
    return _around("const f = p => " + "".join(f"a{i} => " for i in range(n)) + "p" + "&&p" * n)


# Texts that ask the same thing about a name or an object *n* times. *growth* is the most that twice as many may
# multiply the work by: a little over 2 when it is in proportion, and over 4 for a chain of arrow functions, each of
# whose bodies holds the rest of the chain.
REPEATED = {
    "variables of a function": (
        lambda n: _around("function f() { let p;" + "".join(f"var v{i}=0;p+=v{i};" for i in range(n)) + "}"), 3),
    "function without semicolons": (lambda n: _around("function f(p) {\n" + "g(p)\n" * n + "}"), 3),
    "one long expression": (lambda n: _around("const f = p => p" + "&&p" * n), 3),
    "chain of arrow functions": (_arrow_chain, 5),
    "default values of many parameters": (
        lambda n: _around("const f = (" + ", ".join(f"a{i} = p.v" for i in range(n)) + ") => 0"), 3),
    "default value of the last of many methods": (
        lambda n: _around("class K { " + "".join(f"m{i}() {{}} " for i in range(n))
                          + "m(a = p.v" + " + p.v" * n + ") {} }"), 3),
    "constants that each spread the previous one twice": (
        lambda n: "const o0 = {id: 'hello'}\n" + "".join(f"const o{i + 1} = {{...o{i}, ...o{i}}}\n" for i in range(n))
        + f"export default o{n}", 3),
}


@pytest.mark.parametrize("uses", [20, 40])
@pytest.mark.parametrize(("source", "growth"), REPEATED.values(), ids=REPEATED.keys())
def test_the_work_does_not_multiply_with_the_uses_of_a_name(source, growth, uses, monkeypatch):
    checks = []
    check = desktop_id._Module._is

    def counted(*args):
        checks.append(1)
        if len(checks) > 1_000_000:
            pytest.fail("the work has no end in sight")
        return check(*args)
    monkeypatch.setattr(desktop_id._Module, "_is", counted)

    def work(n):
        checks.clear()
        assert read_desktop_id(source(n)).id == "hello"
        return len(checks)
    assert work(2 * uses) < growth * work(uses)


def test_a_file_is_read_as_long_as_the_work_stays_within_the_budget(monkeypatch):
    source = "const a = { v: 1 }\nconst b = { ...a, ...a, ...a, ...a }\nexport default { ...b, id: 'hello' }"
    module = desktop_id._Module(desktop_id._tokenize(source))
    module.member(module.default_export(), "id", 0)
    needed = module.steps

    def read(budget):
        monkeypatch.setattr(desktop_id, "WORK_BUDGET", budget)
        return read_desktop_id(source)
    assert {read(budget).unresolved for budget in range(needed)} == {Unresolved.TOO_MUCH_WORK}
    assert str(needed - 1) in read(needed - 1).detail
    assert read(needed) == read(20 * needed) == desktop_id.DesktopId(id="hello")


@pytest.mark.parametrize(("small", "large"), [
    (_arrow_chain(20), _arrow_chain(200)),
    (_around("x"), _around("const f = (" + ", ".join(f"a{i}" for i in range(2_000)) + ") => " + "a => " * 100 + "p.v")),
], ids=["chain of arrow functions", "arrow functions inside one with many parameters"])
def test_a_file_that_takes_more_work_than_the_budget_is_unresolved(small, large, monkeypatch):
    monkeypatch.setattr(desktop_id, "WORK_BUDGET", 190_000)
    assert read_desktop_id(small).unresolved is not Unresolved.TOO_MUCH_WORK
    assert read_desktop_id(large).unresolved is Unresolved.TOO_MUCH_WORK


def test_a_file_with_too_many_tokens_is_not_read_to_its_end(monkeypatch):
    source = "export default { id: 'hello' }"
    monkeypatch.setattr(desktop_id, "MAX_TOKENS", 7)
    assert read_desktop_id(source).id == "hello"
    assert read_desktop_id(source + "; '").unresolved is Unresolved.TOO_MUCH_WORK      # not: the string never ends


@pytest.mark.parametrize("source", ["const NAME = 'hello'\nexport default { id: NAME }", "export default { NAME: 1, id: 'hello' }"],
                         ids=["constant", "key"])
def test_the_length_of_a_name_counts_as_work(source, monkeypatch):
    monkeypatch.setattr(desktop_id, "WORK_BUDGET", 200)
    assert read_desktop_id(source).id == "hello"
    assert read_desktop_id(source.replace("NAME", "n" * 300_000)).unresolved is Unresolved.TOO_MUCH_WORK


class _CountedTokens(list):
    """A token list that counts how many tokens are taken from it."""

    reads = 0

    def __getitem__(self, index):
        found = super().__getitem__(index)
        self.reads += len(found) if isinstance(index, slice) else 1
        return found


LONG_EXPRESSION = "(" + "~" * 20_000 + "1)(x)"


@pytest.mark.parametrize("source", [
    f"var o0 = {{ id: {LONG_EXPRESSION}, ...o16 }}\n"
    + "".join(f"var o{i + 1} = {{ ...o{i}, ...o{i} }}\n" for i in range(16)) + "export default o16",
    f"const k0 = {{ id: {LONG_EXPRESSION}, id: 'id' }}.id\n"
    + "".join(f"const k{i + 1} = {{ [k{i}]: k{i}, [k{i}]: k{i} }}.id\n" for i in range(5)) + "export default { id: k5 }",
], ids=["constants in a circle", "keys read from constants"])
def test_the_budget_limits_how_many_tokens_are_looked_at(source, monkeypatch):
    budget = 200_000
    monkeypatch.setattr(desktop_id, "WORK_BUDGET", budget)
    read_all, made = desktop_id._tokenize, []
    monkeypatch.setattr(desktop_id, "_tokenize", lambda text: made.append(_CountedTokens(read_all(text))) or made[0])
    read_desktop_id(source)
    assert 0 < made[0].reads < 5 * budget


def _at_depth(calls, function, *args):
    return _at_depth(calls - 1, function, *args) if calls else function(*args)


@pytest.mark.parametrize(("link", "links", "expected"), [
    ("{ ...LAST }", 90, ("hello", None)),
    ("{ ...LAST }", 150, (None, Unresolved.UNREADABLE)),
    ("{ ...LAST }", 200, (None, Unresolved.UNREADABLE)),
    ("{ id: LAST.id }", 80, (None, Unresolved.UNREADABLE)),
])
def test_how_deep_values_may_be_nested_does_not_depend_on_the_caller(link, links, expected):
    _check_depth_from_two_callers("const o0 = { id: 'hello' }\n" + "".join(
        f"const o{i + 1} = {link.replace('LAST', f'o{i}')}\n" for i in range(links)) + f"export default o{links}", expected)


def test_a_long_chain_of_aliases_is_too_deep_for_every_caller():
    _check_depth_from_two_callers("const s0 = 'hello'\n" + "".join(
        f"const s{i + 1} = s{i}\n" for i in range(250)) + "export default { id: s250 }", (None, Unresolved.UNREADABLE))


def _check_depth_from_two_callers(source, expected):
    for calls in (0, 400):
        found = _at_depth(calls, read_desktop_id, source)
        assert (found.id, found.unresolved) == expected


@pytest.mark.parametrize("source", [
    "const a = { v: 1 }\nexport default { id: a.NAME }",
    "export default { id: NAME }", "var NAME = NAME\nexport default { id: NAME }",
    "let NAME = 'a'\nNAME = 'b'\nexport default { id: NAME }", "const NAME = { id: 'a' }\nf(NAME)\nexport default NAME",
    "export default { id: [NAME, NAME, NAME, NAME] }", r"export default { NAME\u0069: 1 }", r"export default { id: NAME\u0069 }",
    r"export default { id: '\u{NAME}' }",
])
def test_a_reason_quotes_only_the_start_of_a_long_text(source):
    assert 0 < len(read_desktop_id(source.replace("NAME", "a" * 5_000)).detail) < 300


FRAGMENTS = ("export", "default", "const", "let", "var", "function", "class", "import", "from", "as", "id", "x",
             "Object.freeze", "'a'", "\"", "`", "${", "/", "//", "\\", "\n", " ", "=", "=>", "...", ":", ";", ",", ".",
             "{", "}", "(", ")", "[", "]", "1", "#", "get", "of",
             "const x = {id: 'a'}\n", "export default x\n", "x.id", "?.", "delete", "for (")


@given(st.lists(st.sampled_from(FRAGMENTS), max_size=30).map(" ".join))
@example("export { default }")
@example("export default")
@example("=> x = 1")
@example("const x = {id: 'a'}\nexport default x\nx ?.")
def test_any_text_gets_an_id_or_a_reason(source):
    found = read_desktop_id(source)
    assert (found.id is None) == (found.unresolved is not None)
