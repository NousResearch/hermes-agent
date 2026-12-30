/** The plugin id a `plugin.js` declares, read from its text without importing it.
 *
 *  Reads one shape only: a default export that is an object literal (or a top-level constant holding one) whose
 *  `id` is a plain string (or a top-level constant holding one). Whatever could make the exported id another one
 *  (an expression, a later spread or second `id`, a changed variable) reads as null: no id is better than a
 *  wrong one. */

type Ranges = ReadonlyArray<readonly [number, number]>

interface Token {
  /** `text`: a string's contents. `other`: a template with expressions, a regular expression, a number. */
  kind: 'name' | 'other' | 'punct' | 'text'
  value: string
  /** On a later line than the token before it. */
  newline: boolean
}

interface Tokens {
  all: Token[]
  /** Index of the bracket that closes the one at this index. */
  close: Map<number, number>
  /** Index of the innermost bracket around each token, -1 at the top level. */
  parent: number[]
}

const CODE_TOKEN =
  /([\p{ID_Start}$_][\p{ID_Continue}$\u200c\u200d]*)|(\d[\w.]*)|=>|[=!]==?|(?:\*\*|&&|\|\||\?\?|<<|>>>?|[-+*/%&|^])=|\?\.|\.\.\.|\+\+|--|[^]/uy

const CLOSER: Record<string, string> = { '{': '}', '[': ']', '(': ')', '`': '`' }
const ASSIGNS = /^(?:=|\+\+|--|(?:\*\*|&&|\|\||\?\?|<<|>>>?|[-+*/%&|^])=)$/

/** Before a method or accessor's name. */
const MODIFIES = /^(?:get|set|async|static|\*)$/
const DECLARES = /^(?:const|let|var)$/

/** The end of the quoted or template text whose opening character is at *at*, or -1 when it never ends. A
 *  template also ends where an expression starts. */
function textEnd(source: string, at: number, end: number): number {
  const quote = source[at] === '}' ? '`' : source[at]

  for (let i = at + 1; i < end; i += 1) {
    if (source[i] === '\\') {
      i += 1
    } else if (source[i] === quote) {
      return i + 1
    } else if (quote === '`' && source.startsWith('${', i)) {
      return i + 2
    }
  }

  return -1
}

/** *source* as tokens, or null when it is not a file this can read for certain. */
function tokenize(source: string, ranges: Ranges): null | Tokens {
  const all: Token[] = []
  const parent: number[] = []
  const close = new Map<number, number>()
  const open: { at: number; closer: string }[] = []
  let newline = false

  const add = (kind: Token['kind'], value: string) => {
    parent.push(open.at(-1)?.at ?? -1)
    all.push({ kind, newline, value })
    newline = false
  }

  /** False when a bracket closes that is not the open one. */
  const bracket = (value: string, opens: boolean, closes: boolean): boolean => {
    if (closes) {
      const last = open.pop()

      if (last?.closer !== value) {
        return false
      }

      close.set(last.at, all.length)
    }

    add('punct', value)

    if (opens) {
      open.push({ at: all.length - 1, closer: CLOSER[value] })
    }

    return true
  }

  const readCode = (from: number, to: number): boolean => {
    for (CODE_TOKEN.lastIndex = from; CODE_TOKEN.lastIndex < to; ) {
      const [value, name, number] = CODE_TOKEN.exec(source)!

      if (/^\s/.test(value)) {
        newline ||= /[\n\r\u2028\u2029]/.test(value)
      } else if (value === '\\') {
        return false // An escape in a name.
      } else if (name || number) {
        add(name ? 'name' : 'other', value)
      } else if (!'{}[]()'.includes(value)) {
        add('punct', value)
      } else if (!bracket(value, value in CLOSER, !(value in CLOSER))) {
        return false
      }
    }

    return true
  }

  /** What is between two stretches of code: comments, strings, template text, a regular expression. */
  const readGap = (from: number, to: number): boolean => {
    for (let at = from; at < to; ) {
      if (source.startsWith('//', at) || source.startsWith('/*', at)) {
        const block = source[at + 1] === '*'
        const found = source.indexOf(block ? '*/' : '\n', at + 2)
        const end = found < 0 ? to : Math.min(to, found + (block ? 2 : 0))
        newline ||= /[\n\r\u2028\u2029]/.test(source.slice(at, end))
        at = end

        continue
      }

      if (source[at] === '/') {
        add('other', '/')

        return true
      }

      const end = textEnd(source, at, to)

      if (end < 0) {
        return false
      }

      const starts = source[at] !== '}'
      const ends = source[end - 1] === '`' || source[at] !== '`'
      const text = source.slice(at + 1, end - 1)

      if (starts && ends) {
        add(/[\\\n\r]/.test(text) ? 'other' : 'text', text)
      } else if (!bracket('`', !source.startsWith('`', end - 1), !starts)) {
        return false
      }

      at = end
    }

    return true
  }

  let at = 0

  for (const [start, end] of ranges) {
    if (start < at) {
      continue // A comment that ends the file: its range repeats the code before it.
    }

    if (!readGap(at, start) || !readCode(start, end)) {
      return null
    }

    at = end
  }

  return readGap(at, source.length) && open.length === 0 ? { all, close, parent } : null
}

/** The value of `id` in the default export when it is a string literal, or a constant holding one; null for
 *  anything else. *ranges* are the parts of *source* that are code (not strings or comments). */
export function staticPluginId(source: string, ranges: Ranges): null | string {
  const tokens = tokenize(source, ranges)

  if (!tokens) {
    return null
  }

  const { all, close, parent } = tokens
  const is = (at: number, value: string) => all[at]?.value === value && all[at].kind !== 'text'
  const isName = (at: number) => all[at]?.kind === 'name'
  const isProperty = (at: number) => is(at - 1, '.') || is(at - 1, '?.')

  /** Whether an expression whose last token is before *at* is complete there. */
  const ended = (at: number) =>
    at >= all.length ||
    is(at, ';') ||
    is(at, ',') ||
    (all[at].newline && isName(at) && !is(at, 'in') && !is(at, 'instanceof'))

  const uses = (name: string) =>
    all.flatMap((token, at) => (token.kind === 'name' && token.value === name && !isProperty(at) ? [at] : []))

  /** Whether the variable at *at* gets a value there. */
  const written = (at: number): boolean => {
    if (ASSIGNS.test(all[at + 1]?.value ?? '') || is(at - 1, '++') || is(at - 1, '--')) {
      return true
    }

    // `[x] = …`, `({ x } = …)`, `for (x of …)`
    for (let end = at, group = parent[at]; ; end = close.get(group)!, group = parent[group]) {
      if (is(end + 1, 'of') || is(end + 1, 'in') || (end !== at && is(end + 1, '='))) {
        return true
      }

      if (group < 0) {
        return false
      }
    }
  }

  /** Whether the `name =` at *at* declares a top-level variable that always gets this value. */
  const declares = (at: number): boolean => {
    let start = at - 1

    // Back over the declarations before it: `const a = 1, name = …`.
    if (is(start, ',')) {
      while (start >= 0 && !is(start, ';') && !(parent[start] === -1 && DECLARES.test(all[start].value))) {
        if (parent[start] === -1 && all[start].newline && isName(start) && !is(start - 1, ',') && !is(start - 1, '=')) {
          return false // Another statement starts here.
        }

        start -= 1
      }
    }

    const conditional = is(start, 'var') && (is(start - 1, ')') || is(start - 1, 'else') || is(start - 1, 'do'))

    return parent[at] === -1 && isName(start) && DECLARES.test(all[start].value) && !conditional
  }

  /** Where the value of the variable *name* starts, when it only ever has that one. */
  const valueOf = (name: string): number => {
    const writes = uses(name).filter(written)

    return writes.length === 1 && is(writes[0] + 1, '=') && declares(writes[0]) ? writes[0] + 2 : -1
  }

  /** Whether the property at *at* is called as a method. */
  const called = (at: number) =>
    is(at + 1, '(') ||
    (is(at + 1, '?.') && is(at + 2, '(')) ||
    is(at + 1, '`') ||
    all[at + 1]?.kind === 'text' ||
    (is(at + 1, ')') && is(at + 2, '('))

  /** Whether the object in the variable *name* is only exported (*via*: the use that led here), or has its
   *  properties read. A method that is called on it can change it. */
  const unchanged = (name: string, via: number) =>
    uses(name).every(at => {
      if (is(at + 1, '.')) {
        return !written(at + 2) && !called(at + 2) && !is(at - 1, 'delete') && !is(at - 1, '++') && !is(at - 1, '--')
      }

      const exported = at === via || (parent[at] >= 0 && is(parent[at] - 1, 'export'))
      const key = is(at + 1, ':') && (is(at - 1, '{') || is(at - 1, ','))

      return exported || key || is(at + 1, '=')
    })

  /** Whether the object at *open* has a getter that may do more than read properties of it. */
  const changesItself = (open: number) =>
    all.some((_, at) => parent[at] === open && is(at, 'get') && !/^[:(,}]$/.test(all[at + 1]?.value ?? '')) &&
    uses('this').some(
      at => at > open && at < close.get(open)! && (!is(at + 1, '.') || written(at + 2) || called(at + 2))
    )

  /** Whether `Object.freeze` is the built-in one: `Object` is only ever used for its properties. */
  const builtInFreeze = () => uses('Object').every(at => is(at + 1, '.') && !(is(at + 2, 'freeze') && written(at + 2)))

  /** Where the default export's value starts, or -1. */
  const defaultExport = (): number => {
    const found = all.flatMap((_, at) => {
      if (!is(at, 'export') || parent[at] !== -1 || isProperty(at)) {
        return []
      }

      if (is(at + 1, 'default')) {
        return [at + 2]
      }

      const end = is(at + 1, '{') ? close.get(at + 1)! : at

      return all.slice(at, end).flatMap((_token, offset) => {
        const as = at + offset

        return is(as, 'as') && is(as + 1, 'default') && as + 1 < end ? [is(end + 1, 'from') ? -1 : as - 1] : []
      })
    })

    return found.length === 1 ? found[0] : -1
  }

  /** The `{` of the object the expression at *at* is, or -1. */
  const objectAt = (at: number): number => {
    let start = at

    // Bundlers export a name for a name for the object.
    for (let hops = 0; isName(start) && !is(start, 'Object') && hops < 5; hops += 1) {
      const name = all[start].value
      const list = parent[start] >= 0

      if ((!list && !ended(start + 1)) || !unchanged(name, start)) {
        return -1
      }

      const value = valueOf(name)

      // Only a list of exports may come before the value.
      if (value < 0 || (!list && value > start)) {
        return -1
      }

      start = value
    }

    const frozen = ['Object', '.', 'freeze', '('].every((value, offset) => is(start + offset, value))
    const open = frozen ? start + 4 : start

    if (!is(open, '{') || (frozen && !builtInFreeze())) {
      return -1
    }

    // A named object can be used before it is exported: reading a getter then can change it.
    if (start !== at && changesItself(open)) {
      return -1
    }

    const end = close.get(open)! + 1

    return (frozen ? is(end, ')') && ended(end + 1) : ended(end)) ? open : -1
  }

  /** The string the property value at *at* is, or null. */
  const stringAt = (at: number): null | string => {
    if (!is(at + 1, ',') && !is(at + 1, '}')) {
      return null
    }

    const value = isName(at) ? valueOf(all[at].value) : at

    if (value > at || (value !== at && !ended(value + 1))) {
      return null
    }

    return all[value]?.kind === 'text' ? all[value].value || null : null
  }

  /** What `id` the property that starts at *key* gives the object: undefined when it gives none, null when that
   *  cannot be told. */
  const idFrom = (key: number): null | string | undefined => {
    let name = key

    // `get`, `async *` and the like, unless that is the property's own name.
    while (
      MODIFIES.test(all[name].value) &&
      all[name].kind !== 'text' &&
      !/^[:(,}=]$/.test(all[name + 1]?.value ?? '')
    ) {
      name += 1
    }

    // A spread, a computed key, or one with an escape in it can be `id` too.
    if (is(name, '...') || is(name, '[') || (all[name].kind === 'other' && !/^\d/.test(all[name].value))) {
      return null
    }

    if (all[name].value !== 'id') {
      return undefined
    }

    if (name !== key) {
      return null
    }

    if (is(key + 1, ':')) {
      return stringAt(key + 2)
    }

    return isName(key) && (is(key + 1, ',') || is(key + 1, '}')) ? stringAt(key) : null
  }

  const open = objectAt(defaultExport())
  const end = close.get(open) ?? -1
  const keys = all.flatMap((_, at) => (at === open || (at < end && parent[at] === open && is(at, ',')) ? [at + 1] : []))
  const ids = keys.map(idFrom)
  const at = keys.findIndex(key => all[key].value === 'id')

  // What comes before the id is replaced by it; anything after it may replace it.
  return at < 0 || ids.slice(at + 1).some(id => id !== undefined) ? null : (ids[at] ?? null)
}
