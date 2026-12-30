/** The plugin id a `plugin.js` declares, read from its text without importing it. */

const NAME = '[A-Za-z_$][\\w$]*'

/** *source* with everything outside *ranges* (its code) blanked, offsets unchanged. */
function codeOnly(source: string, ranges: ReadonlyArray<readonly [number, number]>): string {
  let out = ''

  for (const [start, end] of ranges) {
    if (start < out.length) {
      continue // A comment that ends the file: its range repeats the code before it.
    }

    out += ' '.repeat(start - out.length) + source.slice(start, end)
  }

  return out + ' '.repeat(source.length - out.length)
}

/** Offset of the `{` that opens the default export, or -1: an object, a call wrapping one, or a name for either. */
function defaultExportObject(code: string): number {
  const object = `(?:${NAME}(?:\\.${NAME})*\\s*\\(\\s*)?\\{`
  const direct = new RegExp(`\\bexport\\s+default\\s+${object}`).exec(code)

  if (direct) {
    return direct.index + direct[0].length - 1
  }

  let name =
    new RegExp(`\\bexport\\s+default\\s+(${NAME})`).exec(code)?.[1] ??
    new RegExp(`\\bexport\\s*\\{[^}]*?(${NAME})\\s+as\\s+default\\b`).exec(code)?.[1]

  // Bundlers export a name for a name for the object.
  for (let hops = 0; name && hops < 5; hops += 1) {
    const declares = `\\b(?:const|let|var)\\s+${name.replaceAll('$', '\\$')}\\s*=\\s*`
    const declared = new RegExp(declares + object).exec(code)

    if (declared) {
      return declared.index + declared[0].length - 1
    }

    name = new RegExp(`${declares}(${NAME})\\s*(?:[;,\\n]|$)`).exec(code)?.[1]
  }

  return -1
}

/** The first offset from *at* that is neither space nor comment. */
const skipBlank = (source: string, at: number) => {
  const blank = /(?:\s|\/\/.*|\/\*[^]*?\*\/)*/y
  blank.lastIndex = at

  return at + (blank.exec(source)?.[0].length ?? 0)
}

const literalAt = (source: string, at: number) => {
  const start = skipBlank(source, at)

  return /^(['"`])([^'"`\\\n$]+)\1/.exec(source.slice(start, start + 300))?.[2]
}

/** The value of `id` in the default export when it is a string literal, or a constant holding one; null for
 *  anything else. *ranges* are the parts of *source* that are code (not strings or comments). */
export function staticPluginId(source: string, ranges: ReadonlyArray<readonly [number, number]>): null | string {
  const code = codeOnly(source, ranges)
  const open = defaultExportObject(code)

  if (open < 0) {
    return null
  }

  let depth = 0
  let id: null | string = null

  for (let at = open; at < code.length; at += 1) {
    const ch = code[at]

    if ('{[('.includes(ch)) {
      depth += 1
    } else if ('}])'.includes(ch)) {
      depth -= 1
    }

    if (depth === 0) {
      break
    }

    if (depth !== 1 || (at !== open && ch !== ',')) {
      continue
    }

    // At the start of a property. Strings are blank in `code`, so a quoted key is read from `source`.
    const start = skipBlank(source, at + 1)
    const name = /^(?:'id'|"id"|id(?![\w$]))/.exec(source.slice(start, start + 4))
    const key = name ? start + name[0].length : -1
    const rest = key < 0 ? null : /^\s*(:|,|\})/.exec(code.slice(key))

    if (!rest) {
      continue
    }

    const value = key + rest[0].length
    const constant = rest[1] === ':' ? new RegExp(`^\\s*(${NAME})\\s*[,}]`).exec(code.slice(value))?.[1] : 'id'

    const declared =
      constant && new RegExp(`\\b(?:const|let|var)\\s+${constant.replaceAll('$', '\\$')}\\s*=`).exec(code)

    id =
      (constant ? declared && literalAt(source, declared.index + declared[0].length) : literalAt(source, value)) ?? null
  }

  return id
}
