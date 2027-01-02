import { describe, expect, it } from 'vitest'

import { tryFormatJson } from './json-format'

describe('tryFormatJson', () => {
  it('pretty-prints compact JSON', () => {
    expect(tryFormatJson('{"a":1,"b":[2,3]}')).toEqual({
      ok: true,
      text: '{\n  "a": 1,\n  "b": [\n    2,\n    3\n  ]\n}'
    })
  })

  it.each(['9007199254740993', '1e400', '1e-400', '-0', '0.12345678901234567890', '1.20E+03'])(
    'preserves the exact numeric literal %s',
    value => {
      expect(tryFormatJson(`{"id":${value}}`)).toEqual({ ok: true, text: `{\n  "id": ${value}\n}` })
      expect(tryFormatJson(value)).toEqual({ ok: true, text: value })
    }
  )

  it('preserves escaped strings, duplicate keys and key order across repeated formatting', () => {
    const literal = String.raw`"a \"quoted\" \\ {x: [1,  2]} \u0041"`
    const input = `{"z":${literal},"1":true,"z":[{ },[ ],false,null]}`
    const text = `{\n  "z": ${literal},\n  "1": true,\n  "z": [\n    {},\n    [],\n    false,\n    null\n  ]\n}`

    expect(tryFormatJson(input)).toEqual({ ok: true, text })
    expect(tryFormatJson(text)).toEqual({ ok: true, text })
  })

  it('bounds indentation without dropping deeply nested values', () => {
    const input = '['.repeat(1000) + '9007199254740993' + ']'.repeat(1000)
    const result = tryFormatJson(input)

    expect(result.ok).toBe(true)
    if (result.ok) {
      expect(result.text.replace(/\s/g, '')).toBe(input)
      expect(result.text).not.toContain(' '.repeat(129))
    }
  })

  it('rejects invalid numeric syntax rather than rewriting it', () => {
    expect(tryFormatJson('{"id":1e}').ok).toBe(false)
  })

  it('leaves empty input unchanged', () => {
    expect(tryFormatJson('   ')).toEqual({ ok: true, text: '   ' })
  })

  it('reports parse errors', () => {
    const result = tryFormatJson('{bad')

    expect(result.ok).toBe(false)

    if (!result.ok) {
      expect(result.error.length).toBeGreaterThan(0)
    }
  })
})
