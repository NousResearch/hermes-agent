import { expect, it, vi } from 'vitest'

import { formatScript } from './format-script'

// Vitest runs in Node. Load the same Ruff binary from disk instead of a Vite asset URL.
vi.mock('@wasm-fmt/ruff_fmt/vite', async () => ({
  ...(await import('@wasm-fmt/ruff_fmt/node')),
  default: async () => undefined
}))

it.each([
  ['python', '# comment\nvalue={"a":1,"b":2}', '# comment\nvalue = {"a": 1, "b": 2}\n'],
  ['javascript', '// comment\nconst value={a:1,b:2}', '// comment\nconst value = { a: 1, b: 2 };\n']
] as const)(
  'formats %s without changing comments or repeatedly rewriting the result',
  async (language, source, expected) => {
    expect(await formatScript(language, source)).toBe(expected)
    expect(await formatScript(language, expected)).toBe(expected)
  }
)

it.each(['python', 'javascript'] as const)('rejects incomplete %s without running it', async language => {
  await expect(formatScript(language, 'foo(')).rejects.toThrow()
})
