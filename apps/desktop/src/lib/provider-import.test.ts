import { describe, expect, it } from 'vitest'

import { parseProviderImport } from './provider-import'

const draft = {
  baseUrl: 'https://example.org/proxy',
  apiKey: 'sk-demo-123',
  protocols: ['openai-chat', 'openai-responses', 'anthropic-messages', 'gemini-generate-content']
}
const encode = (changes: Record<string, unknown>) =>
  btoa(JSON.stringify({ ...draft, ...changes }))
    .replaceAll('+', '-')
    .replaceAll('/', '_')
    .replace(/=+$/, '')

describe('provider import', () => {
  it('decodes one four-protocol draft without requiring Node APIs', () => {
    expect(parseProviderImport(encode({}))).toEqual(draft)
  })
  it.each(['', 'bad!', 'e30', 'a'.repeat(4097)])('rejects malformed data %#', data => {
    expect(parseProviderImport(data)).toBeNull()
  })
  it.each([
    { baseUrl: 'http://example.org' },
    { baseUrl: 'https://user:pass@example.org' },
    { baseUrl: 'https://example.org/#foo' },
    { baseUrl: 'https://example.org?a' },
    { baseUrl: 'https://example.org/%2fhi' },
    { baseUrl: 'https://example.org/../other' },
    { apiKey: '' },
    { apiKey: 'x\ny' },
    { headers: {} },
    { makeDefault: true },
    { protocols: [] },
    { protocols: ['toString'] },
    { protocols: ['openai-chat', 'openai-chat'] }
  ])('rejects unsafe or ambiguous drafts %#', change => {
    expect(parseProviderImport(encode(change))).toBeNull()
  })
})
