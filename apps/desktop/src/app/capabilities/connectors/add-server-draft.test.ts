import { describe, expect, it } from 'vitest'

import { parseMcpImport } from '@/lib/mcp-import'

import { draftFromEntry, EMPTY_ADD_DRAFT, entryOfDraft, isDraftComplete } from './add-server-draft'

describe('explicit HTTP/SSE setup', () => {
  const url = 'http://localhost:8765/sse'

  it('round-trips an imported SSE entry without retargeting the URL', () => {
    const imported = parseMcpImport(JSON.stringify({ mcpServers: { editor: { type: 'sse', url, auth: 'oauth' } } }))
    expect(imported).not.toBeNull()
    const draft = draftFromEntry(imported![0].name, imported![0].config, EMPTY_ADD_DRAFT)
    expect(draft.transport).toBe('sse')
    expect(isDraftComplete(draft)).toBe(true)
    expect(entryOfDraft(draft)).toEqual({ url, auth: 'oauth', transport: 'sse' })
  })

  it('preserves the explicit network intent for backend validation', () => {
    const imported = parseMcpImport(JSON.stringify({ mcpServers: { editor: { type: 'sse', url, network: 'windows' } } }))
    const draft = draftFromEntry(imported![0].name, imported![0].config, EMPTY_ADD_DRAFT)
    expect(entryOfDraft(draft)).toEqual({ url, transport: 'sse', network: 'windows' })
    expect(entryOfDraft({ ...draft, importedPolicy: { tools: { include: ['read'], resources: false, prompts: false } } }))
      .toEqual({ url, transport: 'sse', network: 'windows', tools: { include: ['read'], resources: false, prompts: false } })
    expect(entryOfDraft(draftFromEntry('editor', { url, network: 'auto' }, EMPTY_ADD_DRAFT))).toEqual({ url, network: 'auto' })
  })

  it('keeps the previous HTTP default and allows explicitly switching to SSE', () => {
    const draft = draftFromEntry('editor', { url }, EMPTY_ADD_DRAFT)
    expect(draft.transport).toBe('http')
    expect(entryOfDraft(draft)).toEqual({ url })
    expect(entryOfDraft({ ...draft, transport: 'sse' })).toEqual({ url, transport: 'sse' })
    expect(entryOfDraft({ ...draft, transport: 'stdio', command: 'example' })).toEqual({ command: 'example' })
  })
})
