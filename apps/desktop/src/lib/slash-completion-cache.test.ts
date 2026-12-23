import { afterEach, describe, expect, it } from 'vitest'

import { queryClient } from '@/lib/query-client'

import {
  cachedPathCompletion,
  cachedSlashCompletion,
  hasCachedPathCompletion,
  hasCachedSlashCompletion,
  invalidateSlashCompletions,
  peekCachedSlashCompletion
} from './slash-completion-cache'

afterEach(() => {
  queryClient.clear()
})

describe('slash and path completion cache invalidation', () => {
  it('reports slash completions as uncached after invalidation even within TTL', async () => {
    await cachedSlashCompletion('catalog:a', async () => ({ commands: ['help'] }))

    expect(hasCachedSlashCompletion('catalog:a')).toBe(true)
    expect(peekCachedSlashCompletion('catalog:a')).toEqual({ commands: ['help'] })

    invalidateSlashCompletions()

    expect(hasCachedSlashCompletion('catalog:a')).toBe(false)
    expect(peekCachedSlashCompletion('catalog:a')).toBeUndefined()
  })

  it('reports path completions as uncached after query invalidation even within TTL', async () => {
    await cachedPathCompletion('path:a', async () => ['src/index.ts'])
    expect(hasCachedPathCompletion('path:a')).toBe(true)

    await queryClient.invalidateQueries({ queryKey: ['path-completions'] })
    expect(hasCachedPathCompletion('path:a')).toBe(false)
  })
})
