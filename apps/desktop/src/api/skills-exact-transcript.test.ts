import { expect, it, vi } from 'vitest'

const hermesApi = vi.hoisted(() => vi.fn(async () => ({ exact: true, messages: [], session_id: 'chat-a' })))

vi.mock('./client', () => ({
  capabilityScoped: (owner?: { profile?: null | string }) => ({ profile: owner?.profile ?? undefined }),
  hermesApi,
  profileScoped: (profile?: string) => ({ profile })
}))

import { getExactSessionTranscript } from './skills'

it('reads a memory source chat as text only: bounded tool results, no inline image data', async () => {
  await getExactSessionTranscript('chat-a', { connectionId: 'conn-a', profile: 'p1' })

  const [request] = hermesApi.mock.calls[0] as unknown as [{ path: string }]
  const query = new URL(request.path, 'http://owner').searchParams

  expect(query.get('exact')).toBe('true')
  expect(query.get('inline_images')).toBe('false')
  expect(Number(query.get('tool_preview_chars'))).toBeGreaterThan(0)
})
