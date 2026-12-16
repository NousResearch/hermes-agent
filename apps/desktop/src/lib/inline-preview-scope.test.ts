import { describe, expect, it } from 'vitest'

import type { SessionOwnerScope } from '@/store/session-request-router'

import { inlinePreviewFileScope } from './inline-preview-scope'

const ownerOf = (owner: SessionOwnerScope) => async () => owner

describe('inlinePreviewFileScope', () => {
  it('names the chat and the gateway connection that owns it', async () => {
    const scope = await inlinePreviewFileScope(
      'sess-1',
      null,
      ownerOf({ connectionId: 'other-machine', mode: 'remote', profile: 'default' })
    )

    expect(scope).toEqual({
      sessionId: 'sess-1',
      owner: { connectionId: 'other-machine', profile: 'default' }
    })
  })

  it('uses the route target profile when the route serves a different backend profile', async () => {
    const scope = await inlinePreviewFileScope(
      'sess-1',
      null,
      ownerOf({ connectionId: 'other-machine', profile: 'desktop-name', targetProfile: 'backend-name' })
    )

    expect(scope?.owner).toEqual({ connectionId: 'other-machine', profile: 'backend-name' })
  })

  it('keeps a profile-only owner (this computer) without inventing a connection id', async () => {
    const scope = await inlinePreviewFileScope('sess-1', null, ownerOf('default'))

    expect(scope).toEqual({ sessionId: 'sess-1', owner: { profile: 'default' } })
  })

  it('still names the chat when the owner cannot be resolved', async () => {
    expect(await inlinePreviewFileScope('sess-1', null, ownerOf(undefined))).toEqual({ sessionId: 'sess-1' })
  })

  it('falls back to the chat id when resolution throws, never to the window', async () => {
    const scope = await inlinePreviewFileScope('sess-1', null, async () => {
      throw new Error('registry offline')
    })

    expect(scope).toEqual({ sessionId: 'sess-1' })
  })

  it('names the live runtime session for a chat that is not stored yet', async () => {
    expect(await inlinePreviewFileScope(null, 'rt-1', ownerOf(undefined))).toEqual({ sessionId: 'rt-1' })
  })

  it('names nothing for a draft with neither id', async () => {
    expect(await inlinePreviewFileScope(null, null, ownerOf(undefined))).toBeUndefined()
  })
})
