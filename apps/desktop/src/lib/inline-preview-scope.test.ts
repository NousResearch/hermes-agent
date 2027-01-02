import { describe, expect, it } from 'vitest'

import type { SessionOwnerScope } from '@/store/session-request-router'

import { inlinePreviewFileScope } from './inline-preview-scope'

const ownerOf = (owner: SessionOwnerScope) => async () => owner

describe('inlinePreviewFileScope', () => {
  it('names the chat and the connection and backend profile that own it', async () => {
    expect(
      await inlinePreviewFileScope(
        'sess-1',
        null,
        ownerOf({ connectionId: 'other-machine', profile: 'desktop-name', targetProfile: 'backend-name' })
      )
    ).toEqual({ owner: { connectionId: 'other-machine', profile: 'backend-name' }, sessionId: 'sess-1' })
    expect(await inlinePreviewFileScope('sess-1', null, ownerOf('default'))).toEqual({
      owner: { profile: 'default' },
      sessionId: 'sess-1'
    })
  })

  it('still names the chat when its owner is unknown or cannot be looked up', async () => {
    const offline = async () => {
      throw new Error('registry offline')
    }

    expect(await inlinePreviewFileScope('sess-1', null, ownerOf(undefined))).toEqual({ sessionId: 'sess-1' })
    expect(await inlinePreviewFileScope('sess-1', null, offline)).toEqual({ sessionId: 'sess-1' })
    expect(await inlinePreviewFileScope(null, 'rt-1', ownerOf(undefined))).toEqual({ sessionId: 'rt-1' })
  })
})
