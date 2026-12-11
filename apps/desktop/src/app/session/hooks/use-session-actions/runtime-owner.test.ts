// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $approvalModes, approvalModeForOwner } from '@/store/approval-mode'
import * as gateway from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'

import { applyRuntimeInfo } from './utils'

const modeOf = (connectionId: string, profile: string) => approvalModeForOwner({ connectionId, profile })

describe('applyRuntimeInfo approval mode owner scoping', () => {
  beforeEach(() => {
    $approvalModes.set({})
    $activeGatewayProfile.set('work')
  })

  it("files each runtime's mode under the agent that produced it, never the active one", () => {
    applyRuntimeInfo({ approval_mode: 'manual' })
    expect(modeOf('local', 'work')).toBe('manual')

    // A bot tile, a branch of a bot chat, an All-profiles resume, and a
    // same-named profile on another connection all report THEIR config.
    applyRuntimeInfo({ approval_mode: 'off' }, { foreground: false, owner: { connectionId: 'local', profile: 'bot' } })
    applyRuntimeInfo({ approval_mode: 'off' }, { owner: { connectionId: 'ssh-box', profile: 'work' } })

    expect(modeOf('local', 'work')).toBe('manual')
    expect(modeOf('local', 'bot')).toBe('off')
    expect(modeOf('ssh-box', 'work')).toBe('off')

    // A bare profile names no gateway, so it only reconciles the active agent.
    applyRuntimeInfo({ approval_mode: 'smart' }, { owner: 'bot' })
    expect(modeOf('local', 'bot')).toBe('off')

    applyRuntimeInfo({ approval_mode: 'off' }, { owner: { connectionId: 'local', profile: 'work' } })
    expect(modeOf('local', 'work')).toBe('off')

    // A remote override serves Desktop-side `research` as the backend's `default`: the mode is
    // that backend profile's, the name a tile's composer scope reads.
    applyRuntimeInfo(
      { approval_mode: 'manual' },
      { owner: { connectionId: 'box', profile: 'research', targetProfile: 'default' } }
    )
    expect(modeOf('box', 'default')).toBe('manual')
    expect(modeOf('box', 'research')).toBe('smart')

    // The active socket is (ssh-box, work); a bare 'work' owner dialled the local profile door.
    const primary = vi.spyOn(gateway, 'isActivePrimary').mockReturnValue(false)
    const connection = vi.spyOn(gateway, 'activeGatewayConnectionId').mockReturnValue('ssh-box')

    try {
      applyRuntimeInfo({ approval_mode: 'manual' })
      expect(modeOf('ssh-box', 'work')).toBe('manual')

      applyRuntimeInfo({ approval_mode: 'off' }, { owner: 'work' })
      expect(modeOf('ssh-box', 'work')).toBe('manual')
      expect(modeOf('local', 'work')).toBe('off')
    } finally {
      primary.mockRestore()
      connection.mockRestore()
    }
  })
})
