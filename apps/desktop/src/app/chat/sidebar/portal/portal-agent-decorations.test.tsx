import type * as PluginSdk from '@hermes/plugin-sdk'
import { act, cleanup, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type AgentDecorationContribution, SIDEBAR_AGENT_DECORATION_AREA } from '@/app/routes'
import { $pluginRecords } from '@/contrib/plugins-store'
import { registry } from '@/contrib/registry'
import { $lastRoster } from '@/plugins/hermes-bots/data'
import { completeDesktopBoot } from '@/store/boot'
import { $openConnectionSockets } from '@/store/connection-sockets'
import { $fleetRoster } from '@/store/fleet-roster'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { previewInterfaceMode } from '@/store/interface-mode'
import { $portalMachineOrder } from '@/store/portal-agent-order'
import { $connection, $gatewayState } from '@/store/session'
import {
  $unreadFinishedMarkers,
  $unseenBotReplies,
  ackStoredSessionId,
  markSessionUnreadFinished,
  ownerUnreadId,
  setBotChatUnreadOwners
} from '@/store/session-unread'
import { stubMenuDomApis } from '@/test/jsdom'

import { agentKey } from '../use-simplified-agents'

import { agent, groupsTree, installed, mount, source } from './portal-agent-groups.test-helpers'

vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)
vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof PluginSdk>()

  return { ...sdk, host: { ...sdk.host, requestProfile: async () => ({ profiles: [] }) } }
})
vi.mock('./portal-agent-screen', () => ({ AgentScreenRow: () => null }))

beforeEach(() => {
  completeDesktopBoot()
  stubMenuDomApis()
  previewInterfaceMode('advanced')
  $gatewayState.set('open')
  $connection.set({ connectionId: 'studio' } as never)
  $fleetRoster.set({
    agents: [installed('studio', 'default'), installed('lab', 'ops')],
    sources: [source('studio'), source('lab')]
  } as never)
  $portalMachineOrder.set(['studio', 'lab'])
})

afterEach(() => {
  cleanup()
  previewInterfaceMode(null)
  vi.restoreAllMocks()
  $lastRoster.set([])
  $fleetRoster.set(null)
  $portalMachineOrder.set([])
  $connection.set(null)
  $gatewayState.set('idle')
})

describe('expanded agent decorations', () => {
  const studio = { ...agent('studio', 'alias', 'Studio'), targetProfile: 'ops' }
  const lab = agent('lab', 'ops', 'Lab box')
  const owner = (connectionId: string, id = 'root', tip = 'tip') => ({
    connectionId,
    profile: 'ops',
    id,
    tip,
    alias: 'alias',
    focused: false,
    onStart: vi.fn(),
    onRead: vi.fn(),
    onRotate: vi.fn(),
    consumePolledFinish: () => false
  })
  const register = (attach: AgentDecorationContribution['attach']) =>
    registry.register({ area: SIDEBAR_AGENT_DECORATION_AREA, id: 'test-decoration', data: { attach } })
  const paint = { target: 'border', tint: '#11bb66' } as const
  const roster = (id = 'root', tip = 'tip') =>
    $lastRoster.set(
      [studio, lab].map(row => ({
        canonical_session: { id, resolved_id: tip },
        connectionId: row.connectionId!,
        name: row.profile,
        remoteSource: true,
        sourceReachable: true,
        sourceScoped: true,
        targetProfile: 'ops'
      }))
    )
  const reply = (connectionId: string) => {
    markSessionUnreadFinished('root', 'ops', connectionId)
    $unseenBotReplies.set({ ...$unseenBotReplies.get(), [ownerUnreadId('root', 'ops', connectionId)]: true })
  }
  const original = $openConnectionSockets.get()
  beforeEach(() => {
    $pluginRecords.set({ 'hermes-bots': { id: 'hermes-bots', kind: 'bundled', name: 'Bot Mode', status: 'loaded' } })
    roster()
    $openConnectionSockets.set(new Set(['studio', 'lab']))
    setBotChatUnreadOwners([owner('studio'), owner('lab')])
  })
  afterEach(() => {
    $pluginRecords.set({})
    $unseenBotReplies.set({})
    setBotChatUnreadOwners([])
    $unreadFinishedMarkers.set({})
    $openConnectionSockets.set(original)
  })

  it('distinguishes a restored mark from edges, even for identical root ids and aliased profiles', () => {
    const change = vi.fn()
    const attach = vi.fn<AgentDecorationContribution['attach']>((snapshot, update) => {
      expect(Object.isFrozen(snapshot)).toBe(true)
      const draw = (unread: boolean) => update(unread ? paint : null)
      draw(snapshot.unread)
      return {
        onChange: unread => {
          change(snapshot.connectionId, unread)
          draw(unread)
        },
        dispose: vi.fn()
      }
    })
    reply('studio')
    const off = register(attach)
    try {
      const { container } = mount([studio, lab])
      expect(attach.mock.calls.map(([snapshot]) => snapshot)).toEqual([
        { connectionId: 'studio', profile: 'ops', unread: true },
        { connectionId: 'lab', profile: 'ops', unread: false }
      ])
      const painted = () => container.querySelectorAll('.portal-agent-decoration')
      expect(painted()).toHaveLength(1)
      expect(painted()[0]?.getAttribute('aria-hidden')).toBe('true')
      act(() => {
        reply('studio')
        markSessionUnreadFinished('side-chat', 'ops', 'studio')
        markSessionUnreadFinished('root', 'alias', 'lab')
        roster('root', 'rotated')
        setBotChatUnreadOwners([owner('studio', 'root', 'rotated'), owner('lab')])
      })
      expect(attach).toHaveBeenCalledTimes(2)
      expect(change).not.toHaveBeenCalled()
      act(() => {
        markSessionUnreadFinished('root', 'ops', 'lab')
      })
      expect(change).not.toHaveBeenCalled()
      act(() => reply('lab'))
      expect(screen.getByRole('button', { name: 'ops, Unread' })).toBeTruthy()
      expect(painted()).toHaveLength(2)
      act(() => {
        ackStoredSessionId('root', 'ops', 'studio')
      })
      expect(change.mock.calls).toEqual([
        ['lab', true],
        ['studio', false]
      ])
      expect(painted()).toHaveLength(1)
    } finally {
      act(off)
    }
  })

  it('retires the decoration when the card loses Bot Mode or its canonical roster row', () => {
    const dispose = vi.fn()
    const change = vi.fn()
    const attach = vi.fn<AgentDecorationContribution['attach']>((_, update) => {
      update(paint)
      return { onChange: change, dispose }
    })
    const off = register(attach)
    const loaded = $pluginRecords.get()
    try {
      const { container } = mount([lab])
      const layer = () => container.querySelector('.portal-agent-decoration')
      expect(layer()).not.toBeNull()
      act(() => {
        $pluginRecords.set({})
        reply('lab')
      })
      expect(layer()).toBeNull()
      expect(dispose).toHaveBeenCalledTimes(1)
      act(() => $pluginRecords.set(loaded))
      expect(attach.mock.calls[1]?.[0].unread).toBe(true)
      act(() => $lastRoster.set([]))
      expect(layer()).toBeNull()
      expect(dispose).toHaveBeenCalledTimes(2)
      expect(change).not.toHaveBeenCalled()
    } finally {
      act(off)
    }
  })

  it('uses the window gateway for its own agent and retires the attachment before another edge', () => {
    const previous = $primaryGatewayRoute.get()
    const dispose = vi.fn()
    const change = vi.fn()
    const attach = vi.fn<AgentDecorationContribution['attach']>((snapshot, update) => {
      update(snapshot.unread ? paint : null)
      return { onChange: change, dispose }
    })
    const off = register(attach)
    try {
      $primaryGatewayRoute.set({ connectionId: 'studio', mode: 'remote' })
      $gatewayState.set('closed')
      // A secondary socket must not stand in for the closed window gateway.
      const { container, unmount } = mount([studio])
      const layer = () => container.querySelector('.portal-agent-decoration')
      expect(attach).not.toHaveBeenCalled()
      act(() => {
        $openConnectionSockets.set(new Set())
        $gatewayState.set('open')
      })
      expect(attach.mock.calls[0]?.[0].unread).toBe(false)
      act(() => {
        $gatewayState.set('closed')
        reply('studio')
      })
      expect(change).not.toHaveBeenCalled()
      expect(dispose).toHaveBeenCalledTimes(1)
      act(() => $gatewayState.set('open'))
      expect(attach.mock.calls[1]?.[0].unread).toBe(true)
      expect(layer()).not.toBeNull()
      act(() => attach.mock.calls[0]?.[1](null))
      expect(layer()).not.toBeNull()
      unmount()
      expect(dispose).toHaveBeenCalledTimes(2)
      act(() => {
        ackStoredSessionId('root', 'ops', 'studio')
      })
      expect(change).not.toHaveBeenCalled()
    } finally {
      act(() => {
        off()
        $primaryGatewayRoute.set(previous)
      })
    }
  })

  it('revokes a replaced registration and confines invalid paint and callback failures to their layer', () => {
    const error = vi.spyOn(console, 'error').mockImplementation(() => {})
    const dispose = vi.fn()
    const stale = vi.fn()
    let off = register((_, update) => {
      update(paint)
      return { onChange: stale, dispose }
    })
    try {
      const { container } = mount([lab])
      const layer = () => container.querySelector('.portal-agent-decoration')
      expect(layer()).not.toBeNull()
      const failed = vi.fn()
      act(() => {
        off()
        reply('lab')
        off = register((_, update) => {
          update({ ...paint, tint: 'url(invalid)' })
          return {
            onChange: () => {
              update({ ...paint, target: 'fill' })
              throw new Error('bad plugin')
            },
            dispose: failed
          }
        })
      })
      expect(stale).not.toHaveBeenCalled()
      expect(dispose).toHaveBeenCalledTimes(1)
      expect(layer()).toBeNull()
      act(() => {
        ackStoredSessionId('root', 'ops', 'lab')
      })
      expect(error).toHaveBeenCalledOnce()
      expect(failed).toHaveBeenCalledOnce()
      expect(layer()).toBeNull()
      expect(container.querySelector('.portal-agent-chat')).not.toBeNull()
    } finally {
      act(off)
    }
  })

  it('retires old paints and starts with a snapshot on collapse, root change, owner loss, disconnect and unload', () => {
    const dispose = vi.fn()
    const change = vi.fn()
    const attach = vi.fn<AgentDecorationContribution['attach']>((_, update) => {
      update({ ...paint, target: 'avatar', pulseMs: 2, intensity: 3 })
      return { onChange: change, dispose }
    })
    const off = register(attach)
    const { container, rerender } = mount([lab])
    const layer = () => container.querySelector<HTMLElement>('.portal-agent-decoration')
    expect(layer()?.style.animationDuration).toBe('750ms')
    expect(layer()?.style.opacity).toBe('1')
    rerender(groupsTree([lab], { [agentKey(lab)]: false }))
    expect(layer()).toBeNull()
    act(() => {
      reply('lab')
    })
    rerender(groupsTree([lab]))
    expect(attach.mock.calls[1]?.[0].unread).toBe(true)
    act(() => {
      setBotChatUnreadOwners([owner('lab', 'new')])
    })
    expect(layer()).toBeNull()
    act(() => roster('new'))
    expect(attach.mock.calls[2]?.[0].unread).toBe(false)
    act(() => {
      attach.mock.calls[1]?.[1](null)
    })
    expect(layer()).not.toBeNull()
    act(() => {
      setBotChatUnreadOwners([owner('lab'), owner('lab', 'new')])
    })
    expect(layer()).toBeNull()
    act(() => {
      roster()
      setBotChatUnreadOwners([owner('lab')])
    })
    act(() => {
      $openConnectionSockets.set(new Set())
      ackStoredSessionId('root', 'ops', 'lab')
    })
    expect(layer()).toBeNull()
    act(() => {
      $openConnectionSockets.set(new Set(['lab']))
    })
    expect(layer()).not.toBeNull()
    act(off)
    expect(layer()).toBeNull()
    expect(dispose).toHaveBeenCalledTimes(5)
    expect(change).not.toHaveBeenCalled()
  })
})
