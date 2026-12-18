import { afterEach, describe, expect, it } from 'vitest'

import { $activeGatewayProfile } from '@/store/profile'
import { $selectedStoredSessionId } from '@/store/session'

import { createComposerAttachmentScope } from './composer'
import {
  $mcpAppContextOffer,
  $mcpAppPanel,
  acceptMcpAppContextOffer,
  closeMcpAppPanel,
  type McpAppPanelBinding,
  offerMcpAppContext,
  openMcpAppPanel,
  watchMcpAppPanelAuthority
} from './mcp-app-panel'

const binding = (over: Partial<McpAppPanelBinding> = {}): McpAppPanelBinding => ({
  connectionId: null,
  profile: 'default',
  resourceUri: 'ui://notes/board',
  screenConnectionId: null,
  screenProfile: 'default',
  serverLabel: 'notes',
  sessionId: 'rt-a',
  storedId: 'chat-a',
  viewToken: 'tok-a',
  ...over
})

function onChat(storedId: string, profile = 'default') {
  $activeGatewayProfile.set(profile)
  $selectedStoredSessionId.set(storedId)
}

afterEach(() => {
  closeMcpAppPanel()
  onChat('chat-a')
})

describe('MCP App side panel authority', () => {
  it('stages an offer only after the user accepts it, once per view, as removable context', () => {
    onChat('chat-a')
    const scope = createComposerAttachmentScope()
    openMcpAppPanel(binding())

    expect(offerMcpAppContext('tok-a', 'row 3: ship Friday')).toBe(true)
    // An offer alone never reaches the composer.
    expect(scope.$attachments.get()).toEqual([])

    expect(acceptMcpAppContextOffer(scope)).toBe(true)
    offerMcpAppContext('tok-a', 'row 4: ship Monday')
    acceptMcpAppContextOffer(scope)

    const chips = scope.$attachments.get()
    expect(chips).toHaveLength(1)
    expect(chips[0]).toMatchObject({ detail: 'row 4: ship Monday', kind: 'context', label: 'notes' })
    expect(chips[0].refText).toContain('row 4: ship Monday')

    scope.remove(chips[0].id)
    expect(
      scope.$attachments
        .get()
        .map(a => a.refText)
        .filter(Boolean)
    ).toEqual([])
  })

  it('switching chat or agent closes the view and refuses its late offers', () => {
    const stop = watchMcpAppPanelAuthority()

    try {
      for (const leave of [() => onChat('chat-b'), () => onChat('chat-a', 'work')]) {
        onChat('chat-a')
        const scope = createComposerAttachmentScope()
        openMcpAppPanel(binding())
        offerMcpAppContext('tok-a', 'pending before the switch')

        leave()

        expect($mcpAppPanel.get()).toBeNull()
        expect($mcpAppContextOffer.get()).toBeNull()
        expect(offerMcpAppContext('tok-a', 'late post into the new chat')).toBe(false)
        expect(acceptMcpAppContextOffer(scope)).toBe(false)
        expect(scope.$attachments.get()).toEqual([])
      }
    } finally {
      stop()
    }
  })

  it('refuses an offer from a view other than the open one', () => {
    onChat('chat-a')
    openMcpAppPanel(binding())

    expect(offerMcpAppContext('tok-other', 'x')).toBe(false)
    expect($mcpAppContextOffer.get()).toBeNull()
  })
})
