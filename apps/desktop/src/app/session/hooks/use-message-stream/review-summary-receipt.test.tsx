import { act } from '@testing-library/react'
import { expect, it } from 'vitest'

import { chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import type { SessionMessage } from '@/types/hermes'
import { renderMessageStream } from './test-harness'

it('uses the same receipt identity and content for live event, replay and cold hydration', () => {
  const stream = renderMessageStream('review-session')
  const text = "💾 Self-improvement review: Skill 'canary' patched"
  const payload = { text, review_id: 'receipt-a', row_id: 3, timestamp: 103, stored_session_id: 'review-session' }
  act(() => {
    stream.handleEvent({ type: 'review.summary', session_id: 'review-session', payload })
    stream.handleEvent({ type: 'review.summary', session_id: 'review-session', payload })
  })
  const messages = stream.state('review-session').messages
  expect(messages).toHaveLength(1)
  const stored: SessionMessage = { id: 3, role: 'system', content: text, timestamp: 103,
    display_kind: 'review_summary', display_metadata: { review_id: 'receipt-a' } }
  const cold = toChatMessages([stored])
  expect(cold).toHaveLength(1)
  expect(cold[0].id).toBe(messages[0].id)
  expect(cold[0].rowId).toBe(messages[0].rowId)
  expect(chatMessageText(cold[0])).toBe(chatMessageText(messages[0]))
  expect(cold[0].timestamp).toBe(messages[0].timestamp)
  const both = toChatMessages([stored, { ...stored, id: 4, display_metadata: { review_id: 'receipt-b' } }])
  expect(both).toHaveLength(2)
  expect(both[0].id).not.toBe(both[1].id)
})

it('does not draw a late durable receipt in the successor stored chat on the same runtime', () => {
  const stream = renderMessageStream('runtime', {
    states: new Map([['runtime', { ...createClientSessionState(), storedSessionId: 'successor' }]])
  })
  act(() => stream.handleEvent({ type: 'review.summary', session_id: 'runtime',
    payload: { text: 'Old review', review_id: 'old', stored_session_id: 'origin', timestamp: 103, row_id: 3 } }))
  expect(stream.state('runtime').messages).toEqual([])
})

it('marks a same-id foreign source unread without drawing it into the focused owner', async () => {
  const { $unreadFinishedMarkers, ownerUnreadId } = await import('@/store/session-unread')
  $unreadFinishedMarkers.set({})
  const stream = renderMessageStream('runtime', {
    states: new Map([['runtime', { ...createClientSessionState('same-id'), owner: { connectionId: 'local', profile: 'A' } }]])
  })
  act(() => stream.handleEvent({ type: 'review.summary', session_id: 'runtime', connectionId: 'other', profile: 'B',
    payload: { text: 'Foreign receipt', review_id: 'foreign', stored_session_id: 'same-id', timestamp: 103, row_id: 3 } }))
  expect(stream.state('runtime').messages).toEqual([])
  expect($unreadFinishedMarkers.get().B).toContain(ownerUnreadId('same-id', 'B', 'other'))
  expect($unreadFinishedMarkers.get().A).toBeUndefined()
  $unreadFinishedMarkers.set({})
})

it('never draws an unowned structured receipt or marks a failed predecessor write unread', async () => {
  const { $unreadFinishedMarkers } = await import('@/store/session-unread')
  $unreadFinishedMarkers.set({})
  const stream = renderMessageStream('runtime', {
    activeGatewayProfile: 'A',
    states: new Map([['runtime', { ...createClientSessionState('successor'), owner: { connectionId: 'local', profile: 'A' } }]])
  })
  act(() => {
    stream.handleEvent({ type: 'review.summary', session_id: 'runtime',
      payload: { text: 'Owner unknown', review_id: 'unknown', persisted: false } })
    stream.handleEvent({ type: 'review.summary', session_id: 'runtime', connectionId: 'local', profile: 'A',
      payload: { text: 'Failed old receipt', review_id: 'old', stored_session_id: 'origin', persisted: false } })
  })
  expect(stream.state('runtime').messages).toEqual([])
  expect($unreadFinishedMarkers.get().A).toBeUndefined()
  // Live delivery to the proven current owner is still useful if storage failed.
  const { $primaryGatewayRoute } = await import('@/store/gateway-primary-route')
  const { $activeGatewayProfile } = await import('@/store/profile')
  const initialRoute = $primaryGatewayRoute.get()
  const initialProfile = $activeGatewayProfile.get()
  try {
    $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
    $activeGatewayProfile.set('A')
    act(() => stream.handleEvent({ type: 'review.summary', session_id: 'runtime', connectionId: 'local', profile: 'A',
      payload: { text: 'Current review', review_id: 'current', stored_session_id: 'successor', persisted: false } }))
    expect(stream.state('runtime').messages).toHaveLength(1)
  } finally {
    $primaryGatewayRoute.set(initialRoute)
    $activeGatewayProfile.set(initialProfile)
  }
})
