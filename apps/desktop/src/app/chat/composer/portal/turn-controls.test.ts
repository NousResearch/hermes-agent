import { expect, it } from 'vitest'

import { portalTurnControls } from './turn-controls'

const draft = {
  busyAction: 'interrupt',
  canSteer: true,
  cardWaiting: false,
  editingQueued: false,
  hasText: true,
  isSteerableText: true,
  replyPaused: false
} as const

it('names what sending this draft does, and never offers a second way out for a draft that has only one', () => {
  expect(portalTurnControls(draft)).toEqual({ busyAction: 'interrupt', canSteer: true, cardWaiting: false })
  expect(portalTurnControls({ ...draft, replyPaused: true })).toMatchObject({ busyAction: 'queue', canSteer: false })
  expect(portalTurnControls({ ...draft, busyAction: 'queue', isSteerableText: false }).busyAction).toBe('send')
  expect(portalTurnControls({ ...draft, editingQueued: true })).toEqual({
    busyAction: 'send',
    canSteer: false,
    cardWaiting: true
  })
})
