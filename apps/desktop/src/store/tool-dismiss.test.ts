import { describe, expect, it } from 'vitest'

import { $toolRowDismissed, dismissToolRow } from './tool-dismiss'

describe('$toolRowDismissed cache', () => {
  it('keeps identity while a row listens and releases it once the row unmounts', () => {
    const rows = Array.from({ length: 200 }, (_, index) => `tool-row:${index}`)
    const mounted = rows.map(id => $toolRowDismissed(id))
    const unsubscribers = mounted.map(atom => atom.subscribe(() => undefined))

    expect(rows.filter((id, index) => $toolRowDismissed(id) === mounted[index])).toHaveLength(200)
    unsubscribers.forEach(unsubscribe => unsubscribe())

    // Every rendered tool call used to pin its atom for the app's lifetime.
    expect(rows.filter((id, index) => $toolRowDismissed(id) === mounted[index])).toHaveLength(0)

    dismissToolRow('tool-row:0')
    expect($toolRowDismissed('tool-row:0').get()).toBe(true)
  })
})
