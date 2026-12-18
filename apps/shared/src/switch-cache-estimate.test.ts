import { describe, expect, it } from 'vitest'

import { formatSwitchUsd, measuredSwitchPrefix, switchRewriteUsd } from './switch-cache-estimate'

const measured = { context_estimated: false, context_source: 'provider_usage', context_used: 4096, model: 'route-a' }

describe('measuredSwitchPrefix', () => {
  it('trusts only a provider measurement taken on the current model', () => {
    expect(measuredSwitchPrefix(measured, 'route-a')).toBe(4096)
    // A route change: the last size was measured on another model until a reply measures again.
    expect(measuredSwitchPrefix(measured, 'route-b')).toBeNull()
    // A compaction rewrote the transcript: the published size is an estimate.
    expect(
      measuredSwitchPrefix({ ...measured, context_estimated: true, context_source: 'compacted' }, 'route-a')
    ).toBeNull()
    expect(measuredSwitchPrefix({ ...measured, context_used: 10 }, 'route-a')).toBeNull()
  })
})

describe('switchRewriteUsd', () => {
  it('prices at the listed input rate and omits dollars when the target lists none', () => {
    expect(formatSwitchUsd(switchRewriteUsd(1024, '$3.00'))).toBe('~$0.0031')
    expect(formatSwitchUsd(switchRewriteUsd(4096, '$3.00'))).toBe('~$0.01')
    expect(formatSwitchUsd(switchRewriteUsd(400_000, '$3.00'))).toBe('~$1.20')
    expect(formatSwitchUsd(switchRewriteUsd(4096, ''))).toBe('')
    expect(formatSwitchUsd(switchRewriteUsd(4096, undefined))).toBe('')
    expect(formatSwitchUsd(switchRewriteUsd(4096, '', true))).toBe('$0.00')
  })
})
