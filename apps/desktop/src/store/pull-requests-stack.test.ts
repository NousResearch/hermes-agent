import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesPrStack, HermesPrStackResult } from '@/global'

const prStack = vi.fn<(repoPath: string, number: number) => Promise<HermesPrStackResult>>()

vi.mock('@/lib/desktop-git', () => ({
  desktopGit: () => ({ review: { prStack } }),
  desktopGitFor: () => undefined
}))

const { $primaryGatewayGeneration, bumpPrimaryGatewayGeneration } = await import('@/store/gateway-primary-route')
const { $prStacks, prStackKey, refreshPrStack } = await import('@/store/pull-requests')

const stackOf = (title: string): HermesPrStack => ({
  ambiguousParents: [],
  chain: [
    { base: 'main', branch: 'a', draft: false, headRepo: 'R', number: 1, state: 'open', title, url: 'u1' },
    { base: 'a', branch: 'b', draft: false, headRepo: 'R', number: 2, state: 'open', title, url: 'u2' }
  ],
  children: [],
  focus: 2,
  root: 'main',
  truncated: false
})

let repo = 0

describe('refreshPrStack', () => {
  beforeEach(() => {
    prStack.mockReset()
    repo += 1
  })

  it('asks again after a failed ask, and again inside the TTL once the PR is retargeted', async () => {
    const root = `/repo${repo}`
    prStack.mockRejectedValueOnce(new Error('gh failed'))
    await refreshPrStack(root, 2, 'a\u0000open')
    expect($prStacks.get()[prStackKey(root, 2)]).toBeUndefined()

    prStack.mockResolvedValueOnce({ ghReady: true, stack: stackOf('first') })
    await refreshPrStack(root, 2, 'a\u0000open')
    expect($prStacks.get()[prStackKey(root, 2)]?.chain[0].title).toBe('first')

    // Same metadata inside the TTL: no new request. A new base: asked at once.
    await refreshPrStack(root, 2, 'a\u0000open')
    prStack.mockResolvedValueOnce({ ghReady: true, stack: stackOf('restacked') })
    await refreshPrStack(root, 2, 'main\u0000open')
    expect(prStack).toHaveBeenCalledTimes(3)
    expect($prStacks.get()[prStackKey(root, 2)]?.chain[0].title).toBe('restacked')
  })

  it('keeps a complete answer over a partial one and asks again after a partial one', async () => {
    const root = `/repo${repo}`
    const partialOf = (title: string): HermesPrStack => ({ ...stackOf(title), partial: true, truncated: true })

    // Nothing shown yet: a partial answer is shown, but not cached, so the next open asks again.
    prStack.mockResolvedValueOnce({ ghReady: true, stack: partialOf('partial first') })
    await refreshPrStack(root, 2, 'a\u0000open')
    expect($prStacks.get()[prStackKey(root, 2)]?.partial).toBe(true)

    prStack.mockResolvedValueOnce({ ghReady: true, stack: stackOf('complete') })
    await refreshPrStack(root, 2, 'a\u0000open')
    expect(prStack).toHaveBeenCalledTimes(2)
    expect($prStacks.get()[prStackKey(root, 2)]?.chain[0].title).toBe('complete')

    // Past the TTL, a partial walk for the same PR metadata never shrinks the complete one...
    const now = Date.now()
    const clock = vi.spyOn(Date, 'now').mockReturnValue(now + 86_400_000)
    prStack.mockResolvedValueOnce({ ghReady: true, stack: partialOf('rate limited') })
    await refreshPrStack(root, 2, 'a\u0000open')
    expect(prStack).toHaveBeenCalledTimes(3)
    expect($prStacks.get()[prStackKey(root, 2)]?.chain[0].title).toBe('complete')

    // ...but a retargeted PR's partial walk is newer truth than the old complete one.
    prStack.mockResolvedValueOnce({ ghReady: true, stack: partialOf('retargeted') })
    await refreshPrStack(root, 2, 'main\u0000open')
    expect($prStacks.get()[prStackKey(root, 2)]?.chain[0].title).toBe('retargeted')
    clock.mockRestore()
  })

  it("never shows another gateway's stack: a late answer is dropped and the old one is unreachable", async () => {
    const root = `/repo${repo}`
    prStack.mockResolvedValueOnce({ ghReady: true, stack: stackOf('gateway A') })
    await refreshPrStack(root, 2)
    expect($prStacks.get()[prStackKey(root, 2)]?.chain[0].title).toBe('gateway A')

    let answer: (value: HermesPrStackResult) => void = () => {}
    prStack.mockReturnValueOnce(new Promise(resolve => (answer = resolve)))
    const before = $primaryGatewayGeneration.get()
    bumpPrimaryGatewayGeneration()
    // Same path and PR number on the new gateway: nothing cached for it yet.
    expect($prStacks.get()[prStackKey(root, 2)]).toBeUndefined()

    const late = refreshPrStack(root, 2)
    bumpPrimaryGatewayGeneration()
    answer({ ghReady: true, stack: stackOf('late') })
    await late
    expect($primaryGatewayGeneration.get()).toBe(before + 2)
    expect(Object.values($prStacks.get()).some(stack => stack?.chain[0].title === 'late')).toBe(false)
  })
})
