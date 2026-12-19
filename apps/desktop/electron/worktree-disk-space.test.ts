import { describe, expect, it } from 'vitest'

import { checkWorktreeSpace } from './worktree-disk-space'

const GB = 1024 ** 3

const lsTree =
  '100644 blob aaa     1000\tREADME.md\n160000 commit bbb       -\tvendor/sub\n100644 blob ccc  2000\tsrc/a.ts\n'

const check = (free: null | number, minFreeGb = 2) =>
  checkWorktreeSpace('/repo', minFreeGb, { freeBytes: async () => free, lsTree: async () => lsTree })

describe('checkWorktreeSpace', () => {
  it('needs floor + 2 x the HEAD checkout without fetching, passes when free space is unknown or the floor is 0', async () => {
    const need = 2 * GB + 2 * 3000

    expect(await check(need)).toBeNull()
    expect(await check(need - 1)).toEqual({
      code: 'worktree_low_disk',
      message: expect.stringContaining('/repo'),
      path: '/repo',
      free_bytes: need - 1,
      need_bytes: need,
      checkout_bytes: 3000,
      floor_bytes: 2 * GB
    })
    expect(await check(null)).toBeNull()
    expect(await check(0, 0)).toBeNull()

    // Sizing never fetches: below the floor it does not list, a blob a partial clone lacks counts at the mean.
    const listed: string[] = []
    const partial = `${lsTree}100644 blob ddd     BAD\tlazy.bin\n`

    const probe = (free: number) => ({
      freeBytes: async () => free,
      lsTree: async () => {
        listed.push('ls-tree')

        return partial
      }
    })

    expect((await checkWorktreeSpace('/repo', 2, probe(2 * GB - 1)))?.checkout_bytes).toBe(0)
    expect(listed).toEqual([])
    expect((await checkWorktreeSpace('/repo', 2, probe(2 * GB)))?.checkout_bytes).toBe(3000 + 1500)
  })
})
