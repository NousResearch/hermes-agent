import { atom, type WritableAtom } from 'nanostores'
import { beforeEach, describe, expect, it, vi } from 'vitest'

// The click handler on its own; the lookup is a deferred answer the test releases in any order.
const lookups = vi.hoisted(() => ({
  pending: [] as { reject: (error: unknown) => void; resolve: (value: unknown) => void }[]
}))

const openCronRun = vi.hoisted(() => vi.fn())
const notify = vi.hoisted(() => vi.fn())

vi.mock('@/i18n', () => ({ translateNow: (key: string) => key }))
vi.mock('@/store/inbox', () => ({
  markInboxItemReadOnceDisplayed: vi.fn(),
  resolveInboxAlert: vi.fn(
    (notifyId: string | undefined) =>
      new Promise((resolve, reject) => (notifyId ? lookups.pending.push({ reject, resolve }) : resolve(null)))
  )
}))
vi.mock('@/store/notifications', () => ({ notify, notifyError: vi.fn() }))
vi.mock('@/store/connections', () => ({ $activeConnectionId: atom<null | string>('local') }))
vi.mock('@/store/profile', () => ({ $activeGatewayProfile: atom('default') }))
vi.mock('@/store/session', () => ({
  $selectedStoredSessionId: atom<null | string>(null),
  forgetSessionOwnerHintsForSession: vi.fn(),
  requestSessionResume: vi.fn()
}))
vi.mock('../cron/open-cron-run', () => ({ openCronRun }))
vi.mock('../session-owner-focus', () => ({ resolveNotificationFocusAction: () => ({ kind: 'open' }), runNotificationFocusAction: vi.fn() }))
vi.mock('../routes', () => ({ INBOX_ROUTE: '/inbox' }))

import { $activeGatewayProfile } from '@/store/profile'
import { $selectedStoredSessionId } from '@/store/session'
import { noteUserSessionOpen } from '@/store/session-open-intent'

import { openInboxAlert, supersedeInboxAlertOpens } from './open-inbox-alert'

const profile = $activeGatewayProfile as WritableAtom<string>
const selected = $selectedStoredSessionId as WritableAtom<null | string>

const result = (id: string) => ({
  item: { delivered_at: 1, job_id: 'j', job_name: 'J', preview: 'p', running: false, session_id: id, unread: true },
  kind: 'open',
  profile: 'default'
})

const opened = () => openCronRun.mock.calls.map(([run]) => (run as { id: string }).id)

beforeEach(() => {
  lookups.pending = []
  openCronRun.mockClear()
  notify.mockClear()
  profile.set('default')
  selected.set(null)
})

describe('a late Inbox alert answer never replaces a newer choice (PR #170300 review 4929813696)', () => {
  it('opens the result when nothing newer happened while the gateway answered', async () => {
    const navigate = vi.fn()
    const click = openInboxAlert('inbox:n:1', navigate)

    lookups.pending[0].resolve(result('a'))
    expect(await click).toBe(true)
    expect(opened()).toEqual(['a'])
  })

  it('two clicks answered in reverse order leave the last one clicked open', async () => {
    const navigate = vi.fn()
    const first = openInboxAlert('inbox:n:1', navigate)
    const second = openInboxAlert('inbox:n:2', navigate)

    lookups.pending[1].resolve(result('b'))
    await second
    lookups.pending[0].resolve(result('a'))
    await first
    expect(opened()).toEqual(['b'])
  })

  it.each([
    ['another chat opened', (n: number) => noteUserSessionOpen(`other-${n}`)],
    ['the same chat opened again', () => noteUserSessionOpen('a')],
    ['another chat selected by route', (n: number) => selected.set(`other-${n}`)],
    ['an agent switch', (n: number) => profile.set(`other-${n}`)],
    ['a batch alert clicked', () => supersedeInboxAlertOpens()]
  ])('drops the answer after %s, neither opening it nor landing on the Inbox', async (_name, newer) => {
    const navigate = vi.fn()
    const click = openInboxAlert('inbox:n:1', navigate)

    newer(1)
    lookups.pending[0].resolve(result('a'))
    expect(await click).toBe(true)
    lookups.pending.splice(0)
    expect(opened()).toEqual([])
    expect(navigate).not.toHaveBeenCalled()
    expect(notify).not.toHaveBeenCalled()

    // A refusal (another owner) after a newer choice is dropped too.
    const refused = openInboxAlert('inbox:n:3', navigate)
    newer(2)
    lookups.pending[0].resolve({ kind: 'inbox', profile: 'default', reason: 'otherOwner' })
    await refused
    expect(navigate).not.toHaveBeenCalled()
  })

  it('a rejected lookup lands on the Inbox only while it is still the newest intent', async () => {
    const navigate = vi.fn()
    const stale = openInboxAlert('inbox:n:1', navigate)
    const current = openInboxAlert('inbox:n:2', navigate)

    lookups.pending[0].reject(new Error('socket closed'))
    expect(await stale).toBe(true)
    expect(navigate).not.toHaveBeenCalled()

    lookups.pending[1].reject(new Error('socket closed'))
    expect(await current).toBe(true)
    expect(navigate).toHaveBeenCalledWith('/inbox')
    expect(notify).toHaveBeenCalledTimes(1)
    expect(opened()).toEqual([])
  })
})
