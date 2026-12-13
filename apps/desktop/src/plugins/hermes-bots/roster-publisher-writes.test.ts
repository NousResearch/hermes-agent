// @vitest-environment jsdom
import type * as HermesSdk from '@hermes/plugin-sdk'
import { host, queryClient } from '@hermes/plugin-sdk'
import { afterEach, expect, it, vi } from 'vitest'

import { $botMeta, $lastRoster } from './data'
import type * as ProfileOps from './profile-ops'
import { startRosterPublisher } from './roster-publisher'
import { $botSections, moveBotsToSection } from './user-sections'

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return {
    ...sdk,
    host: {
      ...sdk.host,
      agents: vi.fn(),
      profileRoutes: vi.fn(async () => []),
      request: vi.fn(),
      requestProfile: vi.fn(),
      setWorkspaceOwnerLabel: vi.fn(),
      state: { ...sdk.host.state, connectionId: sdk.atom<string | null>('local'), gateway: sdk.atom('open') }
    }
  }
})
vi.mock('./profile-ops', async importOriginal => ({
  ...(await importOriginal<typeof ProfileOps>()),
  pullServerAvatars: vi.fn()
}))
vi.mock('./soul', () => ({ backfillMessagingProtocol: vi.fn() }))
vi.mock('./roster-actions', () => ({ trackInboundActivity: vi.fn() }))

type Meta = { sectionId?: string; sectionName?: string }

/** One gateway two desktops share: Ada on the "lab" machine, filed by id; every
 *  `profiles.configure` it receives is recorded as `<desktop> <section id>/<name>`. */
function sharedGateway() {
  const gateway = { meta: { sectionId: 's' } as Meta, revision: 1, desktop: 'A', writes: [] as string[] }
  // What the fleet union reports for Ada: a snapshot that can lag the gateway.
  let union: Meta | null = null
  const row = (meta: Meta) => ({
    name: 'ada',
    ui_meta: { 'hermes-bots': structuredClone(meta) },
    ui_meta_revisions: { 'hermes-bots': gateway.revision }
  })

  vi.mocked(host.request).mockImplementation(async () => ({ profiles: [{ name: 'default' }] }) as never)
  vi.mocked(host.agents).mockImplementation(
    async () =>
      ({
        agents: [
          {
            connectionId: 'lab',
            connectionKind: 'remote',
            profile: 'ada',
            profileMetadata: row(union ?? gateway.meta)
          },
          // Filed into a section nobody here knows by name.
          {
            connectionId: 'lab',
            connectionKind: 'remote',
            profile: 'stray',
            profileMetadata: { ui_meta: { 'hermes-bots': { sectionId: 'missing' } } }
          }
        ],
        sources: [{ connectionId: 'lab', reachable: true }]
      }) as never
  )
  vi.mocked(host.requestProfile).mockImplementation((async (_route: unknown, method: string, params: never) => {
    if (method === 'profiles.list') {
      return { profiles: [row(gateway.meta)] }
    }

    if (method === 'profiles.configure') {
      const next = (params as { ui_meta: Record<string, Meta> }).ui_meta['hermes-bots']!
      gateway.writes.push(`${gateway.desktop} ${next.sectionId}/${next.sectionName}`)
      gateway.meta = structuredClone(next)
      gateway.revision++

      return { applied: { ui_meta: true } }
    }

    throw new Error(method)
  }) as never)

  return {
    gateway,
    setUnion: (meta: Meta | null) => {
      union = meta
    }
  }
}

/** A desktop opening on the redesign: no Bots pane, only the headless publisher. */
async function openDesktop(desktop: string, gateway: { desktop: string }, sections: { id: string; name: string }[]) {
  gateway.desktop = desktop
  $botMeta.set({})
  $lastRoster.set([])
  queryClient.clear()
  $botSections.set(sections)
  const stop = startRosterPublisher()
  await vi.waitFor(() => expect($lastRoster.get().some(bot => bot.name === 'ada')).toBe(true))
  // Let any write a publish would start settle before counting.
  await new Promise(resolve => setTimeout(resolve, 50))

  return stop
}

afterEach(() => {
  queryClient.clear()
  $lastRoster.set([])
  $botMeta.set({})
  $botSections.set([])
  vi.clearAllMocks()
})

it('writes only the user’s own filing: no background publish writes a bot on either desktop', async () => {
  const { gateway, setUnion } = sharedGateway()

  // Desktop A knows section `s` as Research; Ada carries the id without a name. Its publish writes nothing.
  let stop = await openDesktop('A', gateway, [{ id: 's', name: 'Research' }])
  expect(gateway.writes).toEqual([])

  // The user files Ada on A: that one record is written, name and all.
  await moveBotsToSection(
    $lastRoster.get().filter(bot => bot.name === 'ada'),
    's'
  )
  expect(gateway.writes).toEqual(['A s/Research'])
  stop()

  // Desktop B knows `s` under another name and still sees the pre-move snapshot: it must not overwrite A.
  setUnion({ sectionId: 's' })
  stop = await openDesktop('B', gateway, [{ id: 's', name: 'Writing' }])
  await queryClient.refetchQueries()
  await new Promise(resolve => setTimeout(resolve, 50))
  stop()

  expect(gateway.writes).toEqual(['A s/Research'])
  expect(gateway.meta).toEqual({ sectionId: 's', sectionName: 'Research' })
  // The id nobody names stays unknown here: nothing rebuilt, nothing written to repair it.
  expect($botSections.get().map(section => section.id)).not.toContain('missing')
})
