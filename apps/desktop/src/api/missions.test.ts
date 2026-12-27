import { beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('./client', async importOriginal => {
  const actual = await importOriginal<typeof import('./client')>()
  return { ...actual, hermesApi: vi.fn() }
})

const client = await import('./client')
const missions = await import('./missions')

const hermesApi = vi.mocked(client.hermesApi)

beforeEach(() => {
  vi.clearAllMocks()
  hermesApi.mockResolvedValue({} as never)
  client.setApiRequestProfile(null)
})

describe('missions api profile scoping (ambient profile tag)', () => {
  it('tags every missions call — reads, session reads and all mutations — with the ambient profile', async () => {
    client.setApiRequestProfile('work')
    await missions.listMissions()
    await missions.getMission('m1')
    await missions.getMissionSessions('m1')
    await missions.getMissionTranscript('m1', 's1')
    await missions.postMissionInbox('m1', 'hello')
    await missions.postMissionEscalation('m1', 'approve', null)
    await missions.pauseMission('m1')
    await missions.resumeMission('m1', 'tok')
    await missions.sleepMission('m1')
    await missions.wakeMission('m1')
    await missions.startMission('m1')
    expect(hermesApi).toHaveBeenCalledTimes(11)
    for (const call of hermesApi.mock.calls) {
      expect(call[0]).toMatchObject({ profile: 'work' })
    }
  })

  it('leaves the calls untagged in the unscoped default home', async () => {
    await missions.getMissionSessions('m1')
    await missions.postMissionInbox('m1', 'x')
    for (const call of hermesApi.mock.calls) {
      expect(call[0]).not.toHaveProperty('profile')
    }
  })
})
