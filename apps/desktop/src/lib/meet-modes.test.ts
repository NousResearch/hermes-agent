import { describe, expect, it } from 'vitest'

import { buildMeetModes, type MeetInventory, meetInventoryFromRoutes, meetStartRefusal } from './meet-modes'

const byId = (inventory: MeetInventory | null) =>
  Object.fromEntries(buildMeetModes(inventory).map(row => [row.id, row]))

describe('buildMeetModes', () => {
  it('declining bot and cloud leaves only local routes; the mic recorder ignores STT entirely', () => {
    const installed: MeetInventory = {
      localTranscription: { guaranteed: false, provider: 'local-whisper' },
      plugins: [
        {
          id: 'meeting-overlay',
          name: 'Meeting Overlay',
          installed: true,
          modes: ['local-call', 'cloud-transcription']
        },
        { id: 'google-meet', name: 'Google Meet', installed: true, modes: ['joining-bot'] }
      ]
    }

    for (const inventory of [null, {}, installed]) {
      const rows = byId(inventory)

      expect(rows['typed-notes']).toMatchObject({ available: true, destination: 'this-device', permissions: [] })
      expect(rows['local-mic']).toMatchObject({ available: false, reason: 'no-local-recorder' })
      expect(rows['cloud-transcription']).toMatchObject({ available: false, reason: 'cloud-off-by-default' })
      expect(rows['joining-bot']).toMatchObject({ available: false, reason: 'bot-off-by-default' })
      expect(rows['local-call']?.available).toBe(false)
    }

    // Installed providers are named, never enabled.
    expect(byId(installed)['local-call']).toMatchObject({
      provider: 'Meeting Overlay',
      reason: 'call-capture-in-plugin'
    })
    expect(byId(installed)['joining-bot']?.provider).toBe('Google Meet')
    // Private local STT alone is not a recorder: still off, with its own reason.
    expect(byId({ localTranscription: { guaranteed: true, provider: 'local' } })['local-mic']).toMatchObject({
      available: false,
      reason: 'no-local-recorder'
    })

    // A wired in-memory recorder is on whatever STT says (hosted, gateway, none):
    // it records, it never transcribes.
    for (const inventory of [null, { localTranscription: { guaranteed: false, where: 'hosted' as const } }]) {
      expect(buildMeetModes(inventory, true).find(r => r.id === 'local-mic')).toMatchObject({
        available: true,
        provider: null,
        reason: null
      })
    }
  })
})

describe('meetStartRefusal', () => {
  const typed = byId(null)['typed-notes']
  const consent = { owner: 'work', mode: 'typed-notes' as const, provider: null }

  it('starts only in-room, with fresh consent, for the same owner and provider', () => {
    const current = { owner: 'work', row: typed }

    expect(meetStartRefusal({ consent, current, setting: 'in-room' })).toBeNull()
    expect(meetStartRefusal({ consent, current, setting: 'remote' })).toBe('not-in-room')
    expect(meetStartRefusal({ consent, current, setting: 'unsure' })).toBe('not-in-room')
    expect(meetStartRefusal({ consent, current, setting: null })).toBe('not-in-room')
    expect(meetStartRefusal({ consent: null, current, setting: 'in-room' })).toBe('no-consent')
    expect(meetStartRefusal({ consent, current: { owner: 'home', row: typed }, setting: 'in-room' })).toBe(
      'owner-changed'
    )

    const mic = buildMeetModes({ localTranscription: { guaranteed: true, provider: 'b' } }, true)[1]
    const micConsent = { owner: 'work', mode: 'local-mic' as const, provider: 'a' }

    expect(meetStartRefusal({ consent: micConsent, current: { owner: 'work', row: mic }, setting: 'in-room' })).toBe(
      'provider-changed'
    )
    expect(
      meetStartRefusal({
        consent: micConsent,
        current: { owner: 'work', row: byId(null)['local-mic'] },
        setting: 'in-room'
      })
    ).toBe('mode-unavailable')
    // Audio capture needs the readiness card's canStart on top of consent; typed notes never do.
    const micOk = { owner: 'work', mode: 'local-mic' as const, provider: null }

    expect(meetStartRefusal({ consent: micOk, current: { owner: 'work', row: mic }, setting: 'in-room' })).toBe(
      'audio-not-ready'
    )
    expect(
      meetStartRefusal({ audioReady: true, consent: micOk, current: { owner: 'work', row: mic }, setting: 'in-room' })
    ).toBeNull()
    expect(meetStartRefusal({ audioReady: false, consent, current, setting: 'in-room' })).toBeNull()
  })
})

describe('meetInventoryFromRoutes', () => {
  const response = {
    ok: true,
    schema: 1,
    local_stt: { provider: 'local', private: true },
    routes: [
      {
        id: 'builtin:local-dictation',
        source: 'builtin',
        installed: true,
        available: true,
        modes: ['local_capture'],
        destinations: [{ id: 'local_stt', kind: 'local' as const }]
      },
      {
        id: 'meeting-overlay',
        source: 'catalog',
        title: 'Meeting Overlay',
        installed: true,
        available: true,
        modes: ['local_capture', 'hosted_processing'],
        captures_system_audio: true
      },
      {
        id: 'google-meet',
        source: 'catalog',
        installed: true,
        available: false,
        modes: ['joining_bot'],
        joins_call: true
      }
    ]
  }

  it('trusts private STT only for a local client and never turns "available" into an enabled route', () => {
    expect(meetInventoryFromRoutes(response, false)?.localTranscription?.guaranteed).toBe(false)
    expect(meetInventoryFromRoutes(response, true)?.localTranscription?.guaranteed).toBe(true)
    expect(meetInventoryFromRoutes({ ...response, schema: 2 }, true)).toBeNull()
    // A remote client's "local" is the gateway's machine.
    expect(meetInventoryFromRoutes(response, false)?.localTranscription?.where).toBe('gateway')

    const withDestination = (destination: { id: string; kind: 'local' | 'hosted' | 'unknown' }) =>
      meetInventoryFromRoutes(
        { ...response, routes: [{ ...response.routes[0], destinations: [destination] }, ...response.routes.slice(1)] },
        true
      )

    // Gateway Whisper is hosted from here even if the backend reports private.
    const gateway = withDestination({ id: 'gateway_stt', kind: 'hosted' })

    expect(gateway?.localTranscription).toMatchObject({ guaranteed: false, where: 'gateway' })
    expect(withDestination({ id: 'stt_provider', kind: 'unknown' })?.localTranscription).toMatchObject({
      guaranteed: false,
      where: 'unknown'
    })
    // The in-memory mic recorder never reads where STT runs.
    expect(buildMeetModes(gateway, true)[1]).toMatchObject({ available: true, reason: null })

    const rows = Object.fromEntries(buildMeetModes(meetInventoryFromRoutes(response, true)).map(r => [r.id, r]))

    expect(rows['local-call']).toMatchObject({ available: false, provider: 'Meeting Overlay' })
    expect(rows['cloud-transcription']).toMatchObject({ available: false, reason: 'cloud-off-by-default' })
    expect(rows['joining-bot']).toMatchObject({ available: false, provider: null })
  })

  it('labels a plugin call-audio row by the route it reports, never by the fixed local value', () => {
    const callRow = (destinations?: { id: string; kind: 'local' | 'hosted' | 'unknown' }[]) =>
      buildMeetModes(
        meetInventoryFromRoutes(
          { ...response, routes: [response.routes[0], { ...response.routes[1], destinations }] },
          true
        )
      ).find(r => r.id === 'local-call')

    // Meeting Overlay: records here, sends transcripts to hosted inference.
    expect(
      callRow([
        { id: 'nous_inference', kind: 'hosted' },
        { id: 'obsidian_vault', kind: 'local' }
      ])
    ).toMatchObject({ provider: 'Meeting Overlay', destination: 'external-service' })
    expect(callRow([{ id: 'x', kind: 'unknown' }])?.destination).toBe('external-service')
    expect(callRow(undefined)?.destination).toBe('external-service')
    expect(callRow([{ id: 'vault', kind: 'local' }])?.destination).toBe('this-device')
    // No plugin: the mode's own description stands.
    expect(buildMeetModes(null).find(r => r.id === 'local-call')?.destination).toBe('this-device')
  })
})
