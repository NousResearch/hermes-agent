import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $connectionsRegistry } from './connection-registry-state'
import { $petGallery, $petGalleryError, adoptPet, type GatewayRequest } from './pet-gallery'
import {
  $petGenDrafts,
  $petGenerateOpen,
  $petGenError,
  $petGenPreview,
  $petGenSelected,
  $petGenStatus,
  $petGenToken,
  adoptHatched,
  cancelHatch,
  cleanupPetGenOnClose,
  closePetGenerate,
  discardHatched,
  generateDrafts,
  hatchSelected,
  openPetGenerate,
  resetPetGen
} from './pet-generate'
import {
  $selectedStoredSessionId,
  _resetSessionOwnerHintsForTests,
  setConnection,
  setSessionOwnerHint,
  setSessions
} from './session'

const drafts = [{ dataUri: 'data:image/png;base64,AA==', index: 0 }]

const answers: Record<string, unknown> = {
  'pet.generate': { drafts, ok: true, token: 'round-1' },
  'pet.hatch': { displayName: 'Fox', ok: true, pet: { slug: 'fox', spritesheetBase64: 'AA==' }, slug: 'fox' },
  'pet.select': { displayName: 'Fox', ok: true, slug: 'fox' }
}

const send = vi.fn(async (method: string, _params?: object) => answers[method] ?? { ok: true })
const request = send as unknown as GatewayRequest
const WRITES = ['pet.generate', 'pet.hatch', 'pet.select', 'pet.remove', 'pet.rename']

/** The changes sent since the last look. */
const sent = () => {
  const methods = send.mock.calls.map(([method]) => method).filter(method => WRITES.includes(method))
  send.mockClear()

  return methods
}

const openChat = (id: 'here' | 'there') => $selectedStoredSessionId.set(id)

const moveWindow = (connectionId: string) =>
  setConnection({ baseUrl: `http://${connectionId}`, connectionId, mode: 'remote' } as never)

const close = () => {
  cleanupPetGenOnClose(request)
  closePetGenerate()
}

const draw = () => generateDrafts(request, { prompt: 'a fox' })
const hatch = () => hatchSelected(request, { name: 'Fox' })

beforeEach(() => {
  setConnection({ mode: 'local' } as never)
  $connectionsRegistry.set({
    connections: [
      { id: 'local', label: 'This device' },
      { id: 'homelab', label: 'Studio box' }
    ]
  } as never)
  setSessions([
    { connection_id: 'local', id: 'here', profile: 'default' },
    { connection_id: 'homelab', id: 'there', profile: 'default' }
  ] as never)
  openChat('here')
  openPetGenerate()
  send.mockClear()
})

afterEach(() => {
  resetPetGen()
  $petGenerateOpen.set(false)
  $petGallery.set(null)
  $selectedStoredSessionId.set(null)
  setSessions([])
  _resetSessionOwnerHintsForTests({ storage: true })
  $connectionsRegistry.set(null)
  setConnection(null)
})

describe('a refused step of the pet generator costs nothing', () => {
  it("keeps the finished pet when the dialog is closed on another machine's chat", async () => {
    await draw()
    await hatch()
    openChat('there')
    sent()

    await expect(adoptHatched(request, 'Rusty')).resolves.toEqual({ ok: false })
    expect($petGenError.get()).toContain('Studio box')
    close()

    expect(sent()).toEqual([])
    expect($petGenPreview.get()?.slug).toBe('fox')

    openChat('here')
    openPetGenerate()
    expect($petGenError.get()).toBeNull()
    await expect(adoptHatched(request)).resolves.toMatchObject({ ok: true })
    expect(sent()).toEqual(['pet.select'])
  })

  it("still removes a pet left behind in the window's own chat, and one thrown away anywhere", async () => {
    await draw()
    await hatch()
    sent()
    close()
    expect(sent()).toEqual(['pet.remove'])

    await draw()
    await hatch()
    openChat('there')
    sent()
    await discardHatched(request)
    expect(sent()).toEqual(['pet.remove'])
  })

  it('does not hatch for a chat of another machine, and the drafts stay for later', async () => {
    await draw()
    openChat('there')
    sent()

    await expect(hatch()).resolves.toBe(false)
    expect(sent()).toEqual([])
    expect($petGenError.get()).toContain('Studio box')
    close()

    openChat('here')
    openPetGenerate()
    expect([$petGenStatus.get(), $petGenDrafts.get(), $petGenSelected.get()]).toEqual(['ready', drafts, 0])
    await expect(hatch()).resolves.toBe(true)
  })

  it('leaves a running draw alone when hatching an early draft is refused', async () => {
    let finish = (_result: unknown) => {}
    send.mockImplementationOnce(() => new Promise(resolve => (finish = resolve)) as never)
    const drawing = draw()
    await vi.waitFor(() =>
      expect(send).toHaveBeenCalledWith('pet.generate', expect.anything(), expect.anything(), expect.anything())
    )
    openChat('there')

    // One draft has streamed in.
    $petGenToken.set('round-1')
    $petGenDrafts.set(drafts)
    $petGenSelected.set(0)

    await expect(hatch()).resolves.toBe(false)
    expect($petGenStatus.get()).toBe('generating')
    finish(answers['pet.generate'])
    await expect(drawing).resolves.toBe(true)
  })
})

describe('the window moves to another machine while a pet waits', () => {
  it('neither adopts nor deletes there, and adopts after moving back', async () => {
    await draw()
    await hatch()
    $selectedStoredSessionId.set(null)
    moveWindow('homelab')
    sent()

    await expect(adoptHatched(request)).resolves.toEqual({ ok: false })
    expect($petGenError.get()).toContain('This device')
    close()
    expect(sent()).toEqual([])

    setConnection({ mode: 'local' } as never)
    openPetGenerate()
    await expect(adoptHatched(request)).resolves.toMatchObject({ ok: true })
  })

  it('hatches no draft there, and throwing the pet away deletes no namesake', async () => {
    await draw()
    $selectedStoredSessionId.set(null)
    moveWindow('homelab')
    sent()
    await expect(hatch()).resolves.toBe(false)
    expect(sent()).toEqual([])

    setConnection({ mode: 'local' } as never)
    await hatch()
    moveWindow('homelab')
    sent()
    await discardHatched(request)
    expect(sent()).toEqual([])
    expect($petGenPreview.get()).toBeNull()

    // A new pet can be made on the machine the window is on now.
    await draw()
    await expect(hatch()).resolves.toBe(true)
    await expect(adoptHatched(request)).resolves.toMatchObject({ ok: true })
  })

  it('a hatch stopped before the move deletes no namesake either', async () => {
    await draw()
    let finish = (_result: unknown) => {}
    send.mockImplementationOnce(() => new Promise(resolve => (finish = resolve)) as never)
    const hatching = hatch()
    cancelHatch()
    $selectedStoredSessionId.set(null)
    moveWindow('homelab')
    sent()
    finish(answers['pet.hatch'])
    await hatching
    expect(sent()).toEqual([])
  })
})

describe('a chat several owners claim', () => {
  const pick = () => {
    $petGallery.set({ active: '', enabled: false, pets: [{ displayName: 'Boba', installed: true, slug: 'boba' }] })

    return adoptPet(request, 'boba', 'failed')
  }

  const refusedWithoutName = async () => {
    await expect(pick()).resolves.toBe(false)
    await expect(draw()).resolves.toBe(false)
    expect(sent()).toEqual([])
    expect($petGalleryError.get()).toBeTruthy()
    expect($petGalleryError.get()).not.toMatch(/Studio box|This device|homelab|local/)
  }

  it('on two machines gets no pet change, by remembered owner or by list row', async () => {
    setSessionOwnerHint('both', { connectionId: 'local', profile: 'default' } as never)
    setSessionOwnerHint('both', { connectionId: 'homelab', profile: 'default' } as never)
    $selectedStoredSessionId.set('both')
    await refusedWithoutName()

    setSessions([
      { connection_id: 'local', id: 'twice', profile: 'default' },
      { connection_id: 'homelab', id: 'twice', profile: 'default' }
    ] as never)
    $selectedStoredSessionId.set('twice')
    await refusedWithoutName()
  })

  it.each([
    ['nobody claims yet', []],
    ['an untagged row names', [{ id: 'chat', profile: 'default' }]],
    [
      "two agents of the window's own machine claim",
      [
        { connection_id: 'local', id: 'chat', profile: 'default' },
        { connection_id: 'local', id: 'chat', profile: 'work' }
      ]
    ]
  ])('one that %s still changes the pet', async (_name, rows) => {
    setSessions(rows as never)
    $selectedStoredSessionId.set('chat')
    await expect(pick()).resolves.toBe(true)
  })
})
