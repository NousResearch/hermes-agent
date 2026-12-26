import { afterEach, describe, expect, it } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import type { SessionInfo } from '@/types/hermes'

import {
  $petActivity,
  $petAtRest,
  $petMotion,
  $petState,
  activatePetModel,
  cachedPetModel,
  derivePetState,
  flashPetActivity,
  hasPetRendererForMeta,
  hasPetSpriteForMeta,
  mergePetInfoMeta,
  petFrameWidth,
  petProfile,
  setPetActivity,
  setPetModel
} from './pet'
import { $activeGatewayProfile, $newChatProfile, $newChatRoute, pinNewChatProfile } from './profile'
import { $activeSessionId, $busy, $selectedStoredSessionId, $sessions, setConnection } from './session'
import { clearAllSessionStates, publishSessionState } from './session-states'

describe('petFrameWidth', () => {
  it.each([0.1, 0.33, 1, 3])('narrows only VRM drawing surfaces by 5% at scale %s', scale => {
    const sprite = { enabled: true, frameW: 192, frameH: 208, scale }
    const vrm = { ...sprite, renderer: 'vrm' as const }

    expect(petFrameWidth(vrm) * scale).toBeCloseTo(petFrameWidth(sprite) * scale * 0.95)
    expect(petFrameWidth(sprite)).toBe(192)
    expect(petFrameWidth({ enabled: true, renderer: 'vrm' })).toBeCloseTo(192 * 0.95)
  })
})

describe('derivePetState', () => {
  it('rests at idle by default and uses waiting when awaiting input', () => {
    expect(derivePetState({})).toBe('idle')
    expect(derivePetState({ awaitingInput: true })).toBe('waiting')
  })

  it('runs when busy or a tool is executing', () => {
    expect(derivePetState({ busy: true })).toBe('run')
    expect(derivePetState({ toolRunning: true })).toBe('run')
  })

  it('reviews while reasoning (below tool, above bare busy)', () => {
    expect(derivePetState({ reasoning: true })).toBe('review')
    expect(derivePetState({ reasoning: true, busy: true })).toBe('review')
    expect(derivePetState({ reasoning: true, toolRunning: true })).toBe('run')
  })

  it('waits (blocked on the user) above the in-flight signals', () => {
    expect(derivePetState({ awaitingInput: true, toolRunning: true, busy: true })).toBe('waiting')
    // but a finish beat still wins over waiting
    expect(derivePetState({ justCompleted: true, awaitingInput: true })).toBe('wave')
  })

  it('honors the full priority chain: error > celebrate > complete > tool', () => {
    expect(derivePetState({ error: true, celebrate: true, busy: true })).toBe('failed')
    expect(derivePetState({ celebrate: true, justCompleted: true, toolRunning: true })).toBe('jump')
    expect(derivePetState({ justCompleted: true, toolRunning: true })).toBe('wave')
  })
})

describe('roam motion', () => {
  it('only reports at-rest when the agent-driven state is plain idle', () => {
    $petActivity.set({})
    expect($petAtRest.get()).toBe(true)

    $petActivity.set({ busy: true })
    expect($petAtRest.get()).toBe(false)

    $petActivity.set({})
    expect($petAtRest.get()).toBe(true)
  })

  it('shows the roam pose while wandering, but never overrides real activity', () => {
    $petActivity.set({})
    $petMotion.set('run')
    expect($petState.get()).toBe('run')

    // Hops surface the jump pose.
    $petMotion.set('jump')
    expect($petState.get()).toBe('jump')

    // Activity wins over a wander in progress.
    $petActivity.set({ reasoning: true, busy: true })
    expect($petState.get()).toBe('review')

    // Back at rest, the wander resumes its pose; clearing it returns to idle.
    $petActivity.set({})
    expect($petState.get()).toBe('jump')
    $petMotion.set(null)
    expect($petState.get()).toBe('idle')

    $petActivity.set({})
  })
})

describe('pet info metadata cache helpers', () => {
  it('treats matching slug and spritesheet revision as a reusable sprite payload', () => {
    const current = {
      enabled: true,
      slug: 'boba',
      displayName: 'Old Boba',
      scale: 0.33,
      spritesheetBase64: 'large-sprite-payload',
      spritesheetRevision: '100:2048'
    }

    const meta = {
      enabled: true,
      slug: 'boba',
      displayName: 'Boba',
      scale: 0.5,
      spritesheetRevision: '100:2048'
    }

    expect(hasPetSpriteForMeta(current, meta)).toBe(true)
    expect(mergePetInfoMeta(current, meta)).toMatchObject({
      enabled: true,
      slug: 'boba',
      displayName: 'Boba',
      scale: 0.5,
      spritesheetBase64: 'large-sprite-payload',
      spritesheetRevision: '100:2048'
    })
  })

  it('only reuses VRM metadata when this connection owns the matching model revision', () => {
    const info = { enabled: true, slug: 'summer3d', renderer: 'vrm' as const, modelRevision: '1:8' }
    const meta = { enabled: true, slug: 'summer3d', renderer: 'vrm' as const, modelRevision: '1:8' }

    expect(hasPetRendererForMeta(info, meta, false)).toBe(false)
    expect(hasPetRendererForMeta(info, meta, true)).toBe(true)
  })

  it('caches VRM bytes by connection/profile owner and model revision', () => {
    const asset = { mime: 'model/gltf-binary' as const, modelRevision: '2:9', modelBase64: 'model-bytes' }
    setPetModel('remote-a:default', asset)

    expect(cachedPetModel('remote-a:default', '2:9')?.modelBase64).toBe('model-bytes')
    expect(cachedPetModel('remote-b:default', '2:9')).toBeNull()
    expect(activatePetModel('remote-a:default', '2:9')?.modelBase64).toBe('model-bytes')
  })
})

describe('flashPetActivity', () => {
  it('clears stale sibling beats so a completion never inherits a prior error', () => {
    // A turn errors (sad), then the next turn finishes cleanly. The celebrate
    // beat must win — error is highest priority, so a merge-only flash would
    // keep the pet on the failed pose.
    setPetActivity({ error: true })
    flashPetActivity({ celebrate: true })

    expect($petActivity.get().error).toBe(false)
    expect($petState.get()).toBe('jump')

    setPetActivity({})
  })
})

describe('$petState reads the active runtime slice, not the $busy mirror (#84434 / #84438)', () => {
  const runtimeId = 'runtime-live'
  const slice = (busy: boolean) => ({ ...createClientSessionState(null), busy, storedSessionId: 'stored-live' })

  afterEach(() => {
    clearAllSessionStates()
    $activeSessionId.set(null)
    $busy.set(false)
    $petActivity.set({})
  })

  it('follows the active slice, not the $busy mirror: runs while it is busy, idles the moment it settles', () => {
    $activeSessionId.set(runtimeId)
    publishSessionState(runtimeId, slice(true))
    $petActivity.set({ toolRunning: true })

    expect($petState.get()).toBe('run')
    expect($petAtRest.get()).toBe(false)

    // An interrupted turn flips busy→false without a tool.complete / message.complete.
    publishSessionState(runtimeId, slice(false))
    expect($petState.get()).toBe('idle')
    expect($petAtRest.get()).toBe(true)
  })
})

describe('setPetActivity publishing', () => {
  afterEach(() => $petActivity.set({}))

  it('does not notify subscribers when the requested flags are already set', () => {
    $petActivity.set({})
    let notifications = 0
    const stop = $petActivity.listen(() => (notifications += 1))

    setPetActivity({ reasoning: true })
    setPetActivity({ reasoning: true })
    setPetActivity({ reasoning: true, toolRunning: false })

    stop()
    expect(notifications).toBe(2)
  })
})

describe('petProfile follows the agent whose chat is open (HADESK-675)', () => {
  const row = (id: string, profile: string, connectionId = 'local') =>
    ({ id, title: '', created_at: '', updated_at: '', profile, connection_id: connectionId }) as unknown as SessionInfo

  afterEach(() => {
    $sessions.set([])
    $selectedStoredSessionId.set(null)
    $newChatProfile.set(null)
    $newChatRoute.set(null)
    $activeGatewayProfile.set('default')
    setConnection(null)
  })

  it('follows the focused chat across profiles without a gateway switch', () => {
    setConnection({ mode: 'local' } as never)
    $activeGatewayProfile.set('default')
    $sessions.set([row('a', 'fern'), row('b', 'reimu')])

    $selectedStoredSessionId.set('a')
    expect(petProfile()).toBe('fern')

    $selectedStoredSessionId.set('b')
    expect(petProfile()).toBe('reimu')
  })

  it('follows a draft opened for another agent while the window socket stays on the previous one', () => {
    setConnection({ mode: 'local' } as never)
    $activeGatewayProfile.set('default')
    $selectedStoredSessionId.set(null)
    pinNewChatProfile('reimu')

    expect(petProfile()).toBe('reimu')
  })

  it('falls back to the gateway profile for an unpinned draft', () => {
    setConnection({ mode: 'local' } as never)
    $activeGatewayProfile.set('gwen')
    $selectedStoredSessionId.set(null)
    expect(petProfile()).toBe('gwen')
  })

  it('keeps the window agent for a chat another connection owns', () => {
    setConnection({ mode: 'local' } as never)
    $activeGatewayProfile.set('default')
    $sessions.set([row('r', 'reimu', 'homelab')])
    $selectedStoredSessionId.set('r')

    expect(petProfile()).toBe('default')
  })
})
