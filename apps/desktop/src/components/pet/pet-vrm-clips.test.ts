import { describe, expect, it } from 'vitest'

import { CLIP_POOLS, clipUrl, createClipScheduler, IDLE_CYCLE_MAX_SECONDS, IDLE_CYCLE_MIN_SECONDS, RARE_HOLD_SECONDS } from './pet-vrm-clips'

const lcg = (seed: number) => {
  let s = seed >>> 0

  return () => {
    s = (s * 1664525 + 1013904223) >>> 0

    return s / 4294967296
  }
}

describe('clip pools', () => {
  it('covers every pet state', () => {
    expect(Object.keys(CLIP_POOLS).sort()).toEqual(['failed', 'idle', 'jump', 'review', 'run', 'waiting', 'wave'])
  })

  it('never ships the sitting clips anywhere', () => {
    for (const [state, pool] of Object.entries(CLIP_POOLS)) {
      for (const id of [...pool.loop, ...(pool.rare ?? [])]) {
        expect(id, state).not.toMatch(/sitting|sit_down/i)
      }
    }
  })

  it('maps the user-requested states to their clips', () => {
    expect(CLIP_POOLS.wave.loop).toEqual(['Clap'])
    expect(CLIP_POOLS.failed.loop).toEqual(['Facepalm'])
    expect(CLIP_POOLS.review.loop).toEqual(['Thinking'])
    expect(CLIP_POOLS.jump.loop).toEqual(['Happy'])
    // Roam travel rides the treadmill walk cycle, faced into the travel
    // direction by the renderer; the run pool is that cycle alone.
    expect(CLIP_POOLS.run.loop).toEqual(['Standard_Walk'])
  })

  it('cycles a real idle pool and keeps the sporty set rare', () => {
    expect(CLIP_POOLS.idle.loop.length).toBeGreaterThanOrEqual(4)
    expect(CLIP_POOLS.idle.rare?.length ?? 0).toBeGreaterThanOrEqual(4)
  })

  it('resolves clip URLs alongside the renderer in development and packaged windows', () => {
    const path = clipUrl('Male_Idle')

    expect(new URL(path, 'http://127.0.0.1:5174/?win=overlay#/').href).toBe('http://127.0.0.1:5174/vrma/Male_Idle.vrma')
    expect(new URL(path, 'file:///C:/Hermes/dist/index.html?win=overlay#/').href).toBe('file:///C:/Hermes/dist/vrma/Male_Idle.vrma')
  })
})

describe('clip scheduler', () => {
  it('is deterministic under a seeded rng', () => {
    const run = () => {
      const scheduler = createClipScheduler(lcg(42))
      const seen: string[] = []

      scheduler.setState('idle', 0)

      for (let t = 0; t <= 600; t += 0.5) {
        const cue = scheduler.update(t)

        if (cue && seen[seen.length - 1] !== cue.clipId) {
          seen.push(cue.clipId)
        }
      }

      return seen
    }

    expect(run()).toEqual(run())
  })

  it('rotates the idle loop in order and sprinkles dances rarely', () => {
    const scheduler = createClipScheduler(lcg(7))
    const seen: string[] = []

    scheduler.setState('idle', 0)

    for (let t = 0; t <= 1200; t += 0.5) {
      const cue = scheduler.update(t)

      if (cue && seen[seen.length - 1] !== cue.clipId) {
        seen.push(cue.clipId)
      }
    }

    const loop = CLIP_POOLS.idle.loop
    const rare = CLIP_POOLS.idle.rare ?? []
    const dances = seen.filter(id => rare.includes(id) && id !== 'Happy').length

    expect(seen[0]).toBe(loop[0])
    expect(seen.length).toBeGreaterThan(20)
    expect(dances / seen.length).toBeLessThan(0.25)
    // The loop pool still gets its turns between dances.
    for (const id of loop) {
      expect(seen).toContain(id)
    }
  })

  it('holds one one-shot cue for event states', () => {
    const scheduler = createClipScheduler(lcg(1))

    scheduler.setState('failed', 0)

    for (let t = 0; t <= 60; t += 1) {
      expect(scheduler.update(t)).toEqual({ clipId: 'Facepalm', oneShot: true })
    }
  })

  it('spaces idle switches inside the configured cadence and returns from rares promptly', () => {
    const scheduler = createClipScheduler(lcg(3))
    const loop = CLIP_POOLS.idle.loop
    const events: { t: number; isLoop: boolean }[] = []

    scheduler.setState('idle', 0)

    let previous: string | null = null

    for (let t = 0; t <= 600; t += 0.1) {
      const cue = scheduler.update(t)

      if (cue && cue.clipId !== previous) {
        previous = cue.clipId
        events.push({ t, isLoop: loop.includes(cue.clipId) })
      }
    }

    // Loop-to-loop cadence follows the configured interval (adjacent pairs only;
    // a rare cue between two loops legitimately stretches that span).
    for (let i = 0; i + 1 < events.length; i += 1) {
      if (!events[i].isLoop || !events[i + 1].isLoop) {
        continue
      }

      const gap = events[i + 1].t - events[i].t

      expect(gap).toBeGreaterThanOrEqual(IDLE_CYCLE_MIN_SECONDS - 0.2)
      expect(gap).toBeLessThanOrEqual(IDLE_CYCLE_MAX_SECONDS + 0.2)
    }

    // A rare one-shot holds its clamp only briefly, then hands her back.
    for (let i = 0; i < events.length; i += 1) {
      if (events[i].isLoop) {
        continue
      }

      const next = events[i + 1]

      expect(next, 'rare cue eventually returns to the cycle').toBeDefined()
      expect(next.t - events[i].t).toBeLessThanOrEqual(RARE_HOLD_SECONDS + 1.5)
    }
  })
})