// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest'

import {
  beginPortalMotion,
  collapseClipKeyframes,
  collapseDelay,
  collectFollowingSiblings,
  expandClipKeyframes,
  expansionDelay,
  insetClip,
  onPortalMotionEnd,
  outlineDrawPlan,
  outlineFadeKeyframes,
  PORTAL_DISCLOSURE_MOTION,
  siblingFlipKeyframes
} from './portal-sidebar-motion'

describe('HADESK-436 disclosure timing', () => {
  it('handles empty and single-row disclosures without dividing by zero', () => {
    expect(expansionDelay(0, 0)).toBe(0)
    expect(expansionDelay(0, 1)).toBe(0)
    expect(collapseDelay(0, 0)).toBe(0)
    expect(collapseDelay(0, 1)).toBe(0)
  })

  it('starts the top row at once and the bottom at the 150ms stagger cap', () => {
    expect(expansionDelay(0, 10)).toBe(0)
    expect(expansionDelay(9, 10)).toBe(150)
    expect(expansionDelay(4, 10)).toBeGreaterThan(0)
    expect(expansionDelay(4, 10)).toBeLessThan(150)
  })

  it('never staggers an expansion beyond 150ms and stays monotonic top to bottom', () => {
    const delays = Array.from({ length: 10 }, (_, index) => expansionDelay(index, 10))

    expect(Math.max(...delays)).toBeLessThanOrEqual(PORTAL_DISCLOSURE_MOTION.expandStaggerMs)

    for (let index = 1; index < delays.length; index++) {
      expect(delays[index]!).toBeGreaterThanOrEqual(delays[index - 1]!)
    }
  })

  it('collapses the bottom row first and the top row last', () => {
    expect(collapseDelay(9, 10)).toBe(0)
    expect(collapseDelay(0, 10)).toBe(90)
    expect(collapseDelay(4, 10)).toBeGreaterThan(0)
    expect(collapseDelay(4, 10)).toBeLessThan(90)
  })

  it('finishes every collapse row by the 190ms container deadline', () => {
    for (let count = 0; count <= 40; count++) {
      for (let index = 0; index < count; index++) {
        expect(collapseDelay(index, count) + PORTAL_DISCLOSURE_MOTION.collapseRowMs).toBeLessThanOrEqual(190)
      }
    }
  })

  it('clips the fixed layout height instead of animating height', () => {
    expect(insetClip(80, 80)).toBe('inset(0px 0px 0px 0px)')
    expect(insetClip(0, 80)).toBe('inset(0px 0px 80px 0px)')
    expect(insetClip(40, 80)).toBe('inset(0px 0px 40px 0px)')

    const expand = expandClipKeyframes(0, 80)

    expect(expand).toEqual([
      { clipPath: 'inset(0px 0px 80px 0px)' },
      { clipPath: 'inset(0px)' }
    ])
    expect(JSON.stringify(expand)).not.toContain('height')
  })

  it('holds the clip for the first 16% of the collapse before retracting', () => {
    expect(collapseClipKeyframes(80, 80)).toEqual([
      { clipPath: 'inset(0px 0px 0px 0px)', offset: 0 },
      { clipPath: 'inset(0px 0px 0px 0px)', offset: 0.16 },
      { clipPath: 'inset(0px 0px 80px 0px)', offset: 1 }
    ])
  })

  it('keeps the sibling FLIP on the clip edge with the same hold offsets', () => {
    expect(siblingFlipKeyframes(-80, 0)).toEqual([
      { transform: 'translateY(-80px)' },
      { transform: 'translateY(0px)' }
    ])
    expect(siblingFlipKeyframes(0, -80, true)).toEqual([
      { transform: 'translateY(0px)', offset: 0 },
      { transform: 'translateY(0px)', offset: 0.16 },
      { transform: 'translateY(-80px)', offset: 1 }
    ])
  })

  it('collects following siblings at every ancestor level up to the scroller, disjointly', () => {
    const scroller = document.createElement('div')
    const machine = document.createElement('div')
    const card = document.createElement('div')
    const content = document.createElement('div')
    const afterContent = document.createElement('div')
    const afterMachine = document.createElement('div')
    const insideFollowing = document.createElement('div')

    afterMachine.append(insideFollowing)
    card.append(content, afterContent)
    machine.append(card)
    scroller.append(machine, afterMachine)
    document.body.append(scroller)

    expect(collectFollowingSiblings(content, scroller)).toEqual([afterContent, afterMachine])
    expect(collectFollowingSiblings(content, scroller)).not.toContain(insideFollowing)
  })

  it('leaves an element with an inline transform (dnd-kit) out of the sibling FLIP', () => {
    const scroller = document.createElement('div')
    const content = document.createElement('div')
    const dragged = document.createElement('div')

    dragged.style.transform = 'translate3d(0, 4px, 0)'
    scroller.append(content, dragged)
    document.body.append(scroller)

    expect(collectFollowingSiblings(content, scroller)).toEqual([])
  })

  it('notifies motion-end listeners only when the last disclosure on a root releases', () => {
    const root = document.createElement('div')

    root.className = 'portal-sidebar'
    const listener = vi.fn()
    const off = onPortalMotionEnd(listener)
    const first = beginPortalMotion(root)
    const second = beginPortalMotion(root)

    first()
    expect(listener).not.toHaveBeenCalled()
    expect(root.hasAttribute('data-portal-motion')).toBe(true)

    second()
    expect(listener).toHaveBeenCalledTimes(1)
    expect(root.hasAttribute('data-portal-motion')).toBe(false)

    off()
    const third = beginPortalMotion(root)

    third()
    expect(listener).toHaveBeenCalledTimes(1)
  })

  it('drives the outline stroke and opacity on one linear 0 / 0.5 / 1 curve', () => {
    const { duration, keyframes } = outlineDrawPlan(0, '1', false)

    expect(duration).toBe(360)
    expect(keyframes).toEqual([
      { opacity: '0', strokeDashoffset: '1', offset: 0 },
      { opacity: '.30', strokeDashoffset: '.5', offset: 0.5 },
      { opacity: '.60', strokeDashoffset: '0', offset: 1 }
    ])
  })

  it('fades a visible outline for 90ms, resets the offset only at zero opacity, then draws 360ms', () => {
    const { duration, keyframes } = outlineDrawPlan(0.6, '0.4', true)

    expect(duration).toBe(450)
    expect(keyframes[0]).toMatchObject({ opacity: '0.6', strokeDashoffset: '0.4', offset: 0 })
    expect(keyframes[1]).toMatchObject({ opacity: '0', strokeDashoffset: '0.4', offset: 0.2 })
    expect(keyframes[2]).toMatchObject({ opacity: '0', strokeDashoffset: '1', offset: 0.2 })
    expect(keyframes[3]).toMatchObject({ opacity: '.60', strokeDashoffset: '0', offset: 1 })
  })

  it('fades the outline out on device hide without tracing the stroke backwards', () => {
    expect(outlineFadeKeyframes('0.6', '0.2')).toEqual([
      { opacity: '0.6', strokeDashoffset: '0.2' },
      { opacity: '0', strokeDashoffset: '0.2' }
    ])
    expect(PORTAL_DISCLOSURE_MOTION.outlineDeviceHideMs).toBe(140)
  })

  it('keeps the required crossfade, caret and count durations', () => {
    expect(PORTAL_DISCLOSURE_MOTION.chatCrossfadeMs).toBe(180)
    expect(PORTAL_DISCLOSURE_MOTION.caretMs).toBe(240)
    expect(PORTAL_DISCLOSURE_MOTION.countInMs).toBe(180)
    expect(PORTAL_DISCLOSURE_MOTION.countOutMs).toBe(120)
    expect(PORTAL_DISCLOSURE_MOTION.expandHeightMs).toBe(400)
    expect(PORTAL_DISCLOSURE_MOTION.collapseHeightMs).toBe(190)
    expect(PORTAL_DISCLOSURE_MOTION.expandRowMs).toBe(210)
    expect(PORTAL_DISCLOSURE_MOTION.collapseRowMs).toBe(100)
  })
})
