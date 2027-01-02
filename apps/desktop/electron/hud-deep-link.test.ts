import { describe, expect, it, vi } from 'vitest'

import {
  hudCloseRestoresMainWindow,
  hudSummonProfile,
  isHudSummonDeepLink,
  type ParsedDeepLink,
  routeHudSummon
} from './hud-deep-link'

/** The parse main's handleDeepLink applies to every accepted scheme. */
function parse(url: string): ParsedDeepLink {
  const parsed = new URL(url)
  const params: Record<string, string> = {}
  parsed.searchParams.forEach((value, key) => {
    params[key] = value
  })

  return { kind: parsed.hostname, name: decodeURIComponent(parsed.pathname.replace(/^\//, '')), params }
}

function summonDeps(appReady: boolean) {
  return {
    appReady,
    queue: vi.fn<(link: ParsedDeepLink) => void>(),
    summon: vi.fn<(profile: string | null) => void>()
  }
}

function mainWindow({
  visible,
  minimized,
  destroyed = false
}: {
  visible: boolean
  minimized: boolean
  destroyed?: boolean
}) {
  return { isDestroyed: () => destroyed, isVisible: () => visible, isMinimized: () => minimized }
}

describe('isHudSummonDeepLink', () => {
  it('matches exactly the parsed hud/summon route, in the production and dev schemes', () => {
    expect(isHudSummonDeepLink(parse('hermes://hud/summon'))).toBe(true)
    expect(isHudSummonDeepLink(parse('hermes://hud/summon?profile=work'))).toBe(true)
    expect(isHudSummonDeepLink(parse('hermes-dev://hud/summon'))).toBe(true)
  })

  it('does not classify neighbouring routes as summons', () => {
    expect(isHudSummonDeepLink(parse('hermes://hud/summon-extra'))).toBe(false)
    expect(isHudSummonDeepLink(parse('hermes://hud/close'))).toBe(false)
    expect(isHudSummonDeepLink(parse('hermes://session/abc'))).toBe(false)
    expect(isHudSummonDeepLink(null)).toBe(false)
  })
})

describe('routeHudSummon', () => {
  it('summons the HUD with the optional profile once the app is ready', () => {
    const deps = summonDeps(true)

    expect(routeHudSummon(parse('hermes://hud/summon?profile=work'), deps)).toBe(true)
    expect(deps.summon).toHaveBeenCalledTimes(1)
    expect(deps.summon).toHaveBeenCalledWith('work')
    expect(deps.queue).not.toHaveBeenCalled()
  })

  it('queues a summon that lands before the app is ready, and the replay summons exactly once', () => {
    const deps = summonDeps(false)
    const link = parse('hermes://hud/summon?profile=work')

    expect(routeHudSummon(link, deps)).toBe(true)
    expect(deps.summon).not.toHaveBeenCalled()
    expect(deps.queue).toHaveBeenCalledTimes(1)
    expect(deps.queue).toHaveBeenCalledWith(link)

    // main's 'hermes:deep-link-ready' handler clears the slot, then re-routes
    // the queued link through handleDeepLink.
    const readyDeps = summonDeps(true)
    const queued = deps.queue.mock.calls[0]?.[0]

    expect(routeHudSummon(queued, readyDeps)).toBe(true)
    expect(readyDeps.summon).toHaveBeenCalledTimes(1)
    expect(readyDeps.summon).toHaveBeenCalledWith('work')
    expect(readyDeps.queue).not.toHaveBeenCalled()
  })

  it('leaves every other link to the renderer delivery (and its focus policy) unchanged', () => {
    const deps = summonDeps(true)

    expect(routeHudSummon(parse('hermes://session/abc'), deps)).toBe(false)
    expect(routeHudSummon(parse('hermes://hud/close'), deps)).toBe(false)
    expect(deps.summon).not.toHaveBeenCalled()
    expect(deps.queue).not.toHaveBeenCalled()
  })
})

describe('hudSummonProfile', () => {
  it('forwards a trimmed profile and falls back to the primary profile', () => {
    expect(hudSummonProfile({ profile: ' work ' })).toBe('work')
    expect(hudSummonProfile({ profile: '   ' })).toBeNull()
    expect(hudSummonProfile({})).toBeNull()
    expect(hudSummonProfile(undefined)).toBeNull()
  })
})

describe('hudCloseRestoresMainWindow', () => {
  it('arms the restore for a main window that was on screen or minimized (#88513)', () => {
    expect(hudCloseRestoresMainWindow(mainWindow({ visible: true, minimized: false }))).toBe(true)
    expect(hudCloseRestoresMainWindow(mainWindow({ visible: false, minimized: true }))).toBe(true)
  })

  it('does not re-show a tray-hidden or dead main window when the HUD closes', () => {
    expect(hudCloseRestoresMainWindow(mainWindow({ visible: false, minimized: false }))).toBe(false)
    expect(hudCloseRestoresMainWindow(mainWindow({ visible: true, minimized: false, destroyed: true }))).toBe(false)
    expect(hudCloseRestoresMainWindow(null)).toBe(false)
  })
})
