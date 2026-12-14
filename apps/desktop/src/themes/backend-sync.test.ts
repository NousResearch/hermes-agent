// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $activeGatewayProfile } from '@/store/profile'

import {
  $backendCustomCSS,
  $backendProfileSkins,
  $backendThemes,
  $pendingSkinApply,
  __resetBackendSkinSync,
  activateConnectionSkins,
  ingestBackendSkin
} from './backend-sync'

const skin = (name: string) => ({
  name,
  colors: { background: '#101020', ui_accent: '#ff33aa', banner_text: '#eeeeee' }
})

const skinWithCSS = (name: string, customCSS: string) => ({ ...skin(name), customCSS })

describe('ingestBackendSkin', () => {
  beforeEach(() => {
    window.localStorage.clear()
    __resetBackendSkinSync()
  })

  it('registers a converted skin without applying when apply=false', () => {
    ingestBackendSkin(skin('neon'), { apply: false })

    expect($backendThemes.get().neon?.name).toBe('neon')
    expect($pendingSkinApply.get()).toBeNull()
  })

  it('applies a new skin name once', () => {
    ingestBackendSkin(skin('neon'), { apply: true })

    expect($pendingSkinApply.get()).toBe('neon')
  })

  it('seed does not paint, but a later same-name skin.changed applies (missed-activation recovery)', () => {
    // Connect while display.skin is already neon: seed records the baseline
    // without painting (never stomp the persisted desktop theme on connect).
    ingestBackendSkin(skin('neon'), { apply: false }) // gateway.ready seed
    expect($pendingSkinApply.get()).toBeNull()

    // The activation event was missed (skin set while disconnected / backend
    // restarted). Hermes re-affirms it — `hermes config set display.skin neon`
    // or a `hermes skin set` recolor. That explicit event must repaint even
    // though the name matches the seed.
    ingestBackendSkin(skin('neon'), { apply: true })
    expect($pendingSkinApply.get()).toBe('neon')

    // Once applied, a repeat same-name event is a no-op again...
    $pendingSkinApply.set(null)
    ingestBackendSkin(skin('neon'), { apply: true })
    expect($pendingSkinApply.get()).toBeNull()

    // ...and a genuine switch still applies.
    ingestBackendSkin(skin('forest'), { apply: true }) // Hermes authored a new skin
    expect($pendingSkinApply.get()).toBe('forest')
  })

  it('a reconnect re-seed after a real apply does not downgrade the applied baseline', () => {
    ingestBackendSkin(skin('neon'), { apply: true }) // applied for real
    $pendingSkinApply.set(null)

    ingestBackendSkin(skin('neon'), { apply: false }) // reconnect: gateway.ready re-seed
    ingestBackendSkin(skin('neon'), { apply: true }) // repeat event (e.g. in-place recolor)

    // Already painted once — the repeat must not re-apply (protects a manual
    // desktop-side theme switch from being snapped back after a reconnect).
    expect($pendingSkinApply.get()).toBeNull()
  })

  it('never registers default in the backend store (desktop keeps its own palette)', () => {
    ingestBackendSkin(skin('default'), { apply: true })

    expect($backendThemes.get().default).toBeUndefined()
  })

  it('does not apply default on the connect-time seed', () => {
    ingestBackendSkin(skin('default'), { apply: false })

    expect($pendingSkinApply.get()).toBeNull()
  })

  it('applies a runtime switch back to default (repaints the desktop to its own default)', () => {
    ingestBackendSkin(skin('neon'), { apply: false }) // gateway.ready seed on some skin
    ingestBackendSkin(skin('default'), { apply: true }) // Hermes switched back to default

    expect($pendingSkinApply.get()).toBe('default')
  })

  it('does not shadow a built-in name but can still apply it', () => {
    ingestBackendSkin(skin('mono'), { apply: true })

    expect($backendThemes.get().mono).toBeUndefined()
    expect($pendingSkinApply.get()).toBe('mono')
  })

  it('carries customCSS for a built-in-named user skin without shadowing the palette', () => {
    ingestBackendSkin(skinWithCSS('mono', '.chat-input { font-size: 16px; }'), { apply: true })

    expect($backendThemes.get().mono).toBeUndefined() // palette policy preserved
    expect($pendingSkinApply.get()).toBe('mono')
    expect($backendCustomCSS.get().mono).toBe('.chat-input { font-size: 16px; }')
  })

  it('keys default-named skin CSS under the resolved desktop default', () => {
    ingestBackendSkin(skinWithCSS('default', 'body { background: red; }'), { apply: true })

    expect($backendThemes.get().default).toBeUndefined()
    // setTheme normalizes `default` → DEFAULT_SKIN_NAME ('nous'), so the CSS
    // must be findable under that name when the theme is derived.
    expect($backendCustomCSS.get().nous).toBe('body { background: red; }')
  })

  it('clears customCSS when a built-in-named skin drops the field', () => {
    ingestBackendSkin(skinWithCSS('mono', 'a { color: red; }'), { apply: true })
    expect($backendCustomCSS.get().mono).toBe('a { color: red; }')

    // Same skin, CSS removed from the YAML — the entry must go so stale rules
    // don't linger after the next apply.
    ingestBackendSkin(skin('mono'), { apply: true })

    expect($backendCustomCSS.get().mono).toBeUndefined()
  })

  it('does not populate the CSS store for non-built-in skins (converter carries it)', () => {
    ingestBackendSkin(skinWithCSS('neon', 'a { color: red; }'), { apply: true })

    expect($backendCustomCSS.get()).toEqual({})
    expect($backendThemes.get().neon?.customCSS).toBe('a { color: red; }')
  })

  it('reset clears the custom CSS store', () => {
    ingestBackendSkin(skinWithCSS('mono', 'a {}'), { apply: false })
    expect($backendCustomCSS.get().mono).toBe('a {}')

    __resetBackendSkinSync()

    expect($backendCustomCSS.get()).toEqual({})
  })

  it('ignores empty payloads', () => {
    ingestBackendSkin(undefined, { apply: true })
    ingestBackendSkin({ name: '' }, { apply: true })

    expect($pendingSkinApply.get()).toBeNull()
  })

  it('hydrates the registry from storage on load, so a persisted pick resolves before the gateway connects', async () => {
    ingestBackendSkin(skin('neon'), { apply: false })
    expect(JSON.parse(window.localStorage.getItem('hermes-desktop-backend-themes-v1') ?? '{}').neon?.name).toBe('neon')

    // Relaunch: a fresh module instance with the same storage.
    vi.resetModules()
    const fresh = await import('./backend-sync')

    expect(fresh.$backendThemes.get().neon?.name).toBe('neon')
  })

  it('paints a legacy One Dark snapshot at boot and keeps a saved highlight on reconnect', async () => {
    const snapshot = {
      name: 'one-dark',
      label: 'One-dark',
      description: 'Hermes skin',
      colors: { background: '#21252b', foreground: '#abb2bf', primary: '#c678dd' }
    }
    const savedName = 'one-dark-accent-2ea043'
    window.localStorage.setItem('hermes-desktop-backend-themes-v1', JSON.stringify({ 'one-dark': snapshot }))
    window.localStorage.setItem('hermes-desktop-theme-v2', 'one-dark')
    vi.resetModules()
    await import('./context')
    expect(document.documentElement.style.getPropertyValue('--ui-bg-chrome')).toBe('#282c34')
    expect(document.documentElement.style.getPropertyValue('--ui-text-tertiary')).toBe('#7f848e')
    expect(window.localStorage.getItem('hermes-boot-background')).toBe('#282c34')

    window.localStorage.setItem('hermes-desktop-theme-v2', savedName)
    window.localStorage.setItem(
      'hermes-desktop-user-themes-v1',
      JSON.stringify({
        [savedName]: { ...snapshot, name: savedName, accentOf: 'one-dark' }
      })
    )
    vi.resetModules()
    const context = await import('./context')
    const before = document.documentElement.style.getPropertyValue('--theme-midground')
    expect(before).not.toBe('#c678dd')
    expect(document.documentElement.style.getPropertyValue('--theme-primary')).toBe('#404754')
    const fresh = await import('./backend-sync')
    fresh.ingestBackendSkin(skin('one-dark'), { apply: false })
    expect(fresh.$pendingSkinApply.get()).toBeNull()
    expect(context.skinPref.stored('default')).toBe(savedName)
    expect(document.documentElement.style.getPropertyValue('--theme-midground')).toBe(before)
  })

  it('drops junk and built-in names from the cached registry', async () => {
    const mono = { name: 'mono', label: 'x', colors: { background: '#000', foreground: '#fff', primary: '#f0f' } }
    window.localStorage.setItem('hermes-desktop-backend-themes-v1', JSON.stringify({ mono, bad: { name: 'bad' } }))

    vi.resetModules()
    const fresh = await import('./backend-sync')

    expect(fresh.$backendThemes.get()).toEqual({})
  })

  it('tracks per-profile lastSynced baselines and backend profile skins independently', () => {
    ingestBackendSkin(skin('neon'), { apply: true, profile: 'default' })
    expect($pendingSkinApply.get()).toBe('neon')
    $pendingSkinApply.set(null)

    // Another profile applying the same skin name must not be suppressed by default's baseline.
    ingestBackendSkin(skin('neon'), { apply: true, profile: 'hermes-contributor' })
    expect($pendingSkinApply.get()).toBe('neon')
    expect($backendProfileSkins.get()).toEqual({
      default: 'neon',
      'hermes-contributor': 'neon'
    })

    // Switching back to stock default removes that profile's backend fallback without touching others.
    $pendingSkinApply.set(null)
    ingestBackendSkin(skin('default'), { apply: true, profile: 'hermes-contributor' })
    expect($pendingSkinApply.get()).toBe('default')
    expect($backendProfileSkins.get()).toEqual({ default: 'neon' })
  })

  it('records a background profile skin without clobbering the active $backendCustomCSS', () => {
    ingestBackendSkin(skinWithCSS('mono', '.active { color: gold; }'), { apply: false, profile: 'default' })
    expect($backendCustomCSS.get().mono).toBe('.active { color: gold; }')

    ingestBackendSkin(skinWithCSS('mono', '.other { color: red; }'), {
      apply: false,
      profile: 'hermes-contributor',
      background: true
    })
    expect($backendCustomCSS.get().mono).toBe('.active { color: gold; }')
    expect($backendProfileSkins.get()['hermes-contributor']).toBe('mono')
  })

  it("registers another connection's palette but never its built-in skin CSS", () => {
    ingestBackendSkin(skinWithCSS('mono', '.active { color: gold; }'), { apply: false, profile: 'default' })
    ingestBackendSkin(skinWithCSS('mono', '.remote { color: red; }'), { apply: false, activeConnection: false })
    ingestBackendSkin(skin('neon'), { apply: false, profile: 'remote', activeConnection: false })

    expect($backendCustomCSS.get().mono).toBe('.active { color: gold; }')
    expect($backendThemes.get().neon?.name).toBe('neon')
    expect($backendProfileSkins.get().remote).toBeUndefined()
  })

  it("rebuilds a profile's built-in skin CSS on a switch back exactly as live ingestion left it", () => {
    $activeGatewayProfile.set('default')
    const switchAwayAndBack = () => {
      $activeGatewayProfile.set('work')
      $activeGatewayProfile.set('default')
    }

    // `default` and `nous` share one stylesheet key; the later report wins, a stylesheet-less one clears it.
    ingestBackendSkin(skinWithCSS('default', '.stock {}'), { apply: false, profile: 'default' })
    ingestBackendSkin(skin('nous'), { apply: false, profile: 'default' })
    expect($backendCustomCSS.get().nous).toBeUndefined()
    switchAwayAndBack()
    expect($backendCustomCSS.get().nous).toBeUndefined()

    ingestBackendSkin(skinWithCSS('default', '.stock {}'), { apply: false, profile: 'default' })
    expect($backendCustomCSS.get().nous).toBe('.stock {}')
    switchAwayAndBack()
    expect($backendCustomCSS.get().nous).toBe('.stock {}')
  })

  it("registers another connection's custom skin palette without its customCSS", () => {
    ingestBackendSkin(skinWithCSS('neon', '.remote { color: red; }'), { apply: false, activeConnection: false })
    expect($backendThemes.get().neon?.name).toBe('neon')
    expect($backendThemes.get().neon?.customCSS).toBeUndefined()

    // The active connection's CSS for that name survives another connection's report.
    ingestBackendSkin(skinWithCSS('neon', '.active { color: gold; }'), { apply: false, profile: 'default' })
    ingestBackendSkin(skinWithCSS('neon', '.remote { color: red; }'), { apply: false, activeConnection: false })
    expect($backendThemes.get().neon?.customCSS).toBe('.active { color: gold; }')
  })

  it("never replaces the active connection's palette with another connection's same-named skin", () => {
    const white = { name: 'neon', colors: { background: '#ffffff', ui_accent: '#ff33aa', banner_text: '#eeeeee' } }

    ingestBackendSkin(skin('neon'), { apply: false, profile: 'default' })
    const activePalette = $backendThemes.get().neon?.colors
    ingestBackendSkin(white, { apply: false, profile: 'default', activeConnection: false })

    expect($backendThemes.get().neon?.colors).toEqual(activePalette)
    expect(JSON.parse(window.localStorage.getItem('hermes-desktop-backend-themes-v1') ?? '{}').neon.colors).toEqual(
      activePalette
    )
  })

  it("paints the picked gateway's own copy of a same-named skin, per profile, without a fresh ready", () => {
    const colored = (background: string) => ({
      name: 'neon',
      colors: { background, ui_accent: '#ff33aa', banner_text: '#eeeeee' }
    })
    const painted = () => $backendThemes.get().neon?.colors.background

    $activeGatewayProfile.set('default')
    // Gateway A on screen: dark `neon` on default, green `neon` on its background `work` profile.
    ingestBackendSkin(colored('#101020'), { apply: false, profile: 'default', connectionId: 'a' })
    ingestBackendSkin(colored('#00aa00'), { apply: false, profile: 'work', background: true, connectionId: 'a' })
    // Gateway B, not on screen, serves white `neon`.
    ingestBackendSkin(colored('#ffffff'), {
      apply: false,
      profile: 'default',
      activeConnection: false,
      connectionId: 'b'
    })
    expect(painted()).toBe('#101020')

    // A switch reuses the open sockets: no gateway.ready arrives from either side.
    activateConnectionSkins('b')
    expect(painted()).toBe('#ffffff')

    $activeGatewayProfile.set('work')
    activateConnectionSkins('a')
    expect(painted()).toBe('#00aa00')
    expect($backendProfileSkins.get()).toEqual({ default: 'neon', work: 'neon' })

    $activeGatewayProfile.set('default')
    expect(painted()).toBe('#101020')

    // Apply baselines are per gateway too: A applying `neon` never swallows B's own activation.
    ingestBackendSkin(colored('#101020'), { apply: true, profile: 'default', connectionId: 'a' })
    $pendingSkinApply.set(null)
    activateConnectionSkins('b')
    ingestBackendSkin(colored('#ffffff'), { apply: true, profile: 'default', connectionId: 'b' })
    expect($pendingSkinApply.get()).toBe('neon')
  })

  // Electron's boot seed: `window.hermesDesktop.localSkin`, read once when the module loads.
  async function bootWith(localSkin: ReturnType<typeof skin> & { customCSS?: string }, bootProfile = 'default') {
    vi.resetModules()
    vi.stubGlobal('hermesDesktop', { localSkin: { skin: localSkin, profile: bootProfile } })

    try {
      const [sync, profile] = await Promise.all([import('./backend-sync'), import('@/store/profile')])
      profile.$activeGatewayProfile.set('default')

      return { ...sync, $activeGatewayProfile: profile.$activeGatewayProfile }
    } finally {
      vi.unstubAllGlobals()
    }
  }

  it('keeps the boot-time skin when the connection on screen is first named', async () => {
    const fresh = await bootWith(skinWithCSS('mono', '.boot { color: gold; }'))
    expect(fresh.$backendProfileSkins.get()).toEqual({ default: 'mono' })

    // $activeConnectionId goes null -> 'local' before that gateway's first gateway.ready.
    fresh.activateConnectionSkins('local')
    expect(fresh.$backendProfileSkins.get()).toEqual({ default: 'mono' })
    expect(fresh.$backendCustomCSS.get()).toEqual({ mono: '.boot { color: gold; }' })
  })

  it('retires the boot-time skin once the gateway on screen reports that profile, and never gives it to that gateway', async () => {
    const fresh = await bootWith(skinWithCSS('mono', '.boot { color: gold; }'))

    // A remote primary is the first connection named, and its default profile is on the stock skin.
    fresh.activateConnectionSkins('remote')
    fresh.ingestBackendSkin({ name: 'default' }, { apply: false, profile: 'default', connectionId: 'remote' })
    expect(fresh.$backendProfileSkins.get()).toEqual({})
    expect(fresh.$backendCustomCSS.get()).toEqual({})

    fresh.activateConnectionSkins('local')
    fresh.activateConnectionSkins('remote')
    expect(fresh.$backendProfileSkins.get()).toEqual({})
    expect(fresh.$backendCustomCSS.get()).toEqual({})
  })

  it('a complete snapshot that leaves out the boot profile retires the boot-time skin', async () => {
    const fresh = await bootWith(skin('neon'), 'work')
    expect(fresh.$backendProfileSkins.get()).toEqual({ work: 'neon' })

    // gateway.ready from the launch profile `default`; `work` is on the stock skin, so
    // profile_skins omits it.
    fresh.activateConnectionSkins('local')
    fresh.ingestBackendSkin({ name: 'default' }, { apply: false, profile: 'default', connectionId: 'local' })
    fresh.retainBackendProfileSkins(new Set(['default']), 'local')
    expect(fresh.$backendProfileSkins.get()).toEqual({})

    fresh.$activeGatewayProfile.set('work')
    fresh.activateConnectionSkins('local')
    expect(fresh.$backendProfileSkins.get()).toEqual({})
  })

  it("never paints this computer's boot skin on another connection's same-named profile", async () => {
    const fresh = await bootWith(skinWithCSS('mono', '.boot { color: gold; }'))

    // A remote primary whose ready is partial (no profile_skins) and launched on `work`, not the
    // boot profile: nothing from it ever speaks for its own `default`.
    fresh.activateConnectionSkins('remote')
    fresh.ingestBackendSkin(skin('neon'), { apply: false, profile: 'work', background: true, connectionId: 'remote' })
    expect(fresh.$backendProfileSkins.get()).toEqual({ work: 'neon' })
    expect(fresh.$backendCustomCSS.get()).toEqual({})

    // Back on this computer's gateway, which has not reported yet: the boot skin is its own.
    fresh.activateConnectionSkins('local')
    expect(fresh.$backendProfileSkins.get()).toEqual({ default: 'mono' })
    expect(fresh.$backendCustomCSS.get()).toEqual({ mono: '.boot { color: gold; }' })
  })

  it('a reconnect gap that names no connection keeps the skins on screen', () => {
    $activeGatewayProfile.set('default')
    ingestBackendSkin(skinWithCSS('mono', '.local { color: gold; }'), {
      apply: false,
      profile: 'default',
      connectionId: 'local'
    })
    activateConnectionSkins('local')

    // use-gateway-request drops $connection to null on a failed reconnect attempt.
    activateConnectionSkins(null)
    expect($backendProfileSkins.get()).toEqual({ default: 'mono' })
    expect($backendCustomCSS.get()).toEqual({ mono: '.local { color: gold; }' })

    activateConnectionSkins('local')
    expect($backendProfileSkins.get()).toEqual({ default: 'mono' })
  })
})
