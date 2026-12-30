import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { renderHook, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ReactNode } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile, setSessionOwnerResolver } from '@/api/client'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { installBrowserDesktopBridge } from '@/lib/browser-desktop-bridge'
import { $connection } from '@/store/session'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { useMediaPlaybackSrc } from './use-media-playback-src'

const win = window

afterEach(() => {
  setSessionOwnerResolver(null)
  clearWebappSession()
  Reflect.deleteProperty(win, 'hermesDesktop')
  setApiRequestConnection(null)
  setApiRequestProfile(null)
  $connection.set(null)
  window.dispatchEvent(new Event('beforeunload'))
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

it.each([
  { expected: 'foreground', name: 'main thread (control)', scope: MAIN_COMPOSER_SCOPE },
  {
    expected: 'tile-owner',
    name: 'background tile',
    scope: {
      ...MAIN_COMPOSER_SCOPE,
      connectionId: LOCAL_CONNECTION_ID,
      profile: 'tile-owner',
      target: 'tile:t' as const
    }
  }
])('a transcript video streams on its scope owner: $name', async ({ expected, scope }) => {
  seedWebappSession('served-token')

  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: URL) =>
      input.pathname === '/api/files/ticket'
        ? new Response(JSON.stringify({ ticket: 'scope-ticket' }), { status: 200 })
        : new Response('{}', { status: 404 })
    )
  )
  expect(installBrowserDesktopBridge()).toBe(true)
  setApiRequestConnection(LOCAL_CONNECTION_ID)
  setApiRequestProfile('foreground')
  $connection.set({ connectionId: LOCAL_CONNECTION_ID, mode: 'remote', profile: 'foreground' } as never)

  const wrapper = ({ children }: { children: ReactNode }) => (
    <ComposerScopeProvider value={scope}>{children}</ComposerScopeProvider>
  )

  const { result } = renderHook(() => useMediaPlaybackSrc('/srv/tile-owner/clip.mp4'), { wrapper })

  await waitFor(() => expect(result.current.src).not.toBe(''))
  expect(new URL(result.current.src).searchParams.get('profile')).toBe(expected)
})

it.each([
  {
    connection: { connectionId: LOCAL_CONNECTION_ID, mode: 'local', profile: 'default' },
    expected: 'hermes-media://remote/%2Fhome%2Fuser%2Fclip.mp4?connectionId=vps&profile=research',
    name: 'remote tile while foreground is local',
    path: '/home/user/clip.mp4',
    scope: { ...MAIN_COMPOSER_SCOPE, connectionId: 'vps', profile: 'research', target: 'tile:remote' as const }
  },
  {
    connection: { connectionId: 'vps', mode: 'remote', profile: 'default' },
    expected: 'hermes-media://remote/%2Ftmp%2Fclip.mp4?connectionId=local&profile=default',
    name: 'local tile while foreground is remote',
    path: '/tmp/clip.mp4',
    scope: {
      ...MAIN_COMPOSER_SCOPE,
      connectionId: LOCAL_CONNECTION_ID,
      profile: 'default',
      target: 'tile:local' as const
    }
  },
  {
    connection: { connectionId: 'vps', mode: 'remote', profile: 'default' },
    expected: 'hermes-media://remote/%2Fhome%2Fuser%2Fclip.mp4?connectionId=vps&profile=research',
    name: 'non-foreground remote profile tile',
    path: '/home/user/clip.mp4',
    scope: { ...MAIN_COMPOSER_SCOPE, connectionId: 'vps', profile: 'research', target: 'tile:profile' as const }
  }
])('Electron transcript video routes by scope owner: $name', async ({ connection, expected, path, scope }) => {
  Object.assign(win, { hermesDesktop: {} })
  $connection.set(connection as never)

  const wrapper = ({ children }: { children: ReactNode }) => (
    <ComposerScopeProvider value={scope}>{children}</ComposerScopeProvider>
  )

  const { result } = renderHook(() => useMediaPlaybackSrc(path), { wrapper })

  await waitFor(() => expect(result.current.src).not.toBe(''))
  expect(result.current.src).toBe(expected)
})

it('routes an Electron local tile through its owner backend on an untagged remote primary with a known local session', async () => {
  Object.assign(win, { hermesDesktop: {} })
  $connection.set({ authMode: 'oauth', mode: 'remote', profile: 'default' } as never)
  setSessionOwnerResolver(id => (id === 'sess-local' ? { connectionId: LOCAL_CONNECTION_ID, profile: 'laptop' } : null))

  const scope = {
    ...MAIN_COMPOSER_SCOPE,
    connectionId: LOCAL_CONNECTION_ID,
    profile: 'laptop',
    target: 'tile:local' as const
  }
  const view = {
    ...PRIMARY_SESSION_VIEW,
    $runtimeId: atom<null | string>(null),
    $storedId: atom<null | string>('sess-local')
  }

  const wrapper = ({ children }: { children: ReactNode }) => (
    <ComposerScopeProvider value={scope}>
      <SessionViewProvider value={view as never}>{children}</SessionViewProvider>
    </ComposerScopeProvider>
  )

  const { result } = renderHook(() => useMediaPlaybackSrc('/tmp/clip.mp4'), { wrapper })

  await waitFor(() => expect(result.current.src).not.toBe(''))
  expect(result.current.src).toBe(
    'hermes-media://remote/%2Ftmp%2Fclip.mp4?connectionId=local&profile=laptop&sessionId=sess-local'
  )
})
