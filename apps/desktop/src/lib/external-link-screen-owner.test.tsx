// A link clicked in a remote bot's chat opens in that bot's own Screen when its
// host has one; every other case keeps the in-app browser (or the OS browser).
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { openScreenLink } from '@/plugins/hermes-bots/screen-link'
import { setAlwaysExternalLinks } from '@/store/external-links'
import { $previewTabs, closeRightRail } from '@/store/preview'

import { ExternalLink, openLink } from './external-link'
import { LinkOwnerProvider } from './link-owner'

vi.mock('@/plugins/hermes-bots/screen-link', () => ({ openScreenLink: vi.fn() }))

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initialHermesDesktop = desktopWindow.hermesDesktop
const openExternal = vi.fn().mockResolvedValue(undefined)
const remote = { connectionId: 'r730', profile: 'agtech', mode: 'remote' as const }
const tick = () => new Promise(resolve => setTimeout(resolve, 0))

beforeEach(() => {
  desktopWindow.hermesDesktop = {
    fetchLinkTitle: vi.fn().mockResolvedValue(''),
    openExternal
  } as unknown as Window['hermesDesktop']
  vi.mocked(openScreenLink).mockReset().mockResolvedValue(true)
  openExternal.mockClear()
})

afterEach(() => {
  closeRightRail()
  setAlwaysExternalLinks(false)
  cleanup()

  if (initialHermesDesktop) {
    desktopWindow.hermesDesktop = initialHermesDesktop
  } else {
    delete desktopWindow.hermesDesktop
  }
})

describe('chat links follow the bot that owns the chat', () => {
  it('sends a remote bot chat link to that bot’s Screen instead of the right rail', async () => {
    render(
      <LinkOwnerProvider value={{ owner: remote, isCurrent: () => true }}>
        <ExternalLink href="https://example.com/remote">Remote link</ExternalLink>
      </LinkOwnerProvider>
    )

    fireEvent.click(screen.getByRole('link', { name: 'Remote link' }))

    await waitFor(() =>
      expect(openScreenLink).toHaveBeenCalledWith(remote, 'https://example.com/remote', expect.any(Function))
    )
    await tick()
    expect($previewTabs.get()).toHaveLength(0)
    expect(openExternal).not.toHaveBeenCalled()
  })

  it('falls back to the right rail when the bot’s host has no Screen or no display.openUrl', async () => {
    vi.mocked(openScreenLink).mockResolvedValue(false)

    openLink('https://example.com/no-screen', { owner: remote })

    await waitFor(() => expect($previewTabs.get().at(-1)?.target.url).toBe('https://example.com/no-screen'))
    expect(openExternal).not.toHaveBeenCalled()
  })

  it('falls back to the right rail when the Screen path throws', async () => {
    vi.mocked(openScreenLink).mockRejectedValue(new Error('boom'))

    openLink('https://example.com/throws', { owner: remote })

    await waitFor(() => expect($previewTabs.get().at(-1)?.target.url).toBe('https://example.com/throws'))
  })

  it('opens nothing once the user has left the chat the link was in', async () => {
    vi.mocked(openScreenLink).mockResolvedValue(false)

    openLink('https://example.com/left', { owner: remote, isCurrent: () => false })

    await waitFor(() => expect(openScreenLink).toHaveBeenCalled())
    await tick()
    expect($previewTabs.get()).toHaveLength(0)
  })

  it('keeps local bot chats on the right rail', async () => {
    openLink('https://example.com/local', { owner: { connectionId: 'local', profile: 'default' } })

    await waitFor(() => expect($previewTabs.get().at(-1)?.target.url).toBe('https://example.com/local'))
    expect(openScreenLink).not.toHaveBeenCalled()
  })

  it('keeps the OS-browser escapes ahead of the Screen', () => {
    openLink('https://example.com/escape', { native: true, owner: remote })
    setAlwaysExternalLinks(true)
    openLink('https://example.com/always', { owner: remote })

    expect(openExternal).toHaveBeenCalledWith('https://example.com/escape')
    expect(openExternal).toHaveBeenCalledWith('https://example.com/always')
    expect(openScreenLink).not.toHaveBeenCalled()
  })

  it('keeps connector authorization links on the local browser', () => {
    const url = 'https://connect.composio.dev/link/local-handshake'

    openLink(url, { owner: remote })

    expect(openExternal).toHaveBeenCalledWith(url)
    expect(openScreenLink).not.toHaveBeenCalled()
  })
})
