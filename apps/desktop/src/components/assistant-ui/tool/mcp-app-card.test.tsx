import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider, resolveTranslations } from '@/i18n'

const request = vi.hoisted(() => vi.fn())

vi.mock('@/store/gateway', () => ({ requestGatewayForAgent: request }))
vi.mock('@/store/connection-request', () => ({
  connectionOwnerFor: vi.fn(async () => ({ connectionId: 'conn-1', profile: 'work' }))
}))

const { MCP_APP_CSP, McpAppCard } = await import('./mcp-app-card')

const en = resolveTranslations('en')
const REF = { resource_uri: 'ui://demo/app.html', view_token: 'tok-123' }

const VIEW = {
  arguments: { q: 'x' },
  html: '<!doctype html><html><head></head><body><script>1</script></body></html>',
  resource_uri: REF.resource_uri,
  result: { content: [{ text: 'ok', type: 'text' }] },
  status: 'result',
  tool: { name: 'demo' }
}

function renderCard() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <McpAppCard mcpApp={REF} sessionId="rt-1" storedId="stored-1" />
    </I18nProvider>
  )
}

async function findFrame(root: HTMLElement): Promise<HTMLIFrameElement> {
  return waitFor(() => {
    const frame = root.querySelector<HTMLIFrameElement>('[data-slot="mcp-app-frame"]')

    if (!frame) {
      throw new Error('frame not mounted')
    }

    return frame
  })
}

function frameFrom(source: MessageEventSource | null, data: unknown) {
  window.dispatchEvent(new MessageEvent('message', { data, source }))
}

beforeEach(() => request.mockReset())
afterEach(cleanup)

describe('McpAppCard', () => {
  it('renders the view in a sandbox inside a shell, with the host policy and WebRTC removal first', async () => {
    request.mockResolvedValueOnce(VIEW)
    const { container } = renderCard()

    const frame = await findFrame(container)

    expect(frame.getAttribute('sandbox')).toBe('allow-scripts')
    expect(frame.hasAttribute('src')).toBe(false)
    const srcdoc = frame.getAttribute('srcdoc') ?? ''
    expect(
      srcdoc.startsWith(`<!DOCTYPE html><meta http-equiv="Content-Security-Policy" content="${MCP_APP_CSP}">`)
    ).toBe(true)
    expect(MCP_APP_CSP).toContain("connect-src 'none'")
    // The shell's policy is what stops the view navigating itself off to a server.
    expect(MCP_APP_CSP).toContain("frame-src 'none'")

    const view = new DOMParser().parseFromString(srcdoc, 'text/html').querySelector('iframe')
    const inner = view?.getAttribute('srcdoc') ?? ''
    expect(view?.getAttribute('sandbox')).toBe('allow-scripts')
    expect(
      inner.startsWith(`<!DOCTYPE html><meta http-equiv="Content-Security-Policy" content="${MCP_APP_CSP}">`)
    ).toBe(true)
    expect(inner.indexOf('RTCPeerConnection')).toBeGreaterThan(0)
    expect(inner.indexOf('RTCPeerConnection')).toBeLessThan(inner.indexOf('<script>1</script>'))
    expect(request).toHaveBeenCalledWith(
      'conn-1',
      'work',
      'mcp.app.view',
      { session_id: 'rt-1', view_token: 'tok-123' },
      undefined
    )
  })

  it('ignores frames from other windows and routes tools/call with the view token', async () => {
    request.mockResolvedValueOnce(VIEW)
    const { container } = renderCard()

    const frame = await findFrame(container)

    const child = frame.contentWindow!
    const posted = vi.spyOn(child, 'postMessage').mockImplementation(() => undefined)
    request.mockResolvedValue({ content: [{ text: 'done', type: 'text' }] })

    const call = { id: 7, jsonrpc: '2.0', method: 'tools/call', params: { arguments: { a: 1 }, name: 'add' } }

    act(() => frameFrom(window, call))
    act(() => frameFrom(null, call))
    expect(request).toHaveBeenCalledTimes(1)

    act(() => frameFrom(child, call))
    await waitFor(() =>
      expect(posted).toHaveBeenCalledWith(
        { id: 7, jsonrpc: '2.0', result: { content: [{ text: 'done', type: 'text' }] } },
        '*'
      )
    )
    expect(request).toHaveBeenLastCalledWith(
      'conn-1',
      'work',
      'mcp.app.call_tool',
      { arguments: { a: 1 }, name: 'add', session_id: 'rt-1', view_token: 'tok-123' },
      expect.any(Number)
    )

    act(() => frameFrom(child, { id: 8, jsonrpc: '2.0', method: 'ui/open-link', params: {} }))
    expect(posted).toHaveBeenLastCalledWith(
      { error: { code: -32601, message: 'Method not found: ui/open-link' }, id: 8, jsonrpc: '2.0' },
      '*'
    )
  })

  it('falls back to a text note when the view cannot be fetched', async () => {
    request.mockRejectedValueOnce(new Error('unknown view'))
    const { container } = renderCard()

    expect(await screen.findByText(en.assistant.tool.mcpAppUnavailable)).toBeTruthy()
    expect(container.querySelector('[data-slot="mcp-app-fallback"]')).not.toBeNull()
    expect(container.querySelector('iframe')).toBeNull()
  })
})
