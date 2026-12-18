import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider, resolveTranslations } from '@/i18n'

const request = vi.hoisted(() => vi.fn())

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: request
}))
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

function renderCard(onContextOffer?: (text: string) => void) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <McpAppCard mcpApp={REF} onContextOffer={onContextOffer} sessionId="rt-1" storedId="stored-1" />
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
  it('renders an allow-scripts-only sandbox whose srcdoc leads with the host CSP', async () => {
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

  it('hands a view context request to the side panel as an offer, never as a send', async () => {
    const select = {
      id: 9,
      jsonrpc: '2.0',
      method: 'ui/update-model-context',
      params: { content: [{ text: 'row 3', type: 'text' }] }
    }

    // Inline: the method stays unsupported.
    request.mockResolvedValueOnce(VIEW)
    const inline = renderCard()
    const inlineChild = (await findFrame(inline.container)).contentWindow!
    await act(async () => undefined)
    const inlinePosted = vi.spyOn(inlineChild, 'postMessage').mockImplementation(() => undefined)
    act(() => frameFrom(inlineChild, select))
    expect(inlinePosted).toHaveBeenLastCalledWith(
      { error: { code: -32601, message: 'Method not found: ui/update-model-context' }, id: 9, jsonrpc: '2.0' },
      '*'
    )
    cleanup()

    // Side panel: the text becomes an offer; nothing reaches the gateway.
    const offers: string[] = []
    request.mockReset()
    request.mockResolvedValueOnce(VIEW)
    const panel = renderCard(text => offers.push(text))
    const child = (await findFrame(panel.container)).contentWindow!
    await act(async () => undefined)
    const posted = vi.spyOn(child, 'postMessage').mockImplementation(() => undefined)
    act(() => frameFrom(child, select))
    act(() =>
      frameFrom(child, {
        id: 10,
        jsonrpc: '2.0',
        method: 'ui/message',
        params: { content: { text: 'send this', type: 'text' }, role: 'user' }
      })
    )

    expect(offers).toEqual(['row 3', 'send this'])
    expect(posted).toHaveBeenCalledWith({ id: 9, jsonrpc: '2.0', result: {} }, '*')
    expect(request).toHaveBeenCalledTimes(1) // the view fetch only
  })
})
