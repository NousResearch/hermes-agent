import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import type { McpAppRef } from '@/lib/tool-result-metadata'
import { connectionOwnerFor } from '@/store/connection-request'
import { $activeConnectionId } from '@/store/connections'
import { requestGatewayForAgent } from '@/store/gateway'
import { $mcpAppPanel, openMcpAppPanel } from '@/store/mcp-app-panel'
import { $activeGatewayProfile } from '@/store/profile'

// MCP Apps (spec 2026-01-26) host-side view. A tool that declares a UI carries
// `mcp_app: { view_token, resource_uri }` on its live `tool.complete`. The card
// asks the owning gateway for the view (`mcp.app.view`), renders the HTML in an
// opaque-origin sandboxed frame under a host-injected CSP, and bridges the
// view's JSON-RPC-over-postMessage to the gateway's `mcp.app.*` methods.
// Everything the view can reach is scoped by the view token server-side; the
// normal text tool row above stays the record of what the model saw.
// Ported from the MCP Apps renderer in #75828 (@oriliz).

interface McpAppView {
  arguments?: unknown
  html?: null | string
  resource_uri?: string
  result?: unknown
  status?: string
}

interface JsonRpcFrame {
  id?: null | number | string
  jsonrpc?: string
  method?: unknown
  params?: unknown
}

/** Exactly this. No same-origin (opaque origin, no host storage/DOM), no
 *  navigation of the top window, no popups, modals or form submission. */
export const MCP_APP_SANDBOX = 'allow-scripts'

/** Host policy, not the server's: the view gets inline script/style and data:
 *  images, and no network at all. Its only channel out is the bridge. */
export const MCP_APP_CSP = [
  "default-src 'none'",
  "script-src 'unsafe-inline'",
  "style-src 'unsafe-inline'",
  'img-src data:',
  'font-src data:',
  "media-src 'none'",
  "connect-src 'none'",
  "frame-src 'none'",
  "form-action 'none'",
  "base-uri 'none'"
].join('; ')

const PROTOCOL_VERSION = '2026-01-26'
const MIN_HEIGHT = 120
const MAX_HEIGHT = 800
const DEFAULT_HEIGHT = 360
/** A frame larger than this is dropped unread (serialized JSON chars). */
const MAX_FRAME_CHARS = 256 * 1024
/** Requests per window a view may make before it is refused. */
const RATE_LIMIT = 30
const RATE_WINDOW_MS = 1000
/** Proxied gateway calls one view may hold open at once. */
const MAX_IN_FLIGHT = 4
/** An untrusted write tool waits on a normal approval prompt first. */
const CALL_TOOL_TIMEOUT_MS = 10 * 60 * 1000
const VIEW_PENDING_RETRIES = 5
const VIEW_PENDING_DELAY_MS = 1000
/** Views that never send `ui/notifications/initialized` still get their data. */
const INITIALIZED_GRACE_MS = 500

/** The CSP meta goes first in the document, ahead of anything the server wrote,
 *  so no markup (a `<head>` inside a comment, an early script) can precede it.
 *  A leading doctype is kept ahead of it to stay out of quirks mode. A second
 *  policy in the server's HTML can only narrow this one, never widen it. */
export function withHostCsp(html: string): string {
  const meta = `<meta http-equiv="Content-Security-Policy" content="${MCP_APP_CSP}">`
  const doctype = /^\uFEFF?\s*<!doctype[^>]*>/i.exec(html)

  return doctype ? `<!DOCTYPE html>${meta}${html.slice(doctype[0].length)}` : `<!DOCTYPE html>${meta}${html}`
}

function clampHeight(params: unknown): number | undefined {
  const record = params && typeof params === 'object' ? (params as Record<string, unknown>) : {}
  const raw = record.height

  return typeof raw === 'number' && Number.isFinite(raw) && raw > 0
    ? Math.min(MAX_HEIGHT, Math.max(MIN_HEIGHT, Math.ceil(raw)))
    : undefined
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function hostTheme(): 'dark' | 'light' {
  return typeof document !== 'undefined' && document.documentElement.classList.contains('dark') ? 'dark' : 'light'
}

type GatewayCall = <T>(method: string, params: Record<string, unknown>, timeoutMs?: number) => Promise<T>

interface ViewOwner {
  connectionId: null | string
  profile: string
}

type CardState =
  | { kind: 'fallback' }
  | { kind: 'loading' }
  | { call: GatewayCall; kind: 'ready'; owner: ViewOwner; view: McpAppView }

/** The MCP server a `ui://<server>/...` resource names, for labels. */
export function mcpAppServerLabel(resourceUri: string): string {
  return /^ui:\/\/([^/?#]+)/i.exec(resourceUri)?.[1] || 'MCP App'
}

/** Text a view hands over through `ui/update-model-context` or `ui/message`:
 *  its text blocks, else its structured content as JSON. */
export function mcpAppContextText(params: Record<string, unknown>): string {
  const raw = params.content
  const blocks = Array.isArray(raw) ? raw : raw && typeof raw === 'object' ? [raw] : []

  const text = blocks
    .map(block => (block && typeof block === 'object' ? (block as Record<string, unknown>).text : undefined))
    .filter((value): value is string => typeof value === 'string' && value.trim() !== '')
    .join('\n\n')

  if (text.trim()) {
    return text
  }

  try {
    return params.structuredContent === undefined ? '' : JSON.stringify(params.structuredContent, null, 2)
  } catch {
    return ''
  }
}

interface McpAppCardProps {
  mcpApp: McpAppRef
  /** Fixed owner (the side panel's binding); absent = resolve from `storedId`. */
  owner?: ViewOwner
  /** Side panel only: the view offered context. Never sends anything itself. */
  onContextOffer?: (text: string) => void
  /** Inline only: move this view beside the chat. */
  onOpenBeside?: (owner: ViewOwner) => void
  /** Runtime session id the gateway knows the view under. */
  sessionId: string
  /** Stored session id the owner route is keyed by. */
  storedId: string
}

/** Mounted under a tool row whose live completion carried `mcp_app`. */
/** A JSON-RPC frame posted by THIS view's frame (opaque origin), or null. */
function frameMessage(event: MessageEvent, frameWindow: Window | null | undefined): JsonRpcFrame | null {
  const msg = event.data as JsonRpcFrame

  if (!frameWindow || event.source !== frameWindow || !msg || typeof msg !== 'object') {
    return null
  }

  return msg.jsonrpc === '2.0' && typeof msg.method === 'string' ? msg : null
}

function frameSize(msg: JsonRpcFrame): number {
  try {
    return JSON.stringify(msg).length
  } catch {
    return Number.POSITIVE_INFINITY
  }
}

function objectOr(value: unknown): object {
  return value && typeof value === 'object' ? value : {}
}

export function McpAppSlot({ mcpApp, pending }: { mcpApp?: McpAppRef; pending: boolean }) {
  const view = useSessionView()
  const sessionId = useStore(view.$runtimeId) ?? ''
  const storedId = useStore(view.$storedId) ?? sessionId

  const panel = useStore($mcpAppPanel)
  const { t } = useI18n()

  if (!sessionId || !mcpApp || pending) {
    return null
  }

  // One live frame per view: while it sits beside the chat, the row says so.
  if (panel?.viewToken === mcpApp.view_token) {
    return (
      <p
        className="px-2 py-1.5 text-[length:calc(0.7rem*var(--conversation-meta-scale,1))] text-(--ui-text-tertiary)"
        data-slot="mcp-app-in-panel"
      >
        {t.assistant.tool.mcpAppInPanel}
      </p>
    )
  }

  const openBeside = (owner: ViewOwner) =>
    openMcpAppPanel({
      connectionId: owner.connectionId,
      profile: owner.profile,
      resourceUri: mcpApp.resource_uri,
      screenConnectionId: $activeConnectionId.get(),
      screenProfile: $activeGatewayProfile.get(),
      serverLabel: mcpAppServerLabel(mcpApp.resource_uri),
      sessionId,
      storedId,
      viewToken: mcpApp.view_token
    })

  return <McpAppCard mcpApp={mcpApp} onOpenBeside={openBeside} sessionId={sessionId} storedId={storedId} />
}

export function McpAppCard({
  mcpApp,
  onContextOffer,
  onOpenBeside,
  owner: fixedOwner,
  sessionId,
  storedId
}: McpAppCardProps) {
  const { t } = useI18n()
  const iframeRef = useRef<HTMLIFrameElement>(null)
  const [state, setState] = useState<CardState>({ kind: 'loading' })
  const [height, setHeight] = useState(DEFAULT_HEIGHT)
  const { resource_uri: resourceUri, view_token: viewToken } = mcpApp

  // Resolve the gateway that owns this session, then fetch the view from it.
  useEffect(() => {
    let cancelled = false
    setState({ kind: 'loading' })

    void (async () => {
      try {
        const owner = fixedOwner ?? (await connectionOwnerFor(storedId, 'mcp.app.view'))

        if (!owner) {
          throw new Error('no gateway owns this session')
        }

        const call: GatewayCall = (method, params, timeoutMs) =>
          requestGatewayForAgent(owner.connectionId, owner.profile, method, params, timeoutMs)

        let view: McpAppView | undefined

        for (let attempt = 0; attempt <= VIEW_PENDING_RETRIES && !cancelled; attempt += 1) {
          view = await call<McpAppView>('mcp.app.view', { session_id: sessionId, view_token: viewToken })

          if (view?.status !== 'pending') {
            break
          }

          await new Promise(resolve => setTimeout(resolve, VIEW_PENDING_DELAY_MS))
        }

        if (cancelled) {
          return
        }

        if (!view || view.status === 'cancelled' || typeof view.html !== 'string' || !view.html.trim()) {
          setState({ kind: 'fallback' })

          return
        }

        setState({ call, kind: 'ready', owner: { connectionId: owner.connectionId, profile: owner.profile }, view })
      } catch {
        if (!cancelled) {
          setState({ kind: 'fallback' })
        }
      }
    })()

    return () => {
      cancelled = true
    }
    // The owner is fixed per mount (a binding never changes under a live panel).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId, storedId, viewToken])

  const view = state.kind === 'ready' ? state.view : null
  const call = state.kind === 'ready' ? state.call : null
  const srcDoc = useMemo(() => (typeof view?.html === 'string' ? withHostCsp(view.html) : ''), [view])

  // The bridge. Only the frame's own window is heard; replies go to that
  // window alone with '*' because its origin is opaque ('null').
  useEffect(() => {
    if (!view || !call) {
      return
    }

    let disposed = false
    let inFlight = 0
    let windowStart = 0
    let windowCount = 0
    let dataSent = false
    let graceTimer: ReturnType<typeof setTimeout> | undefined

    const post = (frame: Record<string, unknown>) => {
      if (!disposed) {
        iframeRef.current?.contentWindow?.postMessage({ jsonrpc: '2.0', ...frame }, '*')
      }
    }

    const sendViewData = () => {
      if (dataSent) {
        return
      }

      dataSent = true
      clearTimeout(graceTimer)
      const args = view.arguments && typeof view.arguments === 'object' ? view.arguments : {}
      post({ method: 'ui/notifications/tool-input', params: { arguments: args } })

      if (view.status === 'result' && view.result && typeof view.result === 'object') {
        post({ method: 'ui/notifications/tool-result', params: view.result })
      }
    }

    const proxy = (id: JsonRpcFrame['id'], method: string, params: Record<string, unknown>, timeoutMs?: number) => {
      inFlight += 1
      call<unknown>(method, { ...params, session_id: sessionId, view_token: viewToken }, timeoutMs)
        .then(result => post({ id, result: result ?? {} }))
        .catch(error => post({ error: { code: -32000, message: errorText(error) }, id }))
        .finally(() => {
          inFlight -= 1
        })
    }

    const initialize = (id: JsonRpcFrame['id']) => {
      post({
        id,
        result: {
          hostCapabilities: { serverResources: {}, serverTools: {} },
          hostContext: { availableDisplayModes: ['inline'], displayMode: 'inline', theme: hostTheme() },
          hostInfo: { name: 'Hermes', version: '1' },
          protocolVersion: PROTOCOL_VERSION
        }
      })
      clearTimeout(graceTimer)
      graceTimer = setTimeout(sendViewData, INITIALIZED_GRACE_MS)
    }

    const notify = (method: string, params: Record<string, unknown>) => {
      if (method === 'ui/notifications/initialized') {
        sendViewData()

        return
      }

      const next = method === 'ui/notifications/size-changed' ? clampHeight(params) : undefined

      if (next !== undefined) {
        setHeight(next)
      }
    }

    const overRate = () => {
      const now = Date.now()

      if (now - windowStart > RATE_WINDOW_MS) {
        windowStart = now
        windowCount = 0
      }

      windowCount += 1

      return windowCount > RATE_LIMIT
    }

    // Requests the view may send, each proxied to its call's own server through the gateway.
    const routes: Record<string, (id: JsonRpcFrame['id'], params: Record<string, unknown>) => void> = {
      ping: id => post({ id, result: {} }),
      'resources/read': (id, params) =>
        typeof params.uri === 'string' && params.uri
          ? proxy(id, 'mcp.app.read_resource', { uri: params.uri })
          : post({ error: { code: -32602, message: 'resources/read needs a uri' }, id }),
      'tools/call': (id, params) =>
        typeof params.name === 'string' && params.name
          ? proxy(
              id,
              'mcp.app.call_tool',
              { arguments: objectOr(params.arguments), name: params.name },
              CALL_TOOL_TIMEOUT_MS
            )
          : post({ error: { code: -32602, message: 'tools/call needs a name' }, id }),
      'ui/initialize': id => initialize(id)
    }

    // Side panel only: a view's context or message request becomes an offer
    // the user accepts in host chrome. It is never sent on the view's behalf.
    if (onContextOffer) {
      const offer = (id: JsonRpcFrame['id'], params: Record<string, unknown>) => {
        const text = mcpAppContextText(params)

        if (text) {
          onContextOffer(text)
        }

        post({ id, result: {} })
      }

      routes['ui/update-model-context'] = offer
      routes['ui/message'] = offer
    }

    const request = (msg: JsonRpcFrame, method: string, params: Record<string, unknown>) => {
      const route = Object.hasOwn(routes, method) ? routes[method] : undefined
      const refusal = !route
        ? { code: -32601, message: `Method not found: ${method}` }
        : overRate()
          ? { code: -32000, message: 'Rate limit exceeded' }
          : method !== 'ui/initialize' && method !== 'ping' && inFlight >= MAX_IN_FLIGHT
            ? { code: -32000, message: 'Too many requests in flight' }
            : null

      if (refusal || !route) {
        post({ error: refusal ?? { code: -32601, message: method }, id: msg.id })

        return
      }

      route(msg.id, params)
    }

    const onMessage = (event: MessageEvent) => {
      const msg = frameMessage(event, iframeRef.current?.contentWindow)

      if (!msg) {
        return
      }

      const hasId = typeof msg.id === 'string' || typeof msg.id === 'number'

      if (frameSize(msg) > MAX_FRAME_CHARS) {
        if (hasId) {
          post({ error: { code: -32600, message: 'Message too large' }, id: msg.id })
        }

        return
      }

      const params = objectOr(msg.params) as Record<string, unknown>

      // Notifications carry no id and get no reply.
      if (hasId) {
        request(msg, msg.method as string, params)
      } else {
        notify(msg.method as string, params)
      }
    }

    window.addEventListener('message', onMessage)

    return () => {
      disposed = true
      clearTimeout(graceTimer)
      window.removeEventListener('message', onMessage)
    }
  }, [call, onContextOffer, sessionId, view, viewToken])

  if (state.kind === 'loading') {
    return <div data-mcp-app-state="loading" data-slot="mcp-app-card" />
  }

  if (state.kind === 'fallback') {
    return (
      <p
        className="px-2 py-1.5 text-[length:calc(0.7rem*var(--conversation-meta-scale,1))] text-(--ui-text-tertiary)"
        data-mcp-app-state="fallback"
        data-slot="mcp-app-fallback"
      >
        {t.assistant.tool.mcpAppUnavailable}
      </p>
    )
  }

  return (
    <div
      className="mt-1 overflow-hidden rounded-[0.3125rem] border border-(--ui-stroke-tertiary) bg-(--ui-surface-primary,transparent)"
      data-mcp-app-state="ready"
      data-mcp-app-uri={resourceUri}
      data-slot="mcp-app-card"
    >
      <iframe
        className="block w-full border-0"
        data-slot="mcp-app-frame"
        onError={() => setState({ kind: 'fallback' })}
        ref={iframeRef}
        referrerPolicy="no-referrer"
        sandbox={MCP_APP_SANDBOX}
        srcDoc={srcDoc}
        style={{ height }}
        title={resourceUri || 'MCP App'}
      />
      {onOpenBeside && state.kind === 'ready' && (
        <div className="flex justify-end border-t border-(--ui-stroke-tertiary) px-1.5 py-1">
          <Button data-slot="mcp-app-open-beside" onClick={() => onOpenBeside(state.owner)} size="xs" variant="ghost">
            {t.assistant.tool.mcpAppOpenBeside}
          </Button>
        </div>
      )}
    </div>
  )
}
