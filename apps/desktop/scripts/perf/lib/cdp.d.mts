/** The page side of a CDP connection the perf helpers drive (CDP below, or a test stand-in). */
export interface PageSession {
  /** Evaluate `expression` in the page and resolve with its value (returned by value, promises awaited). */
  eval(expression: string, options?: Record<string, unknown>): Promise<any>
  send(method: string, params?: Record<string, unknown>): Promise<any>
}

export interface CdpTarget {
  type: string
  url: string
  webSocketDebuggerUrl: string
  [key: string]: unknown
}

export const SELECTORS: {
  readonly composer: string
  readonly threadViewport: string
  readonly threadContent: string
  readonly assistantMessage: string
  readonly userMessage: string
  readonly turnPair: string
  readonly replyContent: string
  readonly profileRail: string
  readonly rowButton: string
}

export function discoverTarget(options?: { port?: number; match?: string; timeoutMs?: number }): Promise<CdpTarget>

export class CDP implements PageSession {
  constructor(ws: WebSocket)
  static open(url: string, options?: { timeoutMs?: number }): Promise<CDP>
  send(method: string, params?: Record<string, unknown>): Promise<any>
  on(method: string, handler: (params: any) => void): () => void
  waitFor(method: string, timeoutMs?: number): Promise<any>
  eval(expression: string, options?: Record<string, unknown>): Promise<any>
  close(): void
}

/** Rejects unless the page's `__PERF_DRIVE__` has every method in `methods`. */
export function requireDriver(cdp: Pick<PageSession, 'eval'>, methods?: readonly string[]): Promise<void>

export function typeIntoComposer(cdp: PageSession, text: string, options?: { cps?: number }): Promise<void>

export function withCpuProfile<T>(
  cdp: PageSession,
  body: () => Promise<T>,
  options?: { samplingIntervalUs?: number }
): Promise<{ result: T; profile: unknown }>

export function sleep(ms: number): Promise<void>
