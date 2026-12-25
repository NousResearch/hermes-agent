import type { PageSession } from './cdp.mjs'

/** True once no chat is mid-turn; false after `timeoutMs` or when the page cannot answer. */
export function waitIdle(cdp: Pick<PageSession, 'eval'>, timeoutMs: number): Promise<boolean>
