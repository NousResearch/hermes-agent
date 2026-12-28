import type { SessionMessagesResponse } from '@/types/hermes'

/** The backend predates the reads `/undo`, `/retry` and `/history` make over REST. */
export class HistoryReadsUnsupportedError extends Error {
  constructor() {
    super('This backend does not serve history reads over REST.')
    this.name = 'HistoryReadsUnsupportedError'
  }
}

/** Throws unless the backend that served *page* names the capability (an older one names none). */
export function requireHistoryReads(page: SessionMessagesResponse): SessionMessagesResponse {
  if (!page.capabilities?.includes('session-history-reads-v1')) {
    throw new HistoryReadsUnsupportedError()
  }

  return page
}
