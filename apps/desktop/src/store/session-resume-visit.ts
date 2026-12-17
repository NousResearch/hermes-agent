import { atom } from 'nanostores'

import type { SessionResumeRequest } from '@/store/session'

// A pop-out's explicit profile choice lasts for one visit. Keep its runtime
// through compression, even before the sidebar knows the successor id.
interface ResumeVisit {
  expiredSequence: number
  request?: SessionResumeRequest
  runtimeId?: string
}
export const $resumeVisit = atom<ResumeVisit>({ expiredSequence: 0 })

// The picker also queues requests that only focus another tile. Only the
// request consumed by the main route can replace its current visit.
export function beginResumeVisit(request: SessionResumeRequest) {
  $resumeVisit.set({ expiredSequence: $resumeVisit.get().expiredSequence, request })
}

export function rememberResumeRuntime(storedId: string, runtimeId: string | undefined, alreadyActive: boolean) {
  const visit = $resumeVisit.get()
  if (
    alreadyActive &&
    runtimeId &&
    visit.request?.ownerRoute &&
    visit.request.sessionId === storedId &&
    visit.runtimeId !== runtimeId
  ) {
    $resumeVisit.set({ ...visit, runtimeId })
  }
}

export function expireResumeVisit(handledSequence: number) {
  if (handledSequence > $resumeVisit.get().expiredSequence) {
    $resumeVisit.set({ expiredSequence: handledSequence })
  }
}
