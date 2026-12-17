import { atom } from 'nanostores'

import { $sessionResumeRequest } from '@/store/session'

// A pop-out's explicit profile choice lasts for one visit. Keep its runtime
// through compression, even before the sidebar knows the successor id.
interface ResumeVisit {
  bound?: { runtimeId: string; sequence: number }
  expiredSequence: number
}
export const $resumeVisit = atom<ResumeVisit>({ expiredSequence: 0 })

export function rememberResumeRuntime(storedId: string, runtimeId: null | string, alreadyActive: boolean) {
  const request = $sessionResumeRequest.get()
  const visit = $resumeVisit.get()
  if (
    alreadyActive &&
    runtimeId &&
    request?.ownerRoute &&
    request.sessionId === storedId &&
    request.sequence > visit.expiredSequence &&
    (visit.bound?.sequence !== request.sequence || visit.bound.runtimeId !== runtimeId)
  ) {
    $resumeVisit.set({ ...visit, bound: { runtimeId, sequence: request.sequence } })
  }
}

export function expireResumeVisit(handledSequence: number) {
  if (handledSequence > $resumeVisit.get().expiredSequence) {
    $resumeVisit.set({ expiredSequence: handledSequence })
  }
}
