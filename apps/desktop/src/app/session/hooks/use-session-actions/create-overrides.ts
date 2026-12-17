import type { ConfirmedSubmitGuard } from '@/app/chat/composer/confirmed-submit'

export interface SessionCreateOverrides {
  /** A confirmed submit's create barrier (confirmed-create.ts): the captured route and the
   *  created chat's initial model must match, else it settles `mismatch` and nothing is sent. */
  confirmed?: ConfirmedSubmitGuard
  /** Renderer-only handoff, fired at the stored-id assignment before navigation. */
  onComposerScopeAssigned?: (scope: string) => void
  /** Fired once the created runtime has its state slice, before the view moves onto it. */
  onRuntimeCreated?: (runtimeId: string, storedSessionId: string | null) => void
  /** Takes the view publication (route, selection, active runtime) to run later, after the
   *  caller's own first request is on the wire. The caller runs exactly one of the two on every
   *  path: `publish` (false when the user has left for another chat meanwhile: it abandoned
   *  instead) or, when the caller itself aborts, `abandon`. */
  holdViewPublish?: (publish: () => boolean, abandon: () => void) => void
  /** The chat of a voice call the live voice answers itself: the user's first words to it. */
  voiceChat?: string
}

export type CreateBackendSessionForSend = (
  preview?: string | null,
  createOverrides?: SessionCreateOverrides
) => Promise<string | null>
