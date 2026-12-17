import type { SessionOwnerScope } from '@/store/session-request-router'

/** Where a held view's runtime runs its first turn: the created folder and owner. */
export interface HeldViewTurn {
  cwd: null | string
  owner: SessionOwnerScope
}

export interface SessionCreateOverrides {
  /** Renderer-only handoff, fired at the stored-id assignment before navigation. */
  onComposerScopeAssigned?: (scope: string) => void
  /** Fired once the created runtime has its state slice, before the view moves onto it. */
  onRuntimeCreated?: (runtimeId: string, storedSessionId: string | null) => void
  /** Takes the view publication (route, selection, active runtime) to run later, after the
   *  caller's own first request is on the wire. The caller runs exactly one of the two on every
   *  path: `publish` (false when the user has left for another chat meanwhile: it abandoned
   *  instead) or, when the caller itself aborts, `abandon`. `turn` is the folder and owner the
   *  published view will give the runtime, known before the caller's request leaves. */
  holdViewPublish?: (publish: () => boolean, abandon: () => void, turn?: HeldViewTurn) => void
  /** The chat of a voice call the live voice answers itself: the user's first words to it. */
  voiceChat?: string
}

export type CreateBackendSessionForSend = (
  preview?: string | null,
  createOverrides?: SessionCreateOverrides
) => Promise<string | null>
