export interface SessionCreateOverrides {
  /** Renderer-only handoff, fired at the stored-id assignment before navigation. */
  onComposerScopeAssigned?: (scope: string) => void
  /** Fired once the created runtime has its state slice, before the view moves onto it. */
  onRuntimeCreated?: (runtimeId: string, storedSessionId: string | null) => void
  /** Takes the view publication (route, selection, sidebar row) to run later, after the caller's
   *  own first request is on the wire. The caller must run it on every path, abort included. */
  holdViewPublish?: (publish: () => void) => void
  /** The chat of a voice call the live voice answers itself: the user's first words to it. */
  voiceChat?: string
}

export type CreateBackendSessionForSend = (
  preview?: string | null,
  createOverrides?: SessionCreateOverrides
) => Promise<string | null>
