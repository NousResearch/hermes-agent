/** Errors the client rejects with; each message says what to do next. */

/** The gateway (or the `hermes` CLI that attaches to it) is too old for this client. Retrying will not help. */
export class IncompatibleGatewayError extends Error {
  override name = 'IncompatibleGatewayError'
}

/** `hermes gateway attach` could not hand out a connection (no gateway, CLI missing, refused). */
export class AttachError extends Error {
  override name = 'AttachError'
}

/** The gateway that answered serves another profile than the one asked for. */
export class ProfileMismatchError extends Error {
  override name = 'ProfileMismatchError'
}

/** A gateway restart lost this turn mid-run: it neither finished nor will be re-run, and the prompts queued
 *  behind it wait until it is acknowledged with `thread.discardLostTurn(error)`. */
export class LostTurnError extends Error {
  override name = 'LostTurnError'

  constructor(readonly admissionId: string, readonly executionGeneration: number | null) {
    super(`Turn ${admissionId} was lost when the Hermes gateway restarted; it was not re-run. `
      + 'Call thread.discardLostTurn(error) to let queued prompts continue.')
  }
}
