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
