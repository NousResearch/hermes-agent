/**
 * The error kinds Desktop's SSH gateway attach throws (apps/desktop/electron/ssh-gateway-attach.ts):
 * the host's gateway refused, never answered, or answered something Desktop cannot use. Their
 * message is the reason (the gateway's own `gateway <state>: <reason>` lines where it gave them),
 * so the SSH-key and reachability glosses for transport failures must never replace it.
 *
 * main carries the kind as `kind` on the thrown error and as `sshError` on the boot/connect error.
 */
export const SSH_GATEWAY_ATTACH_ERROR_KINDS = [
  'gateway-probe-indeterminate',
  'gateway-attach-refused',
  'gateway-attach-retry',
  'gateway-attach-protocol',
  'gateway-not-running',
  'gateway-changed',
  'gateway-profile-refused',
  'gateway-ticket-refused'
] as const

export type SshGatewayAttachErrorKind = (typeof SSH_GATEWAY_ATTACH_ERROR_KINDS)[number]

export function isSshGatewayAttachErrorKind(kind: unknown): kind is SshGatewayAttachErrorKind {
  return typeof kind === 'string' && (SSH_GATEWAY_ATTACH_ERROR_KINDS as readonly string[]).includes(kind)
}

/** An error's attach kind, from `kind` (thrown) or `sshError` (main's boot/connect wrapper). */
export function sshGatewayAttachErrorKind(error: unknown): null | SshGatewayAttachErrorKind {
  if (!error || typeof error !== 'object') {
    return null
  }

  const { kind, sshError } = error as { kind?: unknown; sshError?: unknown }

  return isSshGatewayAttachErrorKind(kind) ? kind : isSshGatewayAttachErrorKind(sshError) ? sshError : null
}
