/**
 * The error kinds Desktop's SSH gateway attach throws (apps/desktop/electron/ssh-gateway-attach.ts):
 * the host's gateway refused, never answered, or answered something Desktop cannot use. Their
 * message is the reason (the gateway's own `gateway <state>: <reason>` lines where it gave them),
 * so the SSH-key and reachability glosses for transport failures must never replace it.
 *
 * main carries the kind as `kind` on the thrown error and as `sshError` on the boot/connect error,
 * and as a message tag across IPC (sshGatewayAttachIpcError).
 */
export const SSH_GATEWAY_ATTACH_ERROR_KINDS = [
  'gateway-probe-indeterminate',
  'gateway-attach-refused',
  'gateway-attach-retry',
  'gateway-attach-protocol',
  'gateway-not-running',
  'gateway-stopped',
  'gateway-changed',
  'gateway-profile-refused',
  'gateway-ticket-refused'
] as const

export type SshGatewayAttachErrorKind = (typeof SSH_GATEWAY_ATTACH_ERROR_KINDS)[number]

export function isSshGatewayAttachErrorKind(kind: unknown): kind is SshGatewayAttachErrorKind {
  return typeof kind === 'string' && (SSH_GATEWAY_ATTACH_ERROR_KINDS as readonly string[]).includes(kind)
}

// ipcRenderer.invoke rejects with a plain Error carrying only the message (wrapped as
// `Error invoking remote method '<channel>': Error: <message>`), so main puts the kind at the
// front of the message and the renderer reads it back and strips it before showing the text.
const IPC_TAGGED_MESSAGE = /^(?:Error invoking remote method '[^']+': (?:\w*Error: )?)?\[ssh-gateway-attach:([a-z-]+)\] ([\s\S]*)$/

/** main side: the error to reject an IPC call with, so the attach kind survives the boundary. */
export function sshGatewayAttachIpcError(error: unknown): unknown {
  const kind = sshGatewayAttachErrorKind(error)

  if (!kind || decodeSshGatewayAttachIpcMessage((error as Error).message)) {
    return error
  }

  return Object.assign(new Error(`[ssh-gateway-attach:${kind}] ${String((error as Error).message ?? '')}`), { kind })
}

/** An `ipcMain.handle` handler whose SSH gateway attach failure keeps its kind across invoke(). */
export function withSshGatewayAttachKind<A extends unknown[], R>(handler: (...args: A) => Promise<R>) {
  return (...args: A): Promise<R> =>
    handler(...args).catch((error: unknown) => {
      throw sshGatewayAttachIpcError(error)
    })
}

/** The kind and the user-facing message of a tagged IPC rejection message, or null. */
export function decodeSshGatewayAttachIpcMessage(
  text: unknown
): null | { kind: SshGatewayAttachErrorKind; message: string } {
  const match = typeof text === 'string' ? text.match(IPC_TAGGED_MESSAGE) : null

  return match && isSshGatewayAttachErrorKind(match[1]) ? { kind: match[1], message: match[2] } : null
}

/** An error's attach kind, from `kind` (thrown), `sshError` (main's boot/connect wrapper) or an IPC tag. */
export function sshGatewayAttachErrorKind(error: unknown): null | SshGatewayAttachErrorKind {
  if (typeof error === 'string') {
    return decodeSshGatewayAttachIpcMessage(error)?.kind ?? null
  }

  if (!error || typeof error !== 'object') {
    return null
  }

  const { kind, message, sshError } = error as { kind?: unknown; message?: unknown; sshError?: unknown }

  if (isSshGatewayAttachErrorKind(kind)) {
    return kind
  }

  return isSshGatewayAttachErrorKind(sshError) ? sshError : (decodeSshGatewayAttachIpcMessage(message)?.kind ?? null)
}
