/**
 * Where a registry connection id currently leads, as one comparable value. An id is only a name: an
 * edit can point it at another machine while a dialog that listed it is still open. An action the
 * user confirmed against a connection binds to this key and is refused when the key changed.
 *
 * Non-secret dial fields only, so the renderer computes the same key from its sanitized registry
 * row. Standalone (no `import 'electron'`) so both processes and `node --test` load it.
 */
export interface ConnectionTargetFields {
  kind: string
  url?: null | string
  authMode?: null | string
  org?: null | string
  host?: null | string
  user?: null | string
  port?: null | number
  keyPath?: null | string
  remoteHermesPath?: null | string
  remoteProfile?: null | string
}

export function connectionTargetKey(connection: ConnectionTargetFields): string {
  return JSON.stringify([
    connection.kind,
    connection.url ?? null,
    connection.authMode ?? null,
    connection.org ?? null,
    connection.host ?? null,
    connection.user ?? null,
    connection.port ?? null,
    connection.keyPath ?? null,
    connection.remoteHermesPath ?? null,
    connection.remoteProfile ?? null
  ])
}
