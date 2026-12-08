// Slash-command layer: local command replies, usage hints, RPC error copy.
// Owned namespaces: `slash`, `rpc`.
// Slash-command NAMES stay identifiers — only descriptions/replies live here.

export const slashEn = {
  slash: {
    // {0}=old command name, {1}=its new form (both without the leading slash); same words as the
    // backend's `commands.retired` notice.
    retired: (old: string, next: string) => `\`/${old}\` is now \`/${next}\`.`
  },
  rpc: {
    requestFailed: 'request failed'
  }
}
