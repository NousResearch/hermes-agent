import type { Translations } from '@/i18n'

/** What to tell the user for the kind main reported with an SSH failure; undefined for an unclassified one,
 *  whose own error text says more than any sentence here. */
export function sshFailureCopy(
  g: Translations['settings']['gateway'],
  kind: null | string | undefined
): string | undefined {
  const copy: Record<string, string> = {
    'auth-failed': g.sshErrAuth,
    'hermes-not-found': g.sshErrNotInstalled,
    'host-key-changed': g.sshErrHostKey,
    'interactive-auth': g.sshErrInteractiveAuth,
    timeout: g.sshErrTimeout,
    unreachable: g.sshErrUnreachable,
    'unsupported-platform': g.sshErrPlatform,
    'update-required': g.sshErrUpdateRequired
  }

  return kind ? copy[kind] : undefined
}
