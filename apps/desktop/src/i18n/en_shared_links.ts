import type { Translations } from './types'

// Settings → Sessions → Shared links: chats published with a sharing plugin.
export const enSharedLinks: Translations['settings']['sessions']['sharedLinks'] = {
  title: 'Shared links',
  intro:
    'Chats this agent published with a sharing plugin. Revoke deletes the public copy; Forget only removes the record from this list and the link keeps working.',
  emptyTitle: 'No shared links',
  emptyDesc: 'Chats you share with the /share command appear here.',
  unsupported: 'This Hermes cannot list shared links yet. Update it to manage them here.',
  failedLoad: 'Could not load shared links',
  selectAll: 'Select all live links',
  revoke: 'Revoke',
  retry: 'Retry',
  retryFailed: 'Retry failed',
  check: 'Check',
  checkFailed: 'Could not check the link',
  forget: 'Forget',
  forgetTitle: 'Forget this record?',
  forgetBody: 'Only this list forgets it. The link stays public for anyone who has it.',
  forgetFailed: 'Could not forget the record',
  revokeFailed: 'Could not revoke the links',
  recipientCopies: 'Anyone who already opened a link may have saved a copy; revoking cannot remove those.',
  statusShared: 'Shared',
  statusRevoked: 'Revoked',
  verifiedLive: 'Link opens',
  verifiedGone: 'Link no longer opens',
  audienceLink: 'Anyone with the link',
  revokeConfirmTitle: n => `Revoke ${n} shared link${n === 1 ? '' : 's'}?`,
  revokeSelected: n => `Revoke ${n}`,
  revokedCount: n => `${n} link${n === 1 ? '' : 's'} revoked.`,
  partialFailure: (failed, total) =>
    `${failed} of ${total} could not be revoked. They are still shared; retry when the provider is reachable.`,
  lastError: message => `Last attempt failed: ${message}`,
  chats: n => `${n} chat${n === 1 ? '' : 's'}`,
  select: id => `Select ${id}`
}
