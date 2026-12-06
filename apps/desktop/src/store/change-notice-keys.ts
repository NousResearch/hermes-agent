/** Canonical key normalizers shared by change-notice routing (`live-sync.ts`),
 *  delta-refresh watermarks (`delta-refresh-watermarks.ts`), and delta consumers. */

/** Canonical connection key for change notices: `'local'`, `''`, `null`, `undefined` share `null`. */
export function normalizeChangeConnectionId(connectionId: null | string | undefined): null | string {
  const trimmed = String(connectionId ?? '').trim()

  return !trimmed || trimmed === 'local' ? null : trimmed
}

/** Canonical profile key for change notices (matches `store/profile.ts` without a circular import). */
export function normalizeChangeProfile(profile: null | string | undefined): string {
  return (
    String(profile ?? '')
      .trim()
      .toLowerCase() || 'default'
  )
}

export function changeNoticeOwnerKey(connectionId: null | string | undefined, profile: string): string {
  return JSON.stringify([normalizeChangeConnectionId(connectionId), normalizeChangeProfile(profile)])
}

export function changeNoticeConnectionMatches(
  noticeConnectionId: null | string | undefined,
  targetConnectionId: null | string | undefined
): boolean {
  return normalizeChangeConnectionId(noticeConnectionId) === normalizeChangeConnectionId(targetConnectionId)
}
