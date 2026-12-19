export const DEFAULT_GOOGLE_TAG_MANAGER_ID = 'GTM-52NLBNV9';

const GTM_CONTAINER_ID_PATTERN = /^GTM-[A-Z0-9]+$/;

/**
 * Resolves the GTM container ID for docs pages: honors any valid `GTM-*`
 * override, ignores malformed placeholders, and falls back to the shared
 * production container on production Vercel builds.
 */
export function resolveGoogleTagManagerId(
  configuredId: string | undefined,
  vercelEnv: string | undefined,
): string | undefined {
  const trimmed = configuredId?.trim();
  if (trimmed && GTM_CONTAINER_ID_PATTERN.test(trimmed)) {
    return trimmed;
  }
  return vercelEnv === 'production' ? DEFAULT_GOOGLE_TAG_MANAGER_ID : undefined;
}
