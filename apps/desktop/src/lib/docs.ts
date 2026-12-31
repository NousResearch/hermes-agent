/**
 * docs.ts — canonical docs-site links used by the renderer's recovery and
 * setup surfaces. Single authority so the "reinstall the app" affordance
 * (bundled installs with a damaged payload) and any future doc links point
 * at the same place.
 */
export const DESKTOP_DOCS_URL = 'https://hermes-agent.nousresearch.com/docs/user-guide/desktop'

/** The way back for saved work this version can't read (older release on a newer install's data). */
export const ROLLBACK_DOCS_URL =
  'https://hermes-agent.nousresearch.com/docs/getting-started/updating#rolling-back-to-an-older-release'

/** The way back for a damaged chat database. */
export const STORAGE_RECOVERY_DOCS_URL =
  'https://hermes-agent.nousresearch.com/docs/user-guide/session-storage-recovery#recovering-readable-rows-from-a-damaged-database'

/** The docs home, for a general "Documentation" link. */
export const DOCS_URL = 'https://hermes-agent.nousresearch.com/docs/'
