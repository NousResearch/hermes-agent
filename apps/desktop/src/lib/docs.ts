/**
 * docs.ts — canonical docs-site links used by the renderer's recovery and
 * setup surfaces. Single authority so the "reinstall the app" affordance
 * (bundled installs with a damaged payload) and any future doc links point
 * at the same place.
 */
export const DESKTOP_DOCS_URL = 'https://hermes-agent.nousresearch.com/docs/user-guide/desktop'

/** The docs home, for a general "Documentation" link. */
export const DOCS_URL = 'https://hermes-agent.nousresearch.com/docs/'

/** What watching a connected account means, and what it costs (Connections → an app's page). */
export const WATCHING_ACCOUNTS_DOCS_URL = `${DOCS_URL}user-guide/features/watching-accounts`
