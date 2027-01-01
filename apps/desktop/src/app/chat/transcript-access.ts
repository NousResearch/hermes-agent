/**
 * The transcript's write gates. A history page is static; a free-tier limit
 * card makes the live chat read-only without dropping the page. Both share one
 * predicate so the runtime can never accept a write the composer already lost.
 */
export function transcriptAccess(historical: boolean, readOnly: boolean, busy: boolean) {
  const disabled = historical || readOnly

  // Keep `running` tied to the live turn so an active stream still offers Stop if a limit notice lands mid-turn.
  return { disabled, running: !historical && busy }
}
