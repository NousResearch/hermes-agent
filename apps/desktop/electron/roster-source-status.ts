/** A roster source's reach. A Hermes Cloud machine waiting on a new Nous sign-in is not down: it
 *  stays available like a sleeping one (its default agent listed), and the user's click retries
 *  and meets the sign-in prompt. */
export function rosterSourceStatus(source: {
  profiles: string[] | null
  error?: string
  needsSignIn?: boolean
  kind?: string
}) {
  const answered = !source.error || source.error === 'connect-on-demand'

  return {
    reachable: source.profiles !== null && (answered || (source.kind === 'cloud' && Boolean(source.needsSignIn))),
    ...(source.error ? { error: source.error } : {}),
    ...(source.needsSignIn ? { needsSignIn: true } : {})
  }
}
