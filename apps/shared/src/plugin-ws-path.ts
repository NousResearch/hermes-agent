/** A path segment as the server reads it (decoded once), or null when it is not valid encoding. */
function decodedSegment(segment: string): null | string {
  try {
    return decodeURIComponent(segment)
  } catch {
    return null
  }
}

/** `/api/plugins/<pluginId><path>` as the dial will carry it, or throw. The namespace is the
 *  boundary: renderer input is never trusted, so a traversal or another core route can never
 *  mint a grant or ticket. Segments are checked decoded (`%2e%2e`, `%2f`, `%5c`, and `%25`
 *  double encoding are refused), and the result is what the URL parser makes of it. */
export function pluginWsPath(pluginId: unknown, path: unknown): string {
  if (typeof pluginId !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(pluginId) || pluginId.includes('..')) {
    throw new Error('Invalid plugin id')
  }

  const prefix = `/api/plugins/${pluginId}/`

  const url =
    typeof path === 'string' &&
    path.startsWith('/') &&
    path.length <= 2048 &&
    !/[#\\]/.test(path) &&
    !path
      .split('?', 1)[0]
      .split('/')
      .some(segment => {
        const decoded = decodedSegment(segment)

        return decoded === null || decoded === '.' || decoded === '..' || /[/\\%]/.test(decoded)
      })
      ? new URL(`${prefix.slice(0, -1)}${path}`, 'ws://plugin.invalid')
      : null

  if (!url?.pathname.startsWith(prefix)) {
    throw new Error('Invalid plugin socket path')
  }

  return `${url.pathname}${url.search}`
}

/** `path` (an `/api/plugins/<id>/...` path, query allowed) naming `profile` as its `?profile=`: the
 *  agent selector the server scopes a plugin request by, which `pluginRest` sends through `hermesApi`.
 *  Every plugin socket URL is built through this, whatever credential it rides on (a native grant, a
 *  Webapp ticket, a token), so a socket goes to the agent its REST twin does. An empty profile drops
 *  the selector, which leaves the request on the backend's launch profile. */
export function pluginSocketPathFor(path: string, profile: unknown): string {
  const url = new URL(path, 'ws://plugin.invalid')
  const name = typeof profile === 'string' ? profile.trim() : ''

  url.searchParams.delete('profile')

  if (name) {
    url.searchParams.set('profile', name)
  }

  return `${url.pathname}${url.search}`
}
