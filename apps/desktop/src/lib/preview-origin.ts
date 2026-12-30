/**
 * The address behind an SSH preview. A page on a remote machine's localhost is
 * shown through a forward on a temporary local port (`preview-reach.ts`). That
 * port means nothing after a restart, so whatever is kept or shown to the user
 * names the page by the address that was asked for.
 */

/** Live origin (`http://127.0.0.1:45173`) to the origin it stands for. */
const askedByLive = new Map<string, string>()

function parse(url: string): null | URL {
  try {
    return new URL(url)
  } catch {
    return null
  }
}

const onOrigin = (url: URL, origin: string) => origin + url.pathname + url.search + url.hash

/** Note that `live` is the forwarded form of `asked`. */
export function rememberForward(asked: string, live: string): void {
  const from = parse(asked)
  const to = parse(live)

  if (from && to && from.origin !== to.origin) {
    askedByLive.set(to.origin, from.origin)
  }
}

/** `url` as it was asked for: a forwarded address back on its remote origin, with
 *  the path the page moved to. Any other address comes back unchanged. */
export function originalPageUrl(url: string): string {
  const parsed = parse(url)
  const asked = parsed && askedByLive.get(parsed.origin)

  return parsed && asked ? onOrigin(parsed, asked) : url
}

/** The forwarded form of `url` when one is known, else `url`. */
export function forwardedPageUrl(url: string): string {
  const parsed = parse(url)
  const live = parsed && [...askedByLive].findLast(([, asked]) => asked === parsed.origin)?.[0]

  return parsed && live ? onOrigin(parsed, live) : url
}
