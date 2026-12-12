# Troubleshooting

Every entry here was hit in practice. Fix in order of likelihood.

## `429 Tunnelstore request failed` on `up`

Cloudflare rate-limits quick-tunnel creation per IP. Two tunnels in a minute is
usually fine; five is not.

Wait 60–120 seconds and retry. Do not put a restart loop around `cf-pin up` —
it will keep failing and look broken. Named tunnels have no such limit.

## The URL loads but shows someone else's page / a 404

The origin is stale. `cf-pin` records the port it started the static server on;
if you killed that process (or the workspace restarted), the tunnel still points
at a dead port.

```bash
cf-pin status --host HOST     # origin listening / NOT listening
cf-pin start --host HOST      # restarts the origin, then the tunnel
```

## `403` when I curl the URL

Not a gate failure. Cloudflare's edge rejects obvious non-browser clients.
Verify in a browser, or look at the redirect instead of the body:

```bash
curl -s -o /dev/null -w '%{http_code} %{redirect_url}\n' https://HOST
```

`302 → *.cloudflareaccess.com` is correct. `200` means the gate is missing.

## `request_forbidden` / "No CSRF value available in the session cookie"

This is the Cloudflare device-login page, not `cf-pin`. The page needs a
`dash.cloudflare.com` session cookie in the same browser profile.

- Open `https://dash.cloudflare.com` in a normal window and sign in *first*.
- Avoid in-app browsers, private windows, and aggressive tracker blockers.
- The code is valid for five minutes; a stale tab fails even if it looks fine.

Fallback that skips OAuth entirely: create an API token with
`Cloudflare Tunnel: Edit`, `Access: Apps and Policies: Edit`, `DNS: Edit`, then

```bash
mkdir -p ~/.config/cf-pin && chmod 700 ~/.config/cf-pin
printf '%s' 'TOKEN' > ~/.config/cf-pin/api-token && chmod 600 ~/.config/cf-pin/api-token
```

## "That account does not have access." for an address I allowed

`allow` edits the Access policy, which takes a few seconds to propagate.
Re-check what the policy actually contains:

```bash
cf-pin show
```

If the address is listed and it still fails, the app's policy may have been
replaced in the dashboard. Re-run `cf-pin up --host HOST --email ADDRESS`;
`up` merges into the existing policy rather than overwriting it.

## PIN email never arrives

Cloudflare sends it, so filters apply. Corporate domains with link-scanning
mail security are the usual culprit — some scanners open the verification link
and consume the PIN. Check spam, try a personal address, then request a fresh
code. Each request invalidates the previous one.

## `no zone in this account matches HOST`

The zone isn't in the account you signed in to, or the token lacks `DNS: Edit`
for it. `cf-pin init` lists the zones it can see. If the list is empty, the
token is scoped wrong or you're in the wrong Cloudflare account.

## Zero Trust was never set up on this account

Access applications need a Zero Trust organization (`<team>.cloudflareaccess.com`).
`cf-pin` creates one on the first `--host` publish — you should see
`zerotrust created Team domain …`. If it fails instead:

- the token is missing `Access: Apps and Policies: Edit` (an OAuth `cf-pin login`
  has it; a hand-made API token often doesn't);
- the generated team name is taken — just re-run, it picks a new suffix;
- the account is on a plan that can't create one — open
  https://one.dash.cloudflare.com once and finish setup, then re-run.

`cf-pin init` prints the current state either way.

## `unauthorized` / `401` from `cf`

`cf` is not signed in. `cf-pin login`, or drop a token at
`~/.config/cf-pin/api-token`. Note the account-level OAuth login and a scoped
API token are different credentials; the file wins when both exist.

## Everything works, then stops after a while

Expected in a container, devbox or laptop that sleeps. Nothing started by
`cf-pin up` survives its host. Use a named tunnel plus something that runs
`cf-pin start --host HOST` at boot.
