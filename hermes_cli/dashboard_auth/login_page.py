"""Server-rendered /login page (no React, no SPA bundle, no injected token).

Providers come from the registry; an OAuth provider renders an anchor to
``/auth/login?provider=<name>``, a ``supports_password`` provider renders a
credential form wired by :data:`_PASSWORD_FORM_SCRIPT`. Styling mirrors the
``@nous-research/ui`` design system; Oswald and Mona Sans load from Google
Fonts and fall back to the system sans when it is unreachable.

The ``class="provider-btn"`` anchor is test-stable: the suite extracts its
href to walk the OAuth flow.
"""
from __future__ import annotations

import html
from urllib.parse import quote, urlencode

from hermes_cli.dashboard_auth.registry import list_interactive_entries, list_session_providers

# Single curly braces are ``str.format`` placeholders; CSS curlies are doubled.
_LOGIN_HTML_TEMPLATE = """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sign in — Hermes Agent</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Mona+Sans:wght@200..900&amp;family=Oswald:wght@200..700&amp;display=swap">
<style>
  :root {{
    --background-base: #170d02;
    --background: #170d02;
    --midground: #ffac02;
    --foreground: #ffffff;
    --hairline: color-mix(in srgb, #ffac02 18%, transparent);
    --hairline-strong: color-mix(in srgb, #ffac02 35%, transparent);
  }}

  *, *::before, *::after {{ box-sizing: border-box; }}

  html, body {{
    margin: 0;
    padding: 0;
    min-height: 100%;
    background: var(--background-base);
    color: var(--foreground);
    font-family: 'Mona Sans', system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    font-size: 16px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
  }}

  /* Subtle dot-grid backdrop — DS idiom (see `.dither` in globals.css). */
  body {{
    background-image:
      radial-gradient(
        ellipse at top,
        color-mix(in srgb, var(--midground) 6%, transparent) 0%,
        transparent 55%
      ),
      repeating-conic-gradient(
        color-mix(in srgb, var(--midground) 4%, transparent) 0% 25%,
        transparent 0% 50%
      );
    background-size: auto, 3px 3px;
    background-attachment: fixed;
  }}

  /* Layout: vertically center on tall screens, top-anchor on short. */
  body {{
    display: grid;
    place-items: center;
    padding: clamp(1.5rem, 6vh, 6rem) 1.25rem;
  }}

  main {{
    width: 100%;
    max-width: 26rem;
    position: relative;
    animation: slide-up 0.6s ease-out both;
  }}

  @keyframes slide-up {{
    from {{ opacity: 0; transform: translateY(6px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
  }}

  @media (prefers-reduced-motion: reduce) {{
    main {{ animation: none; }}
  }}

  /* Brand wordmark above the card — same uppercase + wide-tracking
     idiom DS Buttons use. */
  .brand {{
    text-align: center;
    margin-bottom: 1.75rem;
    font-family: 'Oswald', system-ui, sans-serif;
    font-weight: 600;
    font-size: 1.05rem;
    letter-spacing: 0.32em;
    text-transform: uppercase;
    color: var(--midground);
  }}
  .brand .dot {{
    display: inline-block;
    width: 6px;
    height: 6px;
    background: var(--midground);
    margin: 0 0.55em 0.18em;
    vertical-align: middle;
    border-radius: 1px;
  }}

  .card {{
    position: relative;
    padding: 2.25rem 2rem 2rem;
    background: color-mix(in srgb, #ffffff 2%, var(--background-base));
    border: 1px solid var(--hairline);
    /* Hairline highlight + bevel shadow — matches DS Button SHADOW_DEFAULT
       (`inset -1px -1px 0 #00000080, inset 1px 1px 0 #ffffff80`) at panel scale. */
    box-shadow:
      inset 1px 1px 0 0 color-mix(in srgb, #ffffff 5%, transparent),
      inset -1px -1px 0 0 rgba(0, 0, 0, 0.4),
      0 24px 60px -20px rgba(0, 0, 0, 0.6);
  }}

  h1 {{
    margin: 0 0 0.4rem;
    font-family: 'Oswald', system-ui, sans-serif;
    font-weight: 600;
    font-size: 1.85rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--foreground);
  }}

  .subtitle {{
    margin: 0 0 1.75rem;
    color: color-mix(in srgb, var(--foreground) 65%, transparent);
    font-size: 0.95rem;
  }}

  .provider-list {{
    display: grid;
    gap: 0.75rem;
  }}

  /* Provider button — mirrors DS Button (default variant):
     amber surface, dark text, uppercase + wide tracking, inset bevel. */
  .provider-btn {{
    display: block;
    width: 100%;
    box-sizing: border-box;
    padding: 0.95rem 1rem;
    text-align: center;
    background: var(--midground);
    color: var(--background-base);
    font-family: 'Mona Sans', system-ui, sans-serif;
    font-weight: 700;
    font-size: 0.78rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    text-decoration: none;
    border: 0;
    border-radius: 0;  /* DS Button is squared — no rounded corners. */
    cursor: pointer;
    box-shadow:
      inset 1px 1px 0 0 rgba(255, 255, 255, 0.5),
      inset -1px -1px 0 0 rgba(0, 0, 0, 0.5);
    transition: filter 0.12s ease-out;
  }}
  .provider-btn:hover {{
    filter: brightness(1.08);
  }}
  .provider-btn:active {{
    /* DS Button uses `active:invert` on the default surface. */
    filter: invert(1);
  }}
  .provider-btn:focus-visible {{
    outline: 2px solid var(--midground);
    outline-offset: 3px;
  }}

  /* Password provider form — same visual language as the OAuth buttons:
     squared inputs, hairline borders, amber focus ring. */
  .provider-form {{
    display: grid;
    gap: 0.75rem;
    text-align: left;
  }}
  .form-title {{
    font-family: 'Oswald', system-ui, sans-serif;
    font-weight: 600;
    font-size: 0.72rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: color-mix(in srgb, var(--foreground) 70%, transparent);
  }}
  .field {{
    display: grid;
    gap: 0.3rem;
  }}
  .field-label {{
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: color-mix(in srgb, var(--foreground) 55%, transparent);
  }}
  .field-input {{
    width: 100%;
    box-sizing: border-box;
    padding: 0.7rem 0.8rem;
    background: color-mix(in srgb, #000000 25%, var(--background-base));
    color: var(--foreground);
    border: 1px solid var(--hairline-strong);
    border-radius: 0;
    font-family: 'Mona Sans', system-ui, sans-serif;
    font-size: 0.95rem;
  }}
  .field-input:focus-visible {{
    outline: none;
    border-color: var(--midground);
    box-shadow: 0 0 0 1px var(--midground);
  }}
  .form-error {{
    color: #ff6b6b;
    font-size: 0.82rem;
    letter-spacing: 0.02em;
  }}
  .provider-form .provider-btn {{
    margin-top: 0.25rem;
  }}

  /* Passkey form's password-fallback link — quiet secondary action. */
  .pw-fallback {{
    color: color-mix(in srgb, var(--foreground) 55%, transparent);
    font-size: 0.8rem;
    text-align: center;
    text-decoration: underline;
  }}

  footer {{
    margin-top: 1.75rem;
    text-align: center;
    color: color-mix(in srgb, var(--foreground) 45%, transparent);
    font-size: 0.75rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    line-height: 1.7;
  }}
  footer .sep {{
    display: inline-block;
    width: 1.5rem;
    height: 1px;
    background: var(--hairline-strong);
    vertical-align: middle;
    margin: 0 0.6em 0.2em;
  }}

  /* Selection — DS uses midground bg + background text. */
  ::selection {{
    background: var(--midground);
    color: var(--background-base);
  }}
</style>
</head>
<body>
<main>
  <div class="brand">Nous<span class="dot"></span>Research</div>
  <div class="card">
    <h1>Sign in</h1>
    <p class="subtitle">Choose a sign-in method to continue to the Hermes Agent dashboard.</p>
    <div class="provider-list">
{provider_buttons}
    </div>
  </div>
  <footer>
    <span class="sep"></span>Public bind &middot; Auth required<span class="sep"></span>
  </footer>
</main>
{password_script}
{webauthn_script}
</body>
</html>
"""

_NOTICE_HTML_TEMPLATE = """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Mona+Sans:wght@200..900&amp;family=Oswald:wght@200..700&amp;display=swap">
<style>
  :root {
    --background-base: #170d02;
    --midground: #ffac02;
    --foreground: #ffffff;
    --hairline: color-mix(in srgb, #ffac02 18%, transparent);
  }
  *, *::before, *::after { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; min-height: 100%;
    background: var(--background-base);
    color: var(--foreground);
    font-family: 'Mona Sans', system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    font-size: 16px; line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }
  body {
    display: grid; place-items: center;
    padding: clamp(1.5rem, 6vh, 6rem) 1.25rem;
  }
  main {
    width: 100%; max-width: 32rem;
    padding: 2.25rem 2rem;
    background: color-mix(in srgb, #ffffff 2%, var(--background-base));
    border: 1px solid var(--hairline);
    box-shadow:
      inset 1px 1px 0 0 color-mix(in srgb, #ffffff 5%, transparent),
      inset -1px -1px 0 0 rgba(0, 0, 0, 0.4),
      0 24px 60px -20px rgba(0, 0, 0, 0.6);
  }
  h1 {
    margin: 0 0 1rem;
    font-family: 'Oswald', system-ui, sans-serif;
    font-weight: 600; font-size: 1.5rem;
    letter-spacing: 0.05em; text-transform: uppercase;
    color: var(--midground);
  }
  p { margin: 0 0 1rem; }
  code {
    background: var(--midground);
    color: var(--background-base);
    padding: 0.1em 0.35em;
    font-family: 'Courier New', monospace;
    font-size: 0.9em;
  }
  a { color: var(--midground); }
</style>
</head>
<body>
<main>
<h1>{heading}</h1>
{body}
</main>
</body>
</html>
"""


def _render_notice_html(*, title: str, heading: str, body: str) -> str:
    """Render a notice-only page in the login design system (literal CSS braces, no ``str.format``)."""
    return (
        _NOTICE_HTML_TEMPLATE
        .replace("{title}", title)
        .replace("{heading}", heading)
        .replace("{body}", body)
    )


_EMPTY_HTML = _render_notice_html(
    title="Sign-in unavailable — Hermes Agent",
    heading="Sign-in unavailable",
    body=(
        "<p>This dashboard is bound to a non-loopback host but no authentication\n"
        "providers are available.</p>\n"
        "<p>Configure the bundled username/password provider or an OAuth provider.\n"
        'See the <a href="https://hermes-agent.nousresearch.com/docs/user-guide/features/web-dashboard#authentication-gated-mode">dashboard\n'
        "authentication documentation</a> for setup instructions.</p>\n"
        "<p>For auth-free local use, bind to <code>127.0.0.1</code> and connect through\n"
        "an SSH tunnel or Tailscale.</p>"
    ),
)

# Token-gated deployment (every registered provider is provisioned-credential-only):
# there is nothing to click, so the page explains the credential channel instead of
# rendering an empty options list. {provider_names} / {note} are pre-escaped HTML.
_TOKEN_MODE_HTML = _render_notice_html(
    title="Token-gated dashboard — Hermes Agent",
    heading="Token-gated dashboard",
    body=(
        "<p>This deployment authenticates with a provisioned credential\n"
        "({provider_names}), not a browser sign-in.</p>\n"
        "<p>{note}</p>"
    ),
)

# Loopback gateway-hosted Webapp (``private_launch(app.state)``): browser login cookies on
# 127.0.0.1 are shared across ports (RFC 6265 §8.5), so the loopback Webapp opens strictly
# via a ``hermes webapp`` private launch link rather than browser sign-in cookies.
_PRIVATE_LAUNCH_HTML = _render_notice_html(
    title="Launch-link sign-in — Hermes Agent",
    heading="Open with hermes webapp",
    body=(
        "<p>This local loopback Webapp opens through a private launch link,\n"
        "not browser sign-in cookies.</p>\n"
        "<p>Run <code>hermes webapp</code> on this computer to open and sign\n"
        "this browser in.</p>\n"
        "<p>To use browser sign-in over the network, bind the Webapp to a\n"
        "non-loopback address or set <code>webapp.public_url</code>.</p>"
    ),
)

# The same rule on the standalone loopback dashboard, whose links come from ``hermes dashboard``.
_PRIVATE_DASHBOARD_LAUNCH_HTML = _render_notice_html(
    title="Launch-link sign-in — Hermes Agent",
    heading="Open with hermes dashboard",
    body=(
        "<p>This local dashboard opens through a one-use launch link,\n"
        "not browser sign-in cookies.</p>\n"
        "<p>Run <code>hermes dashboard</code> in a terminal on this computer\n"
        "for a link that signs this browser in.</p>"
    ),
)


def render_private_launch_html(surface: str = "webapp") -> str:
    """Return the notice-only HTML for ``GET /login`` on a loopback Webapp or dashboard."""
    return _PRIVATE_DASHBOARD_LAUNCH_HTML if surface == "dashboard" else _PRIVATE_LAUNCH_HTML


# A repeat of a native sign-in's completed ``/auth/callback`` (``completed_callbacks``): the browser
# step is done, so the tab points back to the app instead of the provider's invalid_grant error. It
# claims no sign-in: the app has yet to redeem its one-time code at ``/auth/native/token``.
_NATIVE_SIGN_IN_DONE_HTML = _render_notice_html(
    title="Return to the app — Hermes Agent",
    heading="You can return to the app",
    body=(
        "<p>This browser step is already done.</p>\n"
        "<p>You can close this tab and return to the app.</p>"
    ),
)


def render_native_sign_in_done_html() -> str:
    """Return the notice-only HTML for a repeated native sign-in callback."""
    return _NATIVE_SIGN_IN_DONE_HTML


# Emitted ONLY when a ``supports_password`` provider is listed, so OAuth-only
# login pages stay script-free. Plain string (not ``str.format``): braces are
# literal. One delegated submit handler covers every form; the provider name
# comes from the form's ``data-provider`` attribute.
#
# Reverse-proxy prefix support: the script reads ``data-prefix`` from the
# ``<main>`` element (set by :func:`render_login_html`) and prepends it
# to the POST target and the post-login landing path so the login flow
# works behind ``X-Forwarded-Prefix`` proxies.
_PASSWORD_FORM_SCRIPT = """\
<script>
(function () {
  var mainEl = document.querySelector('main');
  var prefix = (mainEl && mainEl.getAttribute('data-prefix')) || '';
  function handle(form) {
    form.addEventListener('submit', function (ev) {
      ev.preventDefault();
      var err = form.querySelector('.form-error');
      var btn = form.querySelector('button[type=submit]');
      if (err) { err.hidden = true; err.textContent = ''; }
      if (btn) { btn.disabled = true; }
      var body = {
        provider: form.getAttribute('data-provider') || '',
        username: (form.querySelector('input[name=username]') || {}).value || '',
        password: (form.querySelector('input[name=password]') || {}).value || '',
        next: (form.querySelector('input[name=next]') || {}).value || ''
      };
      fetch(prefix + '/auth/password-login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        credentials: 'same-origin'
      }).then(function (resp) {
        if (resp.ok) {
          return resp.json().then(function (data) {
            window.location.assign((data && data.next) || (prefix + '/'));
          });
        }
        var msg = resp.status === 429
          ? 'Too many attempts. Please wait and try again.'
          : (resp.status === 401 ? 'Invalid username or password.'
                                 : 'Sign-in failed. Please try again.');
        if (err) { err.textContent = msg; err.hidden = false; }
        if (btn) { btn.disabled = false; }
      }).catch(function () {
        if (err) { err.textContent = 'Network error. Please try again.'; err.hidden = false; }
        if (btn) { btn.disabled = false; }
      });
    });
  }
  var forms = document.querySelectorAll('form.provider-form:not(.provider-webauthn)');
  for (var i = 0; i < forms.length; i++) { handle(forms[i]); }
})();
</script>
"""

# Emitted ONLY when a ``supports_webauthn`` provider is rendered (same
# emit-only-when-used discipline as the password script). Feature-detects
# ``window.PublicKeyCredential`` + ``isSecureContext``: on an origin the WebAuthn
# API cannot run on (plain http LAN bind — MDN: secure contexts only), the button
# disables with an explanatory tooltip and nothing silently half-works. The
# fallback link scrolls to the password form when one exists.
_WEBAUTHN_FORM_SCRIPT = """\
<script>
(function () {
  var mainEl = document.querySelector('main');
  var prefix = (mainEl && mainEl.getAttribute('data-prefix')) || '';
  var supported = window.PublicKeyCredential && window.isSecureContext;
  function b64urlToBytes(value) {
    var s = value.replace(/-/g, '+').replace(/_/g, '/');
    while (s.length % 4) { s += '='; }
    var bin = atob(s); var bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) { bytes[i] = bin.charCodeAt(i); }
    return bytes;
  }
  function bytesToB64url(buffer) {
    var bytes = new Uint8Array(buffer); var s = '';
    for (var i = 0; i < bytes.length; i++) { s += String.fromCharCode(bytes[i]); }
    return btoa(s).replace(/\\+/g, '-').replace(/\\//g, '_').replace(/=+$/, '');
  }
  function assertionToJSON(cred) {
    return {
      id: cred.id, rawId: bytesToB64url(cred.rawId), type: cred.type,
      response: {
        clientDataJSON: bytesToB64url(cred.response.clientDataJSON),
        authenticatorData: bytesToB64url(cred.response.authenticatorData),
        signature: bytesToB64url(cred.response.signature),
        userHandle: cred.response.userHandle ? bytesToB64url(cred.response.userHandle) : null
      }
    };
  }
  function show(form, text) {
    var err = form.querySelector('.form-error');
    if (err) { err.textContent = text; err.hidden = false; }
  }
  function clear(form) {
    var err = form.querySelector('.form-error');
    if (err) { err.hidden = true; err.textContent = ''; }
  }
  var forms = document.querySelectorAll('form.provider-webauthn');
  for (var i = 0; i < forms.length; i++) { (function (form) {
    var btn = form.querySelector('button[type=submit]');
    var fallback = form.querySelector('.pw-fallback');
    if (fallback) {
      if (document.querySelector('form.provider-form:not(.provider-webauthn)')) {
        fallback.addEventListener('click', function (ev) {
          ev.preventDefault();
          var pw = document.querySelector('form.provider-form:not(.provider-webauthn)');
          if (pw) { pw.scrollIntoView({ behavior: 'smooth', block: 'center' });
                    var u = pw.querySelector('input[name=username]'); if (u) { u.focus(); } }
        });
      } else { fallback.hidden = true; }
    }
    if (!supported) {
      if (btn) {
        btn.disabled = true;
        btn.setAttribute('title', 'Passkeys unavailable on this connection (HTTPS or '
          + 'localhost is required) - use your password instead.');
      }
      return;
    }
    form.addEventListener('submit', function (ev) {
      ev.preventDefault();
      clear(form);
      if (btn) { btn.disabled = true; }
      fetch(prefix + '/auth/webauthn/options', { credentials: 'same-origin' })
        .then(function (resp) {
          if (!resp.ok) { throw new Error('HTTP ' + resp.status); }
          return resp.json();
        })
        .then(function (options) {
          var pk = options.publicKey || {};
          var request = { challenge: b64urlToBytes(pk.challenge), rpId: pk.rpId,
                          userVerification: pk.userVerification || 'preferred' };
          if (pk.allowCredentials && pk.allowCredentials.length) {
            request.allowCredentials = pk.allowCredentials.map(function (d) {
              return { id: b64urlToBytes(d.id), type: d.type || 'public-key' }; });
          }
          return navigator.credentials.get({ publicKey: request });
        })
        .then(function (assertion) {
          return fetch(prefix + '/auth/webauthn/verify', {
            method: 'POST', credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              credential: assertionToJSON(assertion),
              next: (form.querySelector('input[name=next]') || {}).value || ''
            })
          });
        })
        .then(function (resp) {
          if (resp.ok) {
            return resp.json().then(function (data) {
              window.location.assign((data && data.next) || (prefix + '/'));
            });
          }
          show(form, resp.status === 429
            ? 'Too many attempts. Please wait and try again.'
            : 'Passkey sign-in failed. Use your password instead.');
          if (btn) { btn.disabled = false; }
        })
        .catch(function () {
          show(form, 'Passkey sign-in failed. Use your password instead.');
          if (btn) { btn.disabled = false; }
        });
    });
  })(forms[i]); }
})();
</script>
"""


def render_login_html(
    *, next_path: str = "", prefix: str = "", provider_filter=None) -> str:
    """Return the full HTML for ``GET /login``.

    ``next_path`` is threaded into each provider button/form so the OAuth round
    trip carries it end-to-end. The caller validates it same-origin; it is
    HTML-escaped here as defence in depth.

    ``prefix`` — when set, the path prefix from ``X-Forwarded-Prefix``
    (e.g. ``"/hermes"``). Prepended to all auth URLs so the login page
    works behind a reverse proxy that mounts the dashboard at a
    sub-path. Empty string (default) means no prefix — bare-root
    deploys are unaffected.

    ``provider_filter`` — optional callable(provider) -> bool; the route passes
    the origin-gate so an unoffered provider renders nothing at all on requests
    it cannot serve (the WebAuthn offering surface).
    """
    providers = list_session_providers()
    if provider_filter is not None:
        providers = [p for p in providers if provider_filter(p)]
    if not providers:
        return _EMPTY_HTML
    # URL-encode then HTML-escape, matching the gate's ``_safe_next_target``
    # shape so a round-tripped value is byte-identical.
    next_qs = f"&next={html.escape(quote(next_path, safe=''), quote=True)}" if next_path else ""
    interactive = [  # named by registry key, never a re-read of ``p.name``
        (name, p) for name, p in list_interactive_entries()
        if provider_filter is None or provider_filter(p)]
    if not interactive:
        # A deployment authenticated by a provisioned credential (e.g. the
        # session-token provider): there is nothing to click. Say so instead of
        # rendering a page with no sign-in options.
        names = ", ".join(html.escape(p.display_name) for p in providers)
        # str.replace, not str.format: the template's CSS braces are literal.
        return (_TOKEN_MODE_HTML
                .replace("{provider_names}", names)
                .replace("{note}",
                         "Clients authenticate with the deployment&rsquo;s provisioned "
                         "credential (<code>Authorization: Bearer</code>, or "
                         "<code>?token=</code> on the /api/ws upgrade) &mdash; e.g. Hermes "
                         "Desktop&rsquo;s &ldquo;Session token&rdquo; remote-gateway field. "
                         "There is no browser sign-in flow."))
    buttons = [
        _render_password_form(name, p, next_path, prefix=prefix)
        if getattr(p, "supports_password", False) else
        _render_webauthn_form(p, next_path)
        if getattr(p, "supports_webauthn", False) else
        f'      <a class="provider-btn" '
        f'href="{prefix}/auth/login?provider={html.escape(name, quote=True)}{next_qs}">'
        f'Sign in with {html.escape(p.display_name)}</a>'
        for name, p in interactive
    ]
    needs_password_script = any(getattr(p, "supports_password", False) for _, p in interactive)
    needs_webauthn_script = any(getattr(p, "supports_webauthn", False) for _, p in interactive)
    html_out = _LOGIN_HTML_TEMPLATE.format(
        provider_buttons="\n".join(buttons),
        password_script=_PASSWORD_FORM_SCRIPT if needs_password_script else "",
        webauthn_script=_WEBAUTHN_FORM_SCRIPT if needs_webauthn_script else "",
    )
    # Inject the reverse-proxy prefix so the password-login JS can read
    # it from the <main> element's data attribute.  ``str.replace`` after ``str.format``
    # avoids interfering with the CSS ``{{ }}`` doubling in the template.
    return _apply_proxy_prefix(html_out, prefix)


def _apply_proxy_prefix(html_out: str, prefix: str) -> str:
    """Rewrite a rendered login-family page for a reverse-proxy sub-path.

    A no-op when *prefix* is empty (bare-root deploys are byte-for-byte
    unaffected): ``<main>`` gains ``data-prefix`` so the password-login JS (a
    plain string, never ``str.format``-aware) can prepend the prefix to its
    fetch target and post-login landing. The fonts are absolute Google Fonts
    URLs and need no rewrite.
    """
    if not prefix:
        return html_out
    return html_out.replace("<main>", f'<main data-prefix="{prefix}">', 1)


def render_native_provider_choice_html(
        *, providers, authorize_path: str, code_challenge: str,
        code_challenge_method: str, redirect_uri: str, state: str,
        prefix: str = "") -> str:
    """Provider picker for a native authorize request with more than one interactive provider.

    Every link re-enters ``/auth/native/authorize`` with the SAME desktop PKCE inputs plus an
    explicit ``provider`` (``providers`` are ``(registry key, provider)`` entries from
    :func:`~hermes_cli.dashboard_auth.registry.list_interactive_entries`), so the choice never leaves
    the validated native flow. ``prefix``
    (from ``X-Forwarded-Prefix``) marks the page so it works behind
    a reverse-proxy sub-path; the buttons' ``authorize_path`` is already prefixed by the caller.
    """
    common = {"code_challenge": code_challenge, "code_challenge_method": code_challenge_method,
              "redirect_uri": redirect_uri, "state": state}
    buttons = []
    for name, p in providers:
        href = html.escape(f"{authorize_path}?{urlencode({**common, 'provider': name})}",
                           quote=True)
        buttons.append(f'      <a class="provider-btn" href="{href}">'
                       f'Sign in with {html.escape(p.display_name)}</a>')
    if not buttons:
        return _EMPTY_HTML
    return _apply_proxy_prefix(
        _LOGIN_HTML_TEMPLATE.format(
            provider_buttons="\n".join(buttons), password_script="",
            webauthn_script=""),
        prefix)


def _render_password_form(name: str, provider, next_path: str, *, prefix: str = "") -> str:
    """Username/password form for a ``supports_password`` provider.

    ``next_path`` rides in a hidden field (already validated by the caller,
    HTML-escaped here). The provider's registry key *name* is a ``data-``
    attribute so the script does not depend on field ordering.

    ``prefix`` — reverse-proxy path prefix (e.g. ``"/hermes"``); kept for
    interface parity with the other renderers (the submit handler reads
    the prefix from ``<main data-prefix>``).
    """
    pname = html.escape(name, quote=True)
    plabel = html.escape(provider.display_name)
    safe_next = html.escape(next_path, quote=True) if next_path else ""
    return (
        f'      <form class="provider-form" data-provider="{pname}" '
        f'autocomplete="on">\n'
        f'        <div class="form-title">Sign in with {plabel}</div>\n'
        f'        <input type="hidden" name="next" value="{safe_next}">\n'
        f'        <label class="field">\n'
        f'          <span class="field-label">Username</span>\n'
        f'          <input class="field-input" type="text" name="username" '
        f'autocomplete="username" autocapitalize="none" '
        f'autocorrect="off" spellcheck="false" required>\n'
        f'        </label>\n'
        f'        <label class="field">\n'
        f'          <span class="field-label">Password</span>\n'
        f'          <input class="field-input" type="password" name="password" '
        f'autocomplete="current-password" required>\n'
        f'        </label>\n'
        f'        <div class="form-error" role="alert" hidden></div>\n'
        f'        <button class="provider-btn" type="submit">Sign in</button>\n'
        f'      </form>'
    )


def _render_webauthn_form(provider, next_path: str) -> str:
    """Passkey form for a ``supports_webauthn`` provider (design doc §8).

    Same seams as the password form: ``data-provider`` rides the form (the
    script reads it), the hidden ``next`` input carries the post-login target,
    and the submit goes through :data:`_WEBAUTHN_FORM_SCRIPT` (emitted only when
    this form renders). The ``pw-fallback`` link scrolls to the password form —
    password login is never removed as the recovery path.
    """
    pname = html.escape(provider.name, quote=True)
    plabel = html.escape(provider.display_name)
    safe_next = html.escape(next_path, quote=True) if next_path else ""
    return (
        f'      <form class="provider-form provider-webauthn" data-provider="{pname}">\n'
        f'        <div class="form-title">Sign in with {plabel}</div>\n'
        f'        <input type="hidden" name="next" value="{safe_next}">\n'
        f'        <div class="form-error" role="alert" hidden></div>\n'
        f'        <button class="provider-btn" type="submit">Sign in with a passkey</button>\n'
        f'        <a href="#" role="button" class="pw-fallback">Use your password instead</a>\n'
        f'      </form>'
    )
