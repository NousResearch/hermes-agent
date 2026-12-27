import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

import './google-sign-in-card.css'

export interface GoogleSignInCardProps {
  /** The sign-in is in flight: the browser is open and we are waiting. */
  waiting?: boolean
  /** The browser is being opened right now. */
  opening?: boolean
  /** The last failure, if any. */
  error?: string | null
  /** Whether an OAuth Desktop Client ID is configured on this install. */
  clientIdConfigured?: boolean
  /** The exact configuration line the operator has to set. */
  clientIdInstruction?: string
  /** Start the browser sign-in. */
  onContinueWithGoogle: () => void
  /** Open the browser again at the same authorize URL. */
  onReopenBrowser?: () => void
  /** Give up on the pending browser round trip. */
  onCancel?: () => void
}

/** Google's own mark — four colours, drawn here so no brand asset is fetched. */
function GoogleMark() {
  return (
    <svg aria-hidden="true" className="ovg-google-mark" viewBox="0 0 48 48">
      <path
        d="M43.6 20.1H42V20H24v8h11.3C33.7 32.7 29.3 36 24 36c-6.6 0-12-5.4-12-12s5.4-12 12-12c3.1 0 5.9 1.2 8 3.1l5.7-5.7C34.3 6.1 29.4 4 24 4 12.9 4 4 12.9 4 24s8.9 20 20 20 20-8.9 20-20c0-1.3-.1-2.6-.4-3.9z"
        fill="#FFC107"
      />
      <path
        d="M6.3 14.7l6.6 4.8C14.7 15.1 19 12 24 12c3.1 0 5.9 1.2 8 3.1l5.7-5.7C34.3 6.1 29.4 4 24 4 16.3 4 9.7 8.3 6.3 14.7z"
        fill="#FF3D00"
      />
      <path
        d="M24 44c5.2 0 9.9-2 13.4-5.2l-6.2-5.2C29.2 35.1 26.7 36 24 36c-5.3 0-9.8-3.3-11.4-8l-6.5 5C9.5 39.6 16.2 44 24 44z"
        fill="#4CAF50"
      />
      <path
        d="M43.6 20.1H42V20H24v8h11.3c-.8 2.3-2.3 4.3-4.1 5.6l6.2 5.2C36.9 40.4 44 35 44 24c0-1.3-.1-2.6-.4-3.9z"
        fill="#1976D2"
      />
    </svg>
  )
}

/**
 * The mandatory first-launch Google sign-in.
 *
 * The account is chosen in the USER'S OWN browser: the button opens Google's
 * own account chooser (`prompt=select_account`), so every Google account
 * already signed into that browser is offered, plus "Use another account".
 * Nothing here is a hardcoded identity, and no email or name is ever guessed.
 *
 * While the browser round trip is in flight the card says so plainly and
 * offers the two honest ways forward: open the browser again, or cancel.
 */
export function GoogleSignInCard({
  waiting = false,
  opening = false,
  error = null,
  clientIdConfigured = true,
  clientIdInstruction = '',
  onContinueWithGoogle,
  onReopenBrowser,
  onCancel
}: GoogleSignInCardProps) {
  const { t } = useI18n()

  const busy = waiting || opening

  return (
    <section className="ovg-card" data-testid="google-sign-in-card">
      <h2 className="ovg-title">{t.boot.googleSignInTitle}</h2>
      <p className="ovg-body">{t.boot.googleSignInBody}</p>

      {clientIdConfigured ? null : (
        <div className="ovg-config" data-testid="google-sign-in-config">
          <p className="ovg-config-title">{t.boot.googleSignInConfigTitle}</p>
          <p className="ovg-config-body">{t.boot.googleSignInConfigBody}</p>
          {clientIdInstruction ? <code className="ovg-config-code">{clientIdInstruction}</code> : null}
        </div>
      )}

      {busy ? (
        <div className="ovg-waiting" role="status">
          <span aria-hidden="true" className="ovg-spinner" />
          <span>
            {opening ? t.boot.googleSignInOpening : t.boot.googleSignInWaiting}
          </span>
        </div>
      ) : null}

      {error ? (
        <p className="ovg-error" role="alert">
          {error}
        </p>
      ) : null}

      <div className="ovg-actions">
        <button
          className="ovg-google-button"
          disabled={busy || !clientIdConfigured}
          onClick={onContinueWithGoogle}
          type="button"
        >
          <GoogleMark />
          <span>{t.boot.googleSignInContinue}</span>
        </button>

        {busy && onReopenBrowser ? (
          <button className="ovg-secondary-button" onClick={onReopenBrowser} type="button">
            {t.boot.googleSignInReopen}
          </button>
        ) : null}

        {busy && onCancel ? (
          <button className="ovg-secondary-button" onClick={onCancel} type="button">
            {t.boot.googleSignInCancel}
          </button>
        ) : null}
      </div>

      <p className={cn('ovg-footnote', busy && 'ovg-footnote--busy')}>{t.boot.googleSignInFootnote}</p>
    </section>
  )
}
