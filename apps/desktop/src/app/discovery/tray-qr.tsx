import { useEffect, useState } from 'react'

/** Store-aware mobile download endpoint: redirects iOS/Android cameras straight to the store and
 *  falls back to the Hermes Mobile landing page on desktop browsers. */
export const MOBILE_APP_DOWNLOAD_URL = 'https://hermesagent.com/mobile/download'

/** Reusable QR payload any notification tray card can render via `TrayCardData['qr']`. */
export interface TrayCardQr {
  /** Destination URL encoded into the QR code (must be `https:`). */
  url: string
  /** Accessible description for the rendered QR graphic. */
  label: string
  /** Optional short scan hint beside the code. */
  caption?: string
}

/** Accepts only clean `https:` URLs without embedded credentials so untrusted schemes never encode. */
export function safeQrUrl(raw: string | null | undefined): string | null {
  if (!raw) {
    return null
  }

  let parsed: URL

  try {
    parsed = new URL(raw.trim())
  } catch {
    return null
  }

  if (parsed.protocol !== 'https:' || parsed.username || parsed.password) {
    return null
  }

  return parsed.toString()
}

async function encodeQrDataUrl(url: string, size: number): Promise<string> {
  // Lazy: the QR encoder loads only when a QR surface mounts.
  const QRCode = await import('qrcode')

  return QRCode.toDataURL(url, { errorCorrectionLevel: 'M', margin: 2, width: size * 2 })
}

/** The white tile's edge in px: a 116px code on the 12px quiet zone the frame's padding adds, read
 *  from a phone held over the card, and the same size whether or not a caption sits beside it. */
const QR_TILE_SIZE = 140

/** Crisp 2x scannable QR graphic on a light quiet-zone tile so phone cameras scan reliably in both themes. */
export function TrayQrCode({ label, size = QR_TILE_SIZE, url }: { label: string; size?: number; url: string }) {
  const safeUrl = safeQrUrl(url)
  const [encoded, setEncoded] = useState<{ dataUrl: string; key: string } | null>(null)
  const cacheKey = safeUrl ? `${safeUrl}|${size}` : null

  useEffect(() => {
    if (!safeUrl || !cacheKey) {
      setEncoded(null)

      return
    }

    let cancelled = false

    void encodeQrDataUrl(safeUrl, size)
      .then(dataUrl => {
        if (!cancelled) {
          setEncoded({ dataUrl, key: cacheKey })
        }
      })
      .catch(() => {
        if (!cancelled) {
          setEncoded(null)
        }
      })

    return () => {
      cancelled = true
    }
  }, [cacheKey, safeUrl, size])

  if (!safeUrl) {
    return null
  }

  const dataUrl = encoded?.key === cacheKey ? encoded.dataUrl : null

  return (
    <span
      className="discovery-tray-qr-frame"
      data-slot="tray-qr-frame"
      style={{ blockSize: `${size}px`, inlineSize: `${size}px` }}
    >
      {dataUrl ? (
        <img
          alt={label}
          className="discovery-tray-qr-image"
          decoding="async"
          height={size}
          src={dataUrl}
          width={size}
        />
      ) : (
        <span aria-hidden className="discovery-tray-qr-placeholder" />
      )}
    </span>
  )
}

/** Inline QR attachment rendered inside a `TrayCard` whenever `data.qr` is provided: the code on its
 *  own white tile, and the caller's caption beside it when it has one. */
export function TrayQrAttachment({ qr }: { qr: TrayCardQr }) {
  const safeUrl = safeQrUrl(qr.url)

  if (!safeUrl) {
    return null
  }

  return (
    <div className="discovery-tray-card-qr" data-slot="tray-card-qr">
      <TrayQrCode label={qr.label} url={safeUrl} />
      {qr.caption && <p className="discovery-tray-card-qr-caption">{qr.caption}</p>}
    </div>
  )
}
