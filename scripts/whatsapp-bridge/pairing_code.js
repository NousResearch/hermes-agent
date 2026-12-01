/**
 * Helpers for `--pair-with-number`, which links the bridge with an 8-character
 * code typed on the phone instead of a scanned QR code.
 */

// E.164: a country code that does not start with 0, then up to 15 digits in all.
const INTERNATIONAL_NUMBER = /^\+?[1-9]\d{6,14}$/;

/**
 * Baileys' requestPairingCode() takes the number as digits only. Accept the
 * forms people paste (spaces, dashes, dots, brackets, a leading +) and return
 * those digits, or an error the CLI can print.
 *
 * @param {string} raw
 * @returns {{ digits: string } | { error: string }}
 */
export function normalizePairingPhone(raw) {
  const compact = String(raw ?? '').trim().replace(/[\s().-]/g, '');
  if (!INTERNATIONAL_NUMBER.test(compact)) {
    return {
      error: '--pair-with-number needs your WhatsApp number in international format, '
        + 'with the country code and 7 to 15 digits, e.g. +15551234567.',
    };
  }
  return { digits: compact.replace(/^\+/, '') };
}

/** Show the 8-character code as ABCD-EFGH, the way the phone lays out its input boxes. */
export function formatPairingCode(code) {
  const compact = String(code ?? '').replace(/[\s-]/g, '').toUpperCase();
  return compact.length === 8 ? `${compact.slice(0, 4)}-${compact.slice(4)}` : compact;
}
