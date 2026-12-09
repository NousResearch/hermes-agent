// Main-process copy the redesigned shell rewords (Gateway → Machines). Classic keeps
// `main`'s text verbatim; the redesign gets its own. The renderer's catalog does this for its
// strings (src/i18n/redesign); these messages are built in main, so they follow the same
// shell choice from the machine's shared UI preferences (window-chrome.ts), adopted where
// main reads and re-applies it. Messages resolve at use time, so a toggle needs no restart.
// The display language follows the same shared store: the renderer mirrors its locale into
// `hermes.desktop.language`, and Turkish wording is used when it is `tr`.

import { portalShellPreferred } from './window-chrome'

let portalShell = portalShellPreferred(null)
let turkish = false

/** Adopt the shell choice from the shared UI preferences; returns whether it is the redesign. */
export function adoptShellPreference(values: Readonly<Record<string, string>> | null | undefined): boolean {
  portalShell = portalShellPreferred(values)
  turkish = values?.['hermes.desktop.language'] === 'tr'

  return portalShell
}

/** Pick between the English and Turkish wording for a main-process string. */
export function pickLanguage(english: string, turkishText: string): string {
  return turkish ? turkishText : english
}

const pick = (classic: string, redesign: string, classicTr: string, redesignTr: string) =>
  turkish ? (portalShell ? redesignTr : classicTr) : portalShell ? redesign : classic

export const shellMessages = {
  remoteSessionExpired: () =>
    pick(
      'Your remote gateway session has expired. Open Settings → Gateway and click "Sign in" again.',
      'Your remote gateway session has expired. Open Settings → Machines and click "Sign in" again.',
      'Uzak ağ geçidi oturumunuzun süresi doldu. Ayarlar → Ağ geçidi’ni açın ve “Oturum aç”a yeniden basın.',
      'Uzak makine oturumunuzun süresi doldu. Ayarlar → Makineler’i açın ve “Oturum aç”a yeniden basın.'
    ),
  remoteUnsignedOauth: () =>
    pick(
      'Remote Hermes gateway uses OAuth, but you are not signed in. ' +
        'Open Settings → Gateway and click "Sign in", or switch back to Local.',
      'The remote Hermes machine uses OAuth, but you are not signed in. ' +
        'Open Settings → Machines and click "Sign in", or switch back to Local.',
      'Uzak Hermes ağ geçidi OAuth kullanıyor ama oturum açmadınız. ' +
        'Ayarlar → Ağ geçidi’ni açıp “Oturum aç”a basın ya da Yerel’e dönün.',
      'Uzak Hermes makinesi OAuth kullanıyor ama oturum açmadınız. ' +
        'Ayarlar → Makineler’i açıp “Oturum aç”a basın ya da Yerel’e dönün.'
    ),
  switchToLocalMode: () =>
    pick(
      'or switch to Local mode in Settings → Gateway. ',
      'or switch to Local mode in Settings → Machines. ',
      'ya da Ayarlar → Ağ geçidi’nde Yerel moda geçin. ',
      'ya da Ayarlar → Makineler’de Yerel moda geçin. '
    ),
  ticketSessionRejected: () =>
    pick(
      'Reached the gateway over HTTP, but the OAuth session was rejected while minting a WebSocket ticket. ' +
        'Open Settings → Gateway and sign in again.',
      'Reached the machine over HTTP, but the OAuth session was rejected while minting a WebSocket ticket. ' +
        'Open Settings → Machines and sign in again.',
      'Ağ geçidine HTTP üzerinden ulaşıldı ama bir WebSocket bileti düzenlenirken OAuth oturumu reddedildi. ' +
        'Ayarlar → Ağ geçidi’ni açıp yeniden oturum açın.',
      'Makineye HTTP üzerinden ulaşıldı ama bir WebSocket bileti düzenlenirken OAuth oturumu reddedildi. ' +
        'Ayarlar → Makineler’i açıp yeniden oturum açın.'
    ),
  plainTextStoragePrompt: () =>
    pick(
      'confirm the plain-text storage option when prompted in Settings → Gateway, ',
      'confirm the plain-text storage option when prompted in Settings → Machines, ',
      'Ayarlar → Ağ geçidi’nde istendiğinde düz metin depolama seçeneğini onaylayın, ',
      'Ayarlar → Makineler’de istendiğinde düz metin depolama seçeneğini onaylayın, '
    ),
  cloudNotSignedIn: () =>
    pick(
      'You are not signed in to Hermes Cloud. Open Settings → Gateway, choose Hermes Cloud, and sign in.',
      'You are not signed in to Hermes Cloud. Open Settings → Machines, choose Hermes Cloud, and sign in.',
      'Hermes Cloud’a oturum açmadınız. Ayarlar → Ağ geçidi’ni açın, Hermes Cloud’u seçin ve oturum açın.',
      'Hermes Cloud’a oturum açmadınız. Ayarlar → Makineler’i açın, Hermes Cloud’u seçin ve oturum açın.'
    ),
  cloudSessionExpired: () =>
    pick(
      'Your Hermes Cloud session has expired. Open Settings → Gateway and sign in again.',
      'Your Hermes Cloud session has expired. Open Settings → Machines and sign in again.',
      'Hermes Cloud oturumunuzun süresi doldu. Ayarlar → Ağ geçidi’ni açıp yeniden oturum açın.',
      'Hermes Cloud oturumunuzun süresi doldu. Ayarlar → Makineler’i açıp yeniden oturum açın.'
    ),
  remoteTokenMissing: () =>
    pick(
      'Remote Hermes gateway is selected, but no session token is saved. ' +
        'Open Settings → Gateway and save a token, or switch back to Local.',
      'A remote Hermes machine is selected, but no session token is saved. ' +
        'Open Settings → Machines and save a token, or switch back to Local.',
      'Uzak Hermes ağ geçidi seçili ama kaydedilmiş bir oturum belirteci yok. ' +
        'Ayarlar → Ağ geçidi’ni açıp bir belirteç kaydedin ya da Yerel’e dönün.',
      'Uzak bir Hermes makinesi seçili ama kaydedilmiş bir oturum belirteci yok. ' +
        'Ayarlar → Makineler’i açıp bir belirteç kaydedin ya da Yerel’e dönün.'
    ),
  nativeSignInTimedOut: () =>
    pick(
      'Native sign-in timed out. The browser window may not have completed ' +
        'sign-in; open Settings → Gateway and try again.',
      'Native sign-in timed out. The browser window may not have completed ' +
        'sign-in; open Settings → Machines and try again.',
      'Yerel oturum açma zaman aşımına uğradı. Tarayıcı penceresi oturum açmayı tamamlamamış olabilir; ' +
        'Ayarlar → Ağ geçidi’ni açıp yeniden deneyin.',
      'Yerel oturum açma zaman aşımına uğradı. Tarayıcı penceresi oturum açmayı tamamlamamış olabilir; ' +
        'Ayarlar → Makineler’i açıp yeniden deneyin.'
    ),
  oauthWindowTitle: () =>
    pick('Sign in to Hermes gateway', 'Sign in to Hermes', 'Hermes ağ geçidinde oturum aç', 'Hermes’te oturum aç')
}
