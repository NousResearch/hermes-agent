import type { Translations } from './types'

// Settings → Sessions → Shared links: chats published with a sharing plugin.
export const deSharedLinks: Translations['settings']['sessions']['sharedLinks'] = {
  title: 'Geteilte Links',
  intro:
    'Chats, die dieser Agent mit einem Teilen-Plugin veröffentlicht hat. Widerrufen löscht die öffentliche Kopie; Vergessen entfernt nur den Eintrag aus dieser Liste, der Link funktioniert weiter.',
  emptyTitle: 'Keine geteilten Links',
  emptyDesc: 'Chats, die du mit /share (Plugin Session Share) teilst, erscheinen hier.',
  unsupported: 'Dieses Hermes kann geteilte Links noch nicht auflisten. Aktualisiere es, um sie hier zu verwalten.',
  failedLoad: 'Geteilte Links konnten nicht geladen werden',
  selectAll: 'Alle aktiven Links auswählen',
  revoke: 'Widerrufen',
  retry: 'Erneut versuchen',
  retryFailed: 'Fehlgeschlagene erneut versuchen',
  check: 'Prüfen',
  checkFailed: 'Der Link konnte nicht geprüft werden',
  forget: 'Vergessen',
  forgetTitle: 'Diesen Eintrag vergessen?',
  forgetBody: 'Nur diese Liste vergisst ihn. Der Link bleibt für alle, die ihn haben, öffentlich.',
  forgetFailed: 'Der Eintrag konnte nicht vergessen werden',
  revokeFailed: 'Die Links konnten nicht widerrufen werden',
  recipientCopies:
    'Wer einen Link bereits geöffnet hat, kann eine Kopie gespeichert haben; Widerrufen kann diese nicht entfernen.',
  statusShared: 'Geteilt',
  statusRevoked: 'Widerrufen',
  verifiedLive: 'Link öffnet sich',
  verifiedGone: 'Link öffnet sich nicht mehr',
  audienceLink: 'Jeder mit dem Link',
  revokeConfirmTitle: n => `${n} geteilte${n === 1 ? 'n Link' : ' Links'} widerrufen?`,
  revokeSelected: n => `${n} widerrufen`,
  revokedCount: n => `${n} Link${n === 1 ? '' : 's'} widerrufen.`,
  partialFailure: (failed, total) =>
    `${failed} von ${total} konnten nicht widerrufen werden. Sie sind weiterhin geteilt; versuche es erneut, wenn der Anbieter erreichbar ist.`,
  lastError: message => `Letzter Versuch fehlgeschlagen: ${message}`,
  chats: n => `${n} Chat${n === 1 ? '' : 's'}`,
  select: id => `${id} auswählen`
}
