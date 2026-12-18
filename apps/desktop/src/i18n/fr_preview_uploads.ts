import type { PreviewUploadTranslations } from './types_preview_uploads'

export const frPreviewUploads: PreviewUploadTranslations = {
  stageMenu: 'Préparer un fichier à envoyer…',
  stagePickerTitle: "Choisissez les fichiers que l'agent peut envoyer",
  stagedTitle: 'Prêt à envoyer',
  stagedMessage: names => `${names} — disponible pour l'agent pendant 10 minutes. Vous confirmez chaque envoi.`,
  stageRefused: names => `Non préparé (illisible ou plus de 25 Mo) : ${names}`,
  consentTitle: 'Envoyer ce fichier ?',
  consentBody: (name, size, origin) => `L'agent veut envoyer ${name} (${size}) à ${origin}.`,
  consentFingerprint: hash => `Empreinte ${hash}`,
  consentNote:
    'Uniquement ces octets, uniquement vers ce site, une seule fois. Un fichier modifié ou un autre site redemande.',
  upload: 'Envoyer',
  dontUpload: 'Ne pas envoyer'
}
