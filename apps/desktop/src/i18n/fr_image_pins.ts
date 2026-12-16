import type { ImagePinsCopy } from './types_image_pins'

export const frImagePins: ImagePinsCopy = {
  markCorrections: 'Marquer des corrections',
  stopMarking: 'Arrêter de marquer des corrections',
  addPinAtCenter: 'Ajouter un repère au centre',
  pinLabel: number => `Repère ${number}`,
  pinNoteLabel: number => `Correction pour le repère ${number}`,
  pinNotePlaceholder: 'Décrivez la modification à cet endroit…',
  removePin: number => `Supprimer le repère ${number}`,
  placeHint:
    'Cliquez sur l’image pour placer un repère. Les flèches déplacent le repère sélectionné ; Suppr le retire.',
  hashing: 'Lecture de l’image…',
  hashFailed: 'Impossible de lire cette image : aucun repère ne peut y être placé.',
  invalidated: 'L’image a changé : les repères précédents ont été effacés.',
  approximate:
    'Les modifications sont approximatives : le modèle redessine l’image, des zones proches ou éloignées de vos repères peuvent aussi changer.',
  checkingSupport: 'Vérification de la prise en charge de l’édition d’images…',
  noBackend: 'L’envoi de corrections repérées n’est pas encore disponible dans cette version de Hermes.',
  recipientUnsupported: 'Impossible de vérifier la destination de cette image. Vérifiez l’URL du point de terminaison du fournisseur d’images.',
  providerCannotEdit: provider =>
    `${provider} ne peut pas modifier d’images. Choisissez un fournisseur qui prend en charge l’édition d’images pour envoyer les repères.`,
  supportError: 'Impossible de vérifier si l’édition d’images est disponible.',
  needNote: 'Rédigez une correction pour au moins un repère.',
  send: count => (count === 1 ? 'Envoyer 1 correction' : `Envoyer ${count} corrections`),
  confirmTitle: (count, provider, model) =>
    count === 1
      ? `Envoyer 1 correction à ${provider} (${model}) ?`
      : `Envoyer ${count} corrections à ${provider} (${model}) ?`,
  confirmSend: 'Envoyer',
  cancel: 'Annuler',
  sending: 'Envoi…',
  sent: 'Corrections envoyées.',
  sendFailed: message => `Impossible d’envoyer les corrections : ${message}`,
  sourceNotLocal: 'Seuls les fichiers image enregistrés par Hermes peuvent être modifiés avec des repères.',
  noProfile:
    'Impossible de savoir à quel agent appartient cette discussion, la modification ne peut donc pas être acheminée.',
  providerMissing: provider => `Le moteur d’images ${provider} est configuré mais pas installé.`,
  sourceChanged: 'Le fichier image a changé depuis la pose des repères, ils ont donc été effacés. Posez-les à nouveau.',
  staleTarget: 'Le moteur d’images a changé. Vérifiez le nouveau et confirmez à nouveau.',
  resultReady: 'Image modifiée',
  saveResult: 'Enregistrer l’image modifiée',
  pinLimit: (max: number) => `Jusqu’à ${max} repères par modification.`,
  noteLimit: (max: number) => `Les notes sont limitées à ${max} caractères.`,
  toolLabel: 'Outil d’édition',
  toolPins: 'Épingles',
  toolBrush: 'Retirer une zone',
  brushHint: 'Peignez ce qu’il faut retirer. Gommer réduit la zone peinte.',
  brushPaint: 'Peindre',
  brushErase: 'Gommer',
  brushUndo: 'Annuler',
  brushRedo: 'Rétablir',
  brushRemove: 'Retirer',
  brushConfirm: (provider, model) => `Retirer la zone peinte avec ${provider} (${model}) ?`,
  brushReadFailed: 'Impossible de lire cette image, le pinceau de retrait n’est donc pas disponible.',
  brushTooLarge: megapixels => `Cette image est trop grande pour un retrait (limite ${megapixels} Mpx).`,
  brushEmpty: 'Peignez d’abord la zone à retirer.',
  brushOriginalKept:
    'Le modèle reçoit toute l’image et le masque. Il peut modifier des zones non peintes. L’original est conservé.',
  brushSent: 'Retouche terminée. Vérifiez le résultat.',
  brushSourceChanged:
    'Le fichier image a changé depuis que vous avez peint, les traits ont donc été effacés. Peignez à nouveau.'
}
