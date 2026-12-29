import type { PluginUpdateTranslations } from './types_plugin_update'

/** Copy for updating an installed plugin (Plugins tab): catalog re-pin consent and the security-scan override. */
export const frPluginUpdate: PluginUpdateTranslations = {
  capabilitiesTitle: 'Capacités de l’hôte',
  pinInspectionFailed: (pin, reason) => `Impossible d’inspecter le commit ${pin} : ${reason}`,
  pinInspectionMismatch: pin => `Le commit ${pin} n’a pas été inspecté. Relancez la vérification avant l’installation.`,
  folderAccess: {
    title: 'Accès aux dossiers',
    hint: (name: string) =>
      `${name} peut lire et modifier les fichiers de ces dossiers, sauf ce que chacun exclut ci-dessous. Une révocation prend effet immédiatement.`,
    revoke: 'Révoquer',
    revokeLabel: (path: string) => `Révoquer l’accès à ${path}`,
    revoked: (name: string, path: string) => `${name} ne peut plus utiliser ${path}.`,
    revokeFailed: (name: string) => `Impossible de révoquer l’accès aux dossiers de ${name}`,
    excludedLabel: 'Exclu :',
    excludedReasonSensitive: 'clés ou identifiants',
    excludedReasonProtected: 'accès restreint',
    excludedMore: (count: number) => `et ${count} de plus`,
    excludedNone: 'Aucun chemin exclu trouvé lors de cette analyse.',
    excludedTruncated:
      'Seule une partie de ce dossier a été vérifiée ; les mêmes règles s’appliquent à tout son contenu.',
    excludedLoadFailed: 'Impossible de vérifier ce que ce dossier exclut.',
    enforcementScope: (name: string) =>
      `Ces limites s’appliquent quand ${name} ouvre des fichiers via son accès aux dossiers. Le code de ${name} lui-même n’est pas isolé et n’y est pas soumis.`,
    pickerTitle: (name: string) => `Choisir un dossier pour ${name}`,
    pickerButton: 'Autoriser l’accès',
    refusedProtected: (name: string) =>
      `${name} ne peut pas utiliser ce dossier : il contient des réglages, des clés ou des données de plugins Hermes. Choisissez un dossier qui ne les contient pas.`,
    loadFailed: (name: string) => `Impossible de charger les dossiers partagés avec ${name}.`
  },
  updateToPin: (sha: string) => `Mettre à jour vers ${sha}`,
  updateFailed: (name: string) => `Impossible de mettre à jour ${name}`,
  updateDesktopHalfFailed: (name: string, reason: string) =>
    `${name} a été mis à jour dans Hermes, mais pas sa page dans cette app : ${reason}`,
  updated: (name: string) =>
    `${name} mis à jour vers l’épinglage actuel du catalogue. Redémarrez le gateway pour l’appliquer.`,
  updateConsentTitle: (name: string) => `${name} demande davantage`,
  updateConsentBody: (name: string, sha: string) =>
    `Le nouvel épinglage de ${name} dans le catalogue (${sha}) ajoute des surfaces que la version installée n’a pas. Appliquez-le uniquement si vous leur faites confiance :`,
  updateConsentConfirm: 'Appliquer la mise à jour',
  updateScanTitle: (name: string) => `L’analyse de sécurité a signalé ${name}`,
  updateScanBody: (name: string, count: number) =>
    `La mise à jour de ${name} a reçu le verdict « prudence » (${count} ${count === 1 ? 'constat' : 'constats'}). Chaque mise à jour est analysée. Ne l’appliquez que si vous faites confiance à la source :`,
  updateScanMore: (count: number) => `+ ${count} de plus`,
  updateScanConfirm: 'Mettre à jour quand même',
  updateScanBlocked: (name: string) =>
    `L’analyse de sécurité a bloqué la mise à jour de ${name} (verdict « dangereux »). Impossible de passer outre.`,
  updatedGit: (name: string) => `${name} a été mis à jour vers le dernier commit.`
}
