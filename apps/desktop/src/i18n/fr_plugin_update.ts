import type { PluginUpdateTranslations } from './types_plugin_update'

/** Copy for updating an installed plugin (Plugins tab): catalog re-pin consent and the security-scan override. */
export const frPluginUpdate: PluginUpdateTranslations = {
  updateDesktopPartial: name => `${name} a été mis à jour sur l'agent, mais sa partie Desktop n'a pas pu être actualisée. Réinstallez-la.`,
  desktopOwnerMismatch: (owner, actual, expected) => `La partie Desktop vient de ${owner} @ ${actual} ; ce serveur utilise ${expected}.`,
  desktopByteConflict: owner => `La partie Desktop de ${owner} diffère de la copie de cet ordinateur.`,
  desktopLinkedConflict: owner => `La partie Desktop est une copie locale liée (${owner}) ; elle peut différer de ce serveur.`,
  desktopUseLocal: 'Utiliser la copie de cet ordinateur',
  desktopReinstall: backend => `Réinstaller depuis ${backend}`,
  desktopReplaceLinked: backend => `Remplacer ma copie liée par celle de ${backend}`,
  desktopRemoveOrphan: 'Supprimer la partie Desktop orpheline',
  folderAccess: {
    title: 'Accès aux dossiers',
    hint: (name: string) => `${name} peut lire et modifier les fichiers de ces dossiers. Une révocation prend effet immédiatement.`,
    revoke: 'Révoquer',
    revokeLabel: (path: string) => `Révoquer l’accès à ${path}`,
    revoked: (name: string, path: string) => `${name} ne peut plus utiliser ${path}.`,
    revokeFailed: (name: string) => `Impossible de révoquer l’accès aux dossiers de ${name}`,
    pickerTitle: (name: string) => `Choisir un dossier pour ${name}`,
    pickerButton: 'Autoriser l’accès',
    refusedProtected: (name: string) =>
      `${name} ne peut pas utiliser ce dossier : il contient des réglages, des clés ou des données de plugins Hermes. Choisissez un dossier qui ne les contient pas.`,
    loadFailed: (name: string) => `Impossible de charger les dossiers partagés avec ${name}.`
  },
  updateToPin: (sha: string) => `Mettre à jour vers ${sha}`,
  updateFailed: (name: string) => `Impossible de mettre à jour ${name}`,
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
  updatedGit: (name: string) => `${name} a été mis à jour vers le dernier commit.`,
}
