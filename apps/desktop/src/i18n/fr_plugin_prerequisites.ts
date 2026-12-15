import type { PluginPrerequisitesTranslations } from './types_plugin_update'

/** Plugins: the plugins a plugin requires, approved before it is turned on; the warning before turning off or uninstalling one others require. */
export const frPluginPrerequisites: PluginPrerequisitesTranslations = {
  prerequisitesTitle: (name) => `${name} a besoin d’autres plugins`,
  prerequisitesBody: (name, profileHome) => `Activer ${name} pour cet agent (${profileHome}) active aussi les plugins dont il a besoin :`,
  prerequisiteEnable: (key, requiredBy) => `Activer ${key} (requis par ${requiredBy})`,
  prerequisiteInstall: (key, pin, requiredBy) => `Installer ${key} depuis le catalogue Hermes à ${pin} et l’activer (requis par ${requiredBy})`,
  prerequisiteSource: source => `Source : ${source}`,
  prerequisiteAdds: adds => `Ajoute : ${adds}`,
  prerequisitesOptional: ids => `Facultatif, laissé désactivé : ${ids}`,
  prerequisitesConfirm: 'Tout activer',
  prerequisitesLeftOff: name => `${name} est installé mais reste désactivé tant que vous n’approuvez pas les plugins dont il a besoin.`,
  dependentsTitle: name => `D’autres plugins ont besoin de ${name}`,
  dependentsBody: (name, dependents) => `${dependents} ont besoin de ${name}. Si vous continuez, ils fonctionneront sans lui.`,
  dependentsDisableConfirm: 'Désactiver quand même',
  dependentsRemoveConfirm: 'Désinstaller quand même'
}
