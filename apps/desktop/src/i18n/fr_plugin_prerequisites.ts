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
  dependentsTitle: (name, verb) => (verb === 'remove' ? `Désinstaller ${name} quand même ?` : `Désactiver ${name} quand même ?`),
  dependentsBody: (name, dependents) => `Requis par : ${dependents}. Ces plugins resteront activés, mais risquent de ne pas fonctionner sans ${name}.`,
  dependentsDisableConfirm: 'Désactiver quand même',
  dependentsRemoveConfirm: 'Désinstaller quand même'
}
