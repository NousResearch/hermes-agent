import type { PluginPrerequisitesTranslations } from './types_plugin_update'

/** Plugins: the plugins a plugin requires, approved before it is turned on; the warning before turning off or uninstalling one others require. */
export const esPluginPrerequisites: PluginPrerequisitesTranslations = {
  prerequisitesTitle: (name) => `${name} necesita otros plugins`,
  prerequisitesBody: (name, profileHome) => `Al activar ${name} para este agente (${profileHome}) también se activan los plugins que requiere:`,
  prerequisiteEnable: (key, requiredBy) => `Activar ${key} (lo requiere ${requiredBy})`,
  prerequisiteInstall: (key, pin, requiredBy) => `Instalar ${key} del catálogo de Hermes en ${pin} y activarlo (lo requiere ${requiredBy})`,
  prerequisiteSource: source => `Origen: ${source}`,
  prerequisiteAdds: adds => `Añade: ${adds}`,
  prerequisitesOptional: ids => `Opcional, queda desactivado: ${ids}`,
  prerequisitesConfirm: 'Activar todos',
  prerequisitesLeftOff: name => `${name} está instalado pero sigue desactivado hasta que apruebes los plugins que requiere.`,
  dependentsTitle: (name, verb) => (verb === 'remove' ? `¿Desinstalar ${name} de todos modos?` : `¿Desactivar ${name} de todos modos?`),
  dependentsBody: (name, dependents) => `Requerido por: ${dependents}. Estos plugins seguirán activados, pero es posible que no funcionen sin ${name}.`,
  dependentsDisableConfirm: 'Desactivar de todos modos',
  dependentsRemoveConfirm: 'Desinstalar de todos modos'
}
