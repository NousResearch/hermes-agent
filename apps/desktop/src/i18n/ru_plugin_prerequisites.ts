import type { PluginPrerequisitesTranslations } from './types_plugin_update'

/** Plugins: the plugins a plugin requires, approved before it is turned on; the warning before turning off or uninstalling one others require. */
export const ruPluginPrerequisites: PluginPrerequisitesTranslations = {
  prerequisitesTitle: (name) => `${name} нужны другие плагины`,
  prerequisitesBody: (name, profileHome) => `Включение ${name} для этого агента (${profileHome}) также включит нужные ему плагины:`,
  prerequisiteEnable: (key, requiredBy) => `Включить ${key} (нужен для ${requiredBy})`,
  prerequisiteInstall: (key, pin, requiredBy) => `Установить ${key} из каталога Hermes на ${pin} и включить (нужен для ${requiredBy})`,
  prerequisiteSource: source => `Источник: ${source}`,
  prerequisiteAdds: adds => `Добавляет: ${adds}`,
  prerequisitesOptional: ids => `Необязательные, остаются выключенными: ${ids}`,
  prerequisitesConfirm: 'Включить все',
  prerequisitesLeftOff: name => `${name} установлен, но остаётся выключенным, пока вы не одобрите нужные ему плагины.`,
  dependentsTitle: (name, verb) => (verb === 'remove' ? `Всё равно удалить ${name}?` : `Всё равно выключить ${name}?`),
  dependentsBody: (name, dependents) => `Требуется для: ${dependents}. Эти плагины останутся включёнными, но без ${name} могут не работать.`,
  dependentsDisableConfirm: 'Всё равно выключить',
  dependentsRemoveConfirm: 'Всё равно удалить'
}
