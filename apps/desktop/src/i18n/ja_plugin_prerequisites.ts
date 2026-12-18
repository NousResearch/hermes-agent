import type { PluginPrerequisitesTranslations } from './types_plugin_update'

/** Plugins: the plugins a plugin requires, approved before it is turned on; the warning before turning off or uninstalling one others require. */
export const jaPluginPrerequisites: PluginPrerequisitesTranslations = {
  prerequisitesTitle: (name) => `${name} には他のプラグインが必要です`,
  prerequisitesBody: (name, profileHome) => `このエージェント（${profileHome}）で ${name} をオンにすると、必要なプラグインもオンになります:`,
  prerequisiteEnable: (key, requiredBy) => `${key} をオンにする（${requiredBy} が必要）`,
  prerequisiteInstall: (key, pin, requiredBy) => `${key} を Hermes カタログの ${pin} からインストールしてオンにする（${requiredBy} が必要）`,
  prerequisiteSource: source => `提供元: ${source}`,
  prerequisiteAdds: adds => `追加されるもの: ${adds}`,
  prerequisitesOptional: ids => `任意（オフのまま）: ${ids}`,
  prerequisitesConfirm: 'すべてオンにする',
  prerequisitesLeftOff: name => `${name} はインストールされましたが、必要なプラグインを承認するまでオフのままです。`,
  dependentsTitle: (name, verb) => (verb === 'remove' ? `それでも ${name} をアンインストールしますか？` : `それでも ${name} をオフにしますか？`),
  dependentsBody: (name, dependents) => `必要としているプラグイン: ${dependents}。これらのプラグインは有効のままですが、${name} がないと動作しない可能性があります。`,
  dependentsDisableConfirm: 'それでもオフにする',
  dependentsRemoveConfirm: 'それでもアンインストール'
}
