import type { PluginPreviewAccessTranslations } from './types_plugin_preview_access'

/** Copy for the preview-script consent prompt and the per-plugin grant list (Capabilities ▸ Plugins). */
export const ptPluginPreviewAccess: PluginPreviewAccessTranslations = {
  previewScriptPromptTitle: (plugin: string) => `Permitir que ${plugin} execute scripts nesta página?`,
  previewScriptPromptBody: (plugin: string, origin: string) =>
    `${plugin} quer executar JavaScript no navegador de preview em ${origin}.`,
  previewScriptPromptRisk: 'Scripts podem ler e alterar tudo naquele site, incluindo páginas de contas em que você está logado.',
  previewScriptPromptRevokeHint: 'Vale apenas para este site. Você pode revogar em Capacidades ▸ Plugins.',
  previewScriptAllow: 'Permitir neste site',
  previewScriptDeny: 'Não permitir',
  previewScriptAccessLabel: 'Scripts da página',
  previewScriptAccessNone: 'Pergunta antes de executar scripts em uma página',
  previewScriptRevoke: (origin: string) => `Revogar acesso a ${origin}`,
  previewScriptRevoked: (plugin: string, origin: string) => `${plugin} não pode mais executar scripts em ${origin}.`,
  previewScriptRevokeUnsaved: (plugin: string, origin: string) =>
    `Não foi possível salvar essa alteração, então ela vale só até o Hermes reiniciar. ${plugin} está bloqueado em ${origin} por enquanto.`
}
