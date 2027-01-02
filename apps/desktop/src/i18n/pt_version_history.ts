import type { VersionHistoryTranslations } from './types_version_history'

export const ptVersionHistory: VersionHistoryTranslations = {
  title: 'Histórico de versões',
  previewFile: 'Pré-visualizar o arquivo',
  loading: 'Carregando versões',
  loadFailed: reason => `Não foi possível carregar as versões: ${reason}`,
  retry: 'Tentar de novo',
  emptyTitle: 'Ainda não há versões salvas',
  emptyBody: 'O Hermes salva uma versão antes de alterar um arquivo. Nenhuma delas inclui este arquivo ainda.',
  disabledTitle: 'Os Checkpoints estão desligados',
  disabledBody:
    'Ligue os Checkpoints em Configurações → Segurança, e o Hermes salva uma versão antes de alterar um arquivo.',
  openSettings: 'Abrir as configurações de Checkpoints',
  unsupportedTitle: 'O histórico de versões não está disponível aqui',
  unsupportedBody: 'Esta conversa roda em um Hermes mais antigo. Atualize-o para ver e restaurar as versões de arquivos.',
  noSessionTitle: 'Abra a conversa primeiro',
  noSessionBody: 'Abra uma conversa na mesma pasta do projeto para ver as versões salvas dela.',
  sandboxTitle: 'Sem versões para esta pasta',
  sandboxBody: 'Esta conversa roda em um contêiner ou por SSH. O Hermes guarda versões só de pastas no computador em que ele roda.',
  current: 'Atual',
  beforeEdit: 'Antes de uma edição de arquivo',
  beforeCommand: command => `Antes de executar: ${command}`,
  beforeRestore: 'Antes de uma restauração',
  changes: 'Alterações',
  changesHint: 'O que restaurar altera: as linhas verdes voltam, as vermelhas saem.',
  same: 'Igual ao arquivo agora.',
  unavailable: 'Esta versão não pode ser pré-visualizada.',
  restore: 'Restaurar esta versão',
  restoring: 'Restaurando…',
  confirmTitle: name => `Restaurar ${name}?`,
  confirmBody: when =>
    `O arquivo volta para a versão de ${when}. O conteúdo atual dele é substituído. Os outros arquivos e esta conversa continuam como estão.`,
  restored: when => `Versão de ${when} restaurada.`,
  conflict:
    'Nada foi restaurado, porque o arquivo mudou depois de você abrir esta comparação. A comparação está atualizada agora: confira e restaure de novo.',
  restoreFailed: reason => `O arquivo não foi restaurado. ${reason}`,
  unsaved: 'Este arquivo tem edições não salvas na pré-visualização dele. Salve ou cancele antes de restaurar uma versão.',
  copyFailed: reason => `A cópia não foi salva. ${reason}`,
  copySaved: when => `Salvei uma cópia da versão de ${when}.`,
  saveCopy: 'Salvar uma cópia'
}
