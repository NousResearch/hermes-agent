export const ptDesktopCommands = {
  error: (message: string) => `erro: ${message}`,
  rollbackUsage: 'uso: /rollback [list] | diff <n|hash> | <n|hash> [file] [--all]',
  checkpointsDisabled:
    'Os checkpoints não estão ativados para esta sessão (defina checkpoints.enabled no config.yaml).',
  checkpointsEmpty: 'Ainda não há checkpoints para este diretório de trabalho.',
  checkpointsHeader: 'Checkpoints (mais recentes primeiro):',
  checkpointsHint:
    'Restaure com /rollback <n> [file] (adicione --all para também sobrescrever suas próprias edições); pré-visualize com /rollback diff <n>.',
  noDiff: 'Nenhuma alteração desde aquele checkpoint.',
  rollbackFailed: (error: string) => `Falha no rollback: ${error}`,
  unknownError: 'erro desconhecido',
  restored: (hash: string) => (hash ? `Checkpoint ${hash} restaurado.` : 'Checkpoint restaurado.'),
  rewound: (count: string) => `Rebobinadas ${count} mensagem(ns) desta conversa.`,
  reopenForRewind: 'Reabra este chat para ver a conversa rebobinada.',
  agentsEmpty: 'Nenhum subagente ativo ou processo em segundo plano neste chat.',
  subagentsHeader: (count: string) => `Subagentes (${count}):`,
  subagentFallback: 'subagente',
  statusRunning: 'em execução',
  toolCalls: (count: string) => `${count} chamadas de ferramenta`,
  processesHeader: (count: string) => `Processos em segundo plano (${count}):`,
  configHeader: 'Configuração (exibição, aprovações, colagem e configurações de voz; todo o resto não é mostrado):',
  configDefaults: '(padrões)',
  configFooter:
    'Mude as configurações em Configurações, ou edite o config.yaml com `hermes config edit` no host do gateway.',
  historyHeader: (count: string) => `Histórico da conversa (${count} mensagens):`,
  historyEmpty: 'Ainda não há mensagens.',
  historyYou: 'Você',
  historyHermes: 'Hermes',
  saveUsage: 'uso: /save [json|md|html] [filename] [redact]',
  backupUsage: 'uso: /backup export [profile] | /backup import — /backup snapshot roda no terminal',
  saveLegacyRefused:
    'Não salvo: este gateway não pode exportar uma cópia redigida, nomeada ou que não seja JSON. Atualize o gateway, ou execute /save sem opções para gravar o JSON bruto no host do gateway.',
  savedOnHost: (path: string) => `Salvo no host do gateway: ${path}`,
  unknownPath: '(caminho desconhecido)',
  saveUnsupported: 'erro: esta versão desktop não pode salvar arquivos',
  saveDialogTitle: 'Salvar conversa',
  savedTo: (path: string) => `Conversa salva em ${path}`,
  saveCancelled: 'Não salvo (cancelado).',
  exportRemote:
    '/export empacota um perfil do host do gateway, que não é esta máquina. Execute `hermes profile export` nesse host.',
  importRemote:
    '/import instala um perfil no host do gateway, que não é esta máquina. Execute `hermes profile import <archive>` nesse host.',
  timestampsUsage: 'uso: /timestamps [on|off|status]',
  timestampsOn: 'Timestamps: ativados (nesta janela; defina display.timestamps no config.yaml para manter)',
  timestampsOff: 'Timestamps: desativados (nesta janela; defina display.timestamps no config.yaml para manter)',
  restartNotTyped:
    'O /restart só funciona quando você mesmo o digita como mensagem inteira, sem arquivos. Nada foi reiniciado.',
  restartOtherMachine: (machine: string) =>
    `Este chat roda em ${machine}, mas esta janela está conectada em outro lugar. Nada foi reiniciado. Troque para ${machine} primeiro e envie isto de novo.`,
  restartUnknownMachine: (menu: string) =>
    `O Hermes não consegue dizer onde este chat roda, então nada foi reiniciado. Troque para onde ele roda e escolha “${menu}” no menu lá.`,
  voiceChat: (button: string, setting: string) =>
    `Para iniciar um chat de voz, clique em “${button}” no fim da caixa de mensagem vazia, ou use o atalho de voz em Configurações → ${setting}.`
}
