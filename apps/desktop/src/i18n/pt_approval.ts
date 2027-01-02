import type { ApprovalCopy } from './types_approval'

export const ptApproval: ApprovalCopy = {
  gatewayDisconnected:
    'O Hermes está offline neste momento. O comando continua aguardando a sua resposta (até o timeout da aprovação). Reconecte e envie-a novamente.',
  sendFailed: 'Não foi possível enviar a sua resposta',
  alreadyAnswered: 'Esta solicitação já foi respondida. A sua escolha não foi confirmada.',
  permanentUnconfirmed: 'Esta solicitação já foi respondida. O acesso permanente não foi confirmado.',
  reconnect: 'Reconectar',
  timedOutSystemLine:
    'A aprovação expirou — o comando não foi executado. Peça para o Hermes tentar de novo ou aumente o limite em Configurações → Segurança → Timeout de aprovação.',
  openSafetySettings: 'Abrir as configurações de Segurança',
  run: 'Executar',
  command: 'Comando',
  commandDetails: 'Detalhes do comando',
  moreOptions: 'Mais opções de aprovação',
  allowSession: 'Permitir nesta sessão',
  alwaysAllowMenu: 'Permitir sempre…',
  jumpToApproval: 'Aprovação necessária',
  reject: 'Rejeitar',
  alwaysTitle: 'Permitir sempre este comando?',
  alwaysDescription: pattern =>
    `Isso adiciona o padrão “${pattern}” à sua allowlist permanente (~/.hermes/config.yaml). O Hermes não perguntará de novo por comandos como este — nesta sessão nem em qualquer outra.`,
  alwaysAllow: 'Permitir sempre',
  deny: 'Negar',
  allow: 'Permitir',
  allowHint: 'Até o sandbox ser desativado',
  denyReason: 'Motivo da negação',
  denyReasonPlaceholder: 'Diga ao Hermes o motivo (opcional)',
  access: {
    title: 'Acesso à pasta',
    readOnly: 'Somente leitura',
    readWrite: 'Leitura e escrita',
    timedOut: folder =>
      `A solicitação expirou — o acesso à pasta ${folder} não foi concedido. Peça para o Hermes tentar de novo.`,
    alwaysTitle: 'Permitir sempre esta pasta?',
    alwaysDescription: 'A pasta é adicionada ao sandbox deste perfil. O Hermes não perguntará de novo por ela em nenhum chat.'
  },
  network: {
    title: 'Acesso a sites',
    timedOut: site => `A solicitação expirou — o acesso a ${site} não foi concedido. Peça para o Hermes tentar de novo.`,
    alwaysTitle: 'Permitir sempre este site?',
    alwaysDescription: 'O site é adicionado aos sites permitidos deste perfil. O Hermes não perguntará de novo por ele em nenhum chat.'
  },
  effect: {
    sendsTo: 'Envia para',
    draftFor: 'Rascunho para',
    draftNotSent: 'Salvo como rascunho. Nada é enviado.',
    deletesIn: 'Exclui em',
    actsAs: 'Age como',
    accountUnknown: 'a conta em que você fez login (só fica conhecida quando uma chamada neste app é executada)',
    undoable: 'É possível desfazer.',
    notUndoable: 'Não é possível desfazer.',
    recipientsUnread: 'destinatários não lidos pelo Hermes',
    undoUnknown: 'O Hermes não sabe dizer se é possível desfazer.',
    unread: 'Não lido pelo Hermes'
  },
  device: {
    badge: 'Seu computador',
    badgeHint: 'Isso foi executado no seu computador, não onde o agente roda.',
    askTitle: (agent, machine) => `Permitir que ${agent} em ${machine} use este computador?`,
    askBody:
      'Ele pode executar comandos, editar arquivos e usar apps aqui, passando pelas suas aprovações de comando habituais. “Não permitir” desativa isso para esse agente; você pode reativar na página dele.',
    askBodyUnsaved:
      'Ele pode executar comandos, editar arquivos e usar apps aqui, passando pelas suas aprovações de comando habituais. A sua resposta não é salva: Permitir vale para este chat; Não permitir vale apenas para esta solicitação.',
    allow: 'Permitir',
    deny: 'Não permitir',
    askFailed: 'Não foi possível salvar a sua resposta'
  },
  spoken: {
    asksCommand: who => `${who} pede para executar um comando`,
    asksAccess: who => `${who} pede acesso a pastas`,
    asksNetwork: who => `${who} pede acesso a sites`,
    position: (index: number, total: number) => `${index} de ${total}`,
    needed: card => `Aprovação necessária: ${card}`,
    runLasts: run => `${run} permite apenas desta vez.`,
    allowLasts: (allow: string, until: string) => `${allow}: ${until}.`,
    approvedOnce: target => `Aprovado uma vez: ${target}`,
    allowed: target => `Permitido: ${target}`,
    allowedSession: target => `Permitido nesta sessão: ${target}`,
    alwaysAllowed: target => `Sempre permitido: ${target}`,
    rejected: target => `Rejeitado: ${target}`,
    denied: target => `Negado: ${target}`
  },
  spend: {
    title: 'Iniciar este vídeo pago?',
    timedOutSystemLine: 'A aprovação expirou — o vídeo não foi iniciado e nada foi cobrado. Peça ao Hermes para tentar de novo se você ainda quiser.'
  },
  fileEdit: {
    title: 'Permitir esta alteração de arquivo?',
    partial: 'Esta alteração é longa demais para ser exibida por completo: a parte do meio fica de fora.'
  },
  schedule: {
    title: 'Agendar esta tarefa?',
    allowSession: 'Permitir neste chat',
    alwaysAllowMenu: 'Permitir sempre novas tarefas…',
    alwaysTitle: 'Permitir sempre novas tarefas?',
    alwaysDescription:
      'Tarefas que o Hermes sugere e que só lhe mandam mensagem são salvas sem perguntar antes. Tarefas que publicam em qualquer outro lugar, e toda alteração em uma tarefa, continuam pedindo. Para voltar a ser perguntado, remova cron_create de command_allowlist em config.yaml.',
    timedOutSystemLine:
      'A aprovação expirou — a tarefa não foi criada. Peça para o Hermes tentar de novo ou aumente o limite em Configurações → Segurança → Timeout de aprovação.',
    editTitle: 'Alterar esta tarefa?',
    editTimedOutSystemLine:
      'A aprovação expirou — a tarefa não foi alterada. Peça para o Hermes tentar de novo ou aumente o limite em Configurações → Segurança → Timeout de aprovação.',
    batchTitle: 'Agendar estas tarefas?',
    batchSelected: (kept: number, total: number) => `${kept} de ${total} selecionadas`,
    batchNone: 'Selecione ao menos uma tarefa para permitir',
    savedJob: (name: string) => `Tarefa “${name}” salva`,
    undo: 'Desfazer',
    undone: 'Removida',
    undoFailed: 'Não foi possível remover'
  },
  runsOn: {
    device: 'Roda no seu computador',
    deviceHint: 'Por este app, fora do computador ou do sandbox em que o agente roda. Aprove apenas o que você quer que seja feito neste computador.',
    ssh: 'Roda no host SSH do agente',
    docker: 'Roda no contêiner Docker do agente',
    sandbox: 'Roda no sandbox de nuvem do agente',
    other: name => `Roda no ambiente ${name} do agente`,
    agentHint: 'Arquivos montados podem ser afetados.'
  },
  boundary: {
    hostLabel: 'Onde',
    toolHost: 'O host de ferramentas do agente',
    device: 'Seu computador',
    availabilityLabel: 'Disponível',
    availability: { verified: 'Verificado agora', configured: 'Configurado, ainda não verificado', unavailable: 'Indisponível', unknown: 'Desconhecido' },
    unavailableNotice: 'Indisponível neste momento. Este comando não será executado, e o Hermes não o executará em nenhum outro lugar.',
    filesLabel: 'Arquivos',
    files: { host: 'Todo aquele host', device: 'Todo o seu computador', unknown: 'Não informado' },
    filesNone: 'Nenhuma pasta montada',
    filesMore: count => `+${count} mais`,
    hostAccess: 'acesso ao host ativado',
    networkLabel: 'Rede',
    network: { unrestricted: 'Sem limite de sandbox', on: 'Ativada', off: 'Desativada', unknown: 'Não informado' },
    source: { verified: 'verificado', configured: 'configurado', unknown: 'desconhecido' }
  }
}
