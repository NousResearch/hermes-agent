import type { TranslationOverrides } from './define-locale'

/** PT-PT wording added or revised since the original desktop catalog contribution. */
export const ptRefreshOverrides = {
  notifications: {
    errors: {
      noSttProvider: 'Não há nenhum fornecedor de transcrição de voz disponível para este agente. Escolha um em Definições → Voz.'
    },
    voice: {
      liveUnavailable: reason => `O chat de voz em direto não está disponível: ${reason}. A usar transcrição de voz.`,
      autoFallback: (engine, vendor, next) => `${engine} não arrancou com a sua conta ${vendor}; o modo Automático vai usar ${next} nesta chamada.`,
      authFallbackQuota: (engine, account, vendor) => `Esgotou o limite de voz da conta ${account}; esta chamada ${engine} vai usar a sua chave de API ${vendor} (cobrança por minuto).`,
      authFallbackRefused: (engine, account, vendor) => `O plano ${account} recusou ${engine}; esta chamada vai usar a sua chave de API ${vendor} (cobrança por minuto).`,
      subscriptionRefused: (engine, account, vendor, hasKey) => hasKey
        ? `${engine} não arrancou no plano ${account}: esgotou o limite de voz ou a voz não está incluída. Mude ${engine} para a sua chave de API ${vendor} para continuar a falar.`
        : `${engine} não arrancou no plano ${account}: esgotou o limite de voz ou a voz não está incluída. Adicione uma chave de API ${vendor} para continuar a falar.`,
      useApiKey: vendor => `Usar chave de API ${vendor}`,
      ackCode: 'Estou a tratar disso.', ackDefault: 'Um momento.',
      ackSteer: 'Percebi, vou incluir isso.', ackWeb: 'Vou verificar.',
      promptApproval: what => `O Hermes quer ${what}. Posso avançar? Diga sim ou não.`,
      promptChoices: list => `As suas opções são: ${list}.`,
      fullAnswerInChat: 'A resposta completa está no chat.',
      progressCode: 'Ainda estou a trabalhar nos detalhes.',
      progressCodeLater: 'Ainda estou a trabalhar, a reunir tudo.',
      progressDefault: 'Ainda estou a tratar disso.',
      progressDefaultLater: 'Ainda estou a tratar disso; vai demorar um pouco.',
      progressRead: 'Ainda estou a pesquisar e a ler os detalhes.',
      progressReadLater: 'Ainda estou a ler e a selecionar o que importa.',
      progressSearch: 'Ainda estou a pesquisar fontes.',
      progressSearchLater: 'Ainda estou a comparar o que encontrei.',
      speechFailed: provider => `Não consigo ler as respostas em voz alta: ${provider} falhou. As respostas continuam no chat; verifique Definições > Voz.`,
      speechKeyRejected: provider => `Não consigo ler as respostas em voz alta: ${provider} rejeitou a chave. Corrija-a em Definições > Voz.`,
      speechProviderUnknown: 'o fornecedor de voz'
    }
  },
  settings: {
    about: { channel: {
      backendTitle: 'Canal de atualização do backend',
      description: 'Estável instala apenas versões publicadas. Canary acompanha compilações de antevisão noturnas. Cada commit segue a ramificação principal à medida que são feitas alterações.',
      rollbackTitle: v => `Voltar à versão ${v}`,
      rollbackBody: v => `Esta compilação é mais recente do que a versão ${v}. Instalá-la faz o Hermes voltar a essa versão.`,
      heldBody: v => `Esta compilação é mais recente do que a versão ${v}. As suas sessões já usam um gateway que essa versão não consegue abrir; o Hermes mantém esta compilação até sair uma versão mais recente.`
    } },
    config: { builtinEngine: 'Integrado' },
    toolsets: {
      oauthAuthDoneTitle: provider => `${provider} ligado`,
      oauthAuthDoneMessage: 'Sessão iniciada. Este backend está pronto a usar.',
      oauthAuthFailed: provider => `Não foi possível iniciar sessão em ${provider}`
    }
  },
  skills: { plugins: {
    capabilitiesTitle: 'Capacidades do anfitrião',
    pinInspectionFailed: (pin, reason) => `Não foi possível inspecionar o commit ${pin}: ${reason}`,
    pinInspectionMismatch: pin => `O commit ${pin} ainda não foi inspecionado. Repita a revisão antes de instalar.`,
    desktopHalfMismatch: (agent, agentVersion, appVersion) => `${agent} tem a versão ${agentVersion} · a aplicação está na versão ${appVersion}`,
    useDesktopHalfInApp: version => `Usar a versão ${version} na aplicação`,
    desktopHalfInApp: (name, version) => `A aplicação está agora a usar ${name} ${version}`,
    desktopHalfAdoptFailed: name => `Não foi possível mudar a cópia de ${name} usada pela aplicação`,
    desktopHalfRefused: (name, reason) => `A aplicação manteve a sua cópia de ${name}: a nova parte de desktop do pacote foi recusada (${reason})`
  } },
  commandCenter: { maintenance: {
    debugShareDesc: 'Enviar um pacote de diagnóstico com os registos completos, em privado, à equipa Nous (não é uma publicação pública; eliminação automática após 14 dias)',
    debugShareConfirm: 'Enviar o relatório de diagnóstico em privado à equipa Nous?',
    debugShareConfirmDesc: 'Envia um pacote de diagnóstico com os registos completos em privado à equipa Nous. Não é uma publicação pública e é eliminado automaticamente após 14 dias.',
    debugShareRunning: 'A enviar à Nous…',
    debugShareSend: 'Enviar à Nous',
    debugShareSent: 'Enviado em privado à equipa Nous',
    debugShareSentDesc: 'Só a equipa Nous pode abrir esta ligação. Partilhe-a, ou o ID de referência, na conversa de apoio. O pacote é eliminado automaticamente após 14 dias.',
    debugShareViewLink: 'Ligação para a equipa',
    debugShareReference: 'ID de referência',
    debugShareBackendTooOld: 'Não enviado: a versão do Hermes a que esta aplicação está ligada é demasiado antiga para partilhar diagnósticos em privado. Atualize o Hermes nesse dispositivo e tente novamente.',
    copyId: 'Copiar ID', idCopied: 'ID de referência copiado'
  } },
  sidebar: { projects: { menuClearActive: 'Limpar seleção ativa' } },
  composer: {
    voiceEngineLiveNeedsKey: 'GPT-Live: inicie sessão ou adicione uma chave de API OpenAI',
    voiceEngineGeminiLive: 'Gemini Live (conversa bidirecional, delega no Hermes)',
    voiceEngineGeminiLiveNeedsKey: 'Gemini Live: adicione uma chave de API Gemini',
    voiceEngineNotInNous: 'As vozes em direto usam a sua conta OpenAI, xAI ou Google, não a subscrição Nous. A transcrição de voz e a voz do Hermes funcionam com a Nous.',
    voiceAccessDescription: 'As vozes em direto usam a sua sessão iniciada com a subscrição ou a sua própria chave de API. Se tiver ambas, a subscrição é usada primeiro; a chave de API assume a chamada quando o limite de voz do plano se esgota.',
    voiceAccessUse: engine => `${engine} é executado através de`,
    voiceAccessAuto: 'Primeiro a subscrição, depois a chave de API',
    voiceAccessSubscriptionOnly: 'Apenas subscrição',
    voiceAccessApiKeyOnly: vendor => `Apenas chave de API ${vendor}`,
    voiceAccessSignedIn: account => `Sessão ${account}: iniciada`,
    voiceAccessNotSignedIn: account => `Sessão ${account}: não iniciada`,
    voiceAccessNoSubscription: 'Nenhuma subscrição cobre o Gemini Live: é necessária uma chave de API Gemini.',
    voiceAccessKeyAdded: vendor => `Chave de API ${vendor}: adicionada`,
    voiceAccessKeyMissing: vendor => `Chave de API ${vendor}: não adicionada`,
    voiceAccessAddKey: 'Adicionar chave de API',
    voiceAccessNextSubscription: (account, fallsBack) => fallsBack
      ? `Próxima chamada: plano ${account}; se esgotar, chave de API`
      : `Próxima chamada: plano ${account}`,
    voiceAccessNextApiKey: vendor => `Próxima chamada: chave de API ${vendor} (cobrança por minuto)`,
    voiceAccessNextNone: 'Próxima chamada: ainda indisponível.',
    voiceAccessNextPinned: 'Próxima chamada: indisponível com esta escolha. Inicie sessão ou escolha outra opção acima.',
    voiceEngineGeminiLiveShort: 'Gemini Live',
    voiceEngineAuto: 'Automático (melhor voz em direto com uma chave)',
    voiceEngineAutoPicked: name => `Automático — ${name}`,
    voiceEngineGrokLive: 'Grok Voice (conversa bidirecional, delega no Hermes)',
    voiceEngineGrokLiveNeedsKey: 'Grok Voice: inicie sessão ou adicione uma chave de API xAI',
    voiceEngineGrokLiveShort: 'Grok Voice',
    voiceEngineSignIn: account => `Iniciar sessão com ${account}`,
    wakeWordUnspellable: phrases => `O modelo de ativação não consegue reconhecer ${phrases}; escolha uma expressão só com letras`,
    wakeWordPhraseTaken: (phrase, agent, winner) => `${phrase} também está definido para ${agent}; abre ${winner}`,
    wakeWordNotSaved: reason => `A palavra de ativação está ativa por agora, mas não foi possível guardá-la: ${reason}`
  },
  statusStack: { goalNeedsYou: 'Objetivo à espera de si', coding: {
    pinnedTo: title => `Fixado em ${title}`,
    pinnedToOtherChat: 'Fixado noutro chat'
  } },
  modelPicker: { customModelUse: (model, provider) => `Usar «${model}» como modelo personalizado em ${provider}` },
  shell: {
    modelMenu: {
      allowanceUsed: percent => `${percent}% utilizado`,
      allowanceRemaining: percent => `${percent}% restante`,
      modelShares: 'Distribuição da utilização por modelo',
      usageUnavailable: 'Utilização temporariamente indisponível'
    },
    approvalMode: { unread: 'Desconhecido', unreadDescription: 'Este agente não está ligado neste momento, por isso não é possível consultar o seu modo de aprovação.' },
    statusbar: { moreProjects: 'Mais projetos' }
  },
  rightSidebar: {
    terminalGatewayTooOldBody: 'O Hermes deste gateway é demasiado antigo para terminais remotos. Atualize-o nesse dispositivo e abra um novo terminal.',
    terminalGatewayUnresolvedBody: 'A aplicação não conseguiu carregar os gateways guardados; este terminal só poderá abrir quando forem carregados.'
  },
  assistant: {
    thread: {
      waitingForModel: model => `À espera de ${model}`,
      waitingForResponse: 'À espera de resposta',
      waitingFirstToken: model => `À espera de ${model} · primeiro token`,
      waitingSlowModel: model => `À espera de ${model} · está a demorar mais do que o habitual`,
      waitingSlowResponse: 'Está a demorar mais do que o habitual',
      stillThinking: 'Ainda a pensar',
      reviewingToolOutput: 'A rever o resultado da ferramenta',
      continuingWithModel: model => `A continuar com ${model}`,
      reviewGroup: count => `${count} revisões de melhoria`,
      saidAloud: 'Dito em voz alta',
      youSaid: 'Disse:'
    },
    mcpSetup: {
      updateTitle: 'Atualizar servidores MCP',
      disableTitle: 'Desativar servidores MCP',
      removeTitle: 'Remover servidores MCP',
      updateAction: 'Atualizar', disableAction: 'Desativar', removeAction: 'Remover',
      updated: server => `${server} atualizado`,
      disabled: server => `${server} desativado`,
      removed: server => `${server} removido`,
      launchPrevious: target => `Anteriormente: ${target}`
    }
  },
  desktop: {
    branchHistoryMissing: 'Esta intervenção já não consta do histórico guardado do chat, por isso não é possível criar uma ramificação a partir dela.',
    branchHistoryTooLarge: 'Este chat é demasiado grande para carregar todo o histórico; crie uma ramificação a partir de uma intervenção mais recente.',
    branchHistoryUnreadable: 'Não foi possível ler o histórico guardado do chat. Tente novamente criar a ramificação.'
  }
} satisfies TranslationOverrides
