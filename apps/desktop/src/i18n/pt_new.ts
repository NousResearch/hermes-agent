// Additional PT-PT translations.
export const ptNewOverrides = {
  simplifiedAgents: {
    title: "Interface renovada",
    description: "Utilize a nova navegação, barra lateral e disposição do chat. Desative para restaurar a interface clássica.",
    chats: "Chats",
    agents: "Agentes",
    settings: "Definições do agente",
    library: "Biblioteca",
    hideChats: "Ocultar chats",
    showChats: "Mostrar chats",
    hidePanel: "Ocultar painel",
    showPanel: "Mostrar painel",
    noChats: "Ainda não há chats",
    chatCount: (n: any) => (n === 1 ? '1 chat' : `${n} chats`),
    chatCountAtLeast: (n: any) => `${n}+ chats`,
    showAllChats: (n: any) => `Mostrar todos (${n})`,
    showMoreChats: "Mostrar mais",
    switchBackToClassic: "Voltar à interface clássica",
    showFewerChats: "Mostrar menos",
    feedbackTitle: "Porquê voltar atrás? (opcional)",
    feedbackPlaceholder: "Escolha um motivo",
    feedbackThanks: "Obrigado pelo seu feedback.",
    feedbackReasons: {
      missing_chats: "Não encontrei os meus chats",
      hard_to_navigate: "Era mais difícil navegar",
      missing_features: "Faltava uma funcionalidade de que preciso",
      prefer_classic: "Prefiro a interface clássica",
      performance: "Parecia lenta ou tinha erros",
      other: "Outra coisa",
    },
  },
  inbox: {
    title: "Inbox",
    unreadCount: (count: any) => `${count} por ler`,
    loading: "A carregar a caixa de entrada…",
    loadFailed: "Não foi possível carregar a caixa de entrada",
    emptyTitle: "Ainda não há resultados",
    emptyDesc: "Esta Inbox mostra os resultados que as tarefas agendadas deste perfil enviam para aqui. Verifique as definições de entrega da tarefa e as execuções recentes em Tarefas agendadas.",
    running: "Em execução",
    unread: "Não lidas",
    noPreview: "Concluído sem resposta.",
    refresh: "Atualizar",
    refreshing: "A atualizar…",
    markReadFailed: "Não foi possível marcar o resultado como lido",
    newResultsTitle: (count: any) => `${count} novos resultados de tarefas agendadas`,
    newResultsBody: "Abra a Inbox para os ler.",
  },
  firstRun: {
    guide: {
      title: "Configure o seu agente",
      resume: "Retomar configuração",
      upgradeRequired: "O Hermes neste computador precisa de uma atualização para a configuração sem sessão. Nesse computador, execute hermes update, reinicie o Hermes e tente novamente. Os seus chats não são alterados.",
      intro: "Algumas preferências opcionais e, depois, o seu chat habitual. A configuração nunca cria uma conversa.",
      appearance: "Aspeto",
      model: "Escolha um modelo",
      ready: "O seu modelo está pronto.",
      providerNeeded: "Ligue um fornecedor ou utilize o modelo gratuito antes de enviar uma mensagem.",
      freeModel: "Utilizar modelo gratuito",
      freeUnavailable: "O modelo gratuito não está disponível aqui. Ligue um fornecedor ou escolha um mais tarde.",
      providers: "Ligar um fornecedor",
      finish: "Concluir configuração",
      skip: "Ignorar configuração",
      back: "Voltar",
      check: "Verificar disponibilidade",
      checking: "A verificar…",
      privacy: "A partilha de métricas de utilização é opcional.",
    },
    beats: {
      layout: "Layout",
      plugins: "Plugins",
    },
  },
  catalog: {
    hooks: "Hooks",
    middleware: "Middleware",
  },
  connectorsPage: {
    add: {
      pastePlaceholder: "npx -y @modelcontextoprotocol/server-filesystem /path/to/dir",
      typeStdio: "STDIO",
      typeHttp: "Streamable HTTP",
      url: "URL",
      authOauth: "OAuth",
      keyPlaceholder: "KEY",
    },
  },
  common: {
    bots: "Bots",
  },
  boot: {
    webapp: {
      ready: "O Hermes está pronto",
      steps: {
        startingConnection: "A iniciar ligação",
        startingHermes: "A iniciar o Hermes…",
      },
    },
  },
  notifications: {
    errors: {
      errorPage: (status: any) => status === null
                ? 'O servidor devolveu um erro. Tente novamente.'
                : `O servidor devolveu um erro (${status}). Tente novamente.`,
    },
  },
  butterbar: {
    legal: {
      after: ".",
    },
  },
  promptNotices: {
    sessionCommands: {
      titleSet: (title: any, queued: any) => `Título da sessão definido: ${title}${queued ? ' (em fila enquanto a sessão é inicializada)' : ''}`,
      titleCleared: "Título da sessão removido.",
    },
    desktopCommands: {
      historyHermes: "Hermes",
      backupUsage: "utilização: /backup export [perfil] | /backup import — /backup snapshot é executado no terminal",
    },
  },
  freePlanLimit: {
    title: "Atingiu o limite gratuito",
    body: (time: any) => (time ? `A sua utilização gratuita é reposta às ${time}. ` : '') +
            'Os planos começam nos $20/month com utilização incluída em qualquer modelo e com o Hermes na nuvem, que continua a funcionar quando o computador está desligado.',
    status: (time: any) => (time ? `Limite gratuito atingido · Repõe às ${time}` : 'Limite gratuito atingido'),
    viewPlans: "Ver planos",
    sendWhenResets: "Enviar quando for reposto",
    sendsAt: (time: any) => `Envia às ${time}`,
    welcomeBack: "Bem-vindo de volta! Quer que eu envie o seu pedido anterior?",
    sendPrompt: "Enviar pedido anterior",
  },
  sendDiagnostics: {
    links: {
      discord: "Discord",
    },
  },
  keybinds: {
    actions: {
      nav: {
        back: "Voltar",
        forward: "Avançar",
      },
      agents: {
        new: "Novo perfil (página Perfis)",
      },
    },
  },
  settings: {
    nav: {
      gateway: "Gateways",
      mcp: "MCP",
      usage: "Utilização",
      system: "Sistema",
      plugins: "Plugins",
    },
    plugins: {
      installModal: {
        runInBackground: "Executar em segundo plano",
        repoPlaceholder: "https://github.com/owner/repo",
      },
    },
    vault: {
      originPlaceholder: "https://github.com",
      originPlaceholderCheckout: "https://shop.example.com",
      identifierTypes: {
        email: "Email",
      },
      cvcField: "CVC",
    },
    notifications: {
      kinds: {
        inbox: {
          label: "Resultados de tarefas agendadas",
          description: "Uma tarefa agendada terminou e o resultado está na Inbox.",
        },
      },
      testTitle: "Hermes",
    },
    sections: {
      chat: "Chat",
    },
    appearance: {
      redesign: {
        toolViewTitle: "Chamadas de ferramentas",
        toolViewDesc: "Simples hides raw tool payloads; Technical shows full input/output.",
        product: "Simples",
        introSplashTitle: "Ecrã de boas-vindas",
        embedsTitle: "Pré-visualizações de ligações",
      },
      installPlaceholder: "publisher.extension",
    },
    backup: {
      unavailableHere: "Não disponível para este agente: as suas definições estão numa configuração remota, em vez de num ficheiro de definições no computador, e a cópia de segurança e a transferência copiam esse ficheiro.",
      down: "Offline",
      routinesPaused: (count: any, agent: any) => `${count} ${count === 1 ? 'tarefa agendada' : 'tarefas agendadas'} foram transferidas em pausa para ${agent}, pelo que cada uma continua a ser executada apenas aqui. Quando estiver pronto, mova-as na página Tarefas agendadas: pause-as aqui e retome-as lá.`,
    },
    customEndpoints: {
      namePlaceholder: "Axet Proxy",
    },
    about: {
      prestageTitle: "Preparar atualizações em segundo plano",
      prestageDesc: "Transfira e prepare atualizações da aplicação enquanto o Hermes está em execução, para que o reinício demore apenas alguns segundos.",
      prestageFailed: "Não foi possível guardar a definição de atualização em segundo plano",
    },
    config: {
      attachmentSizeUnit: "MB",
    },
    connections: {
      kindLocal: "Local",
      kindSsh: "SSH",
      labelPlaceholder: "Homelab",
    },
    gateway: {
      webappOauthPaste: {
        placeholder: "http://127.0.0.1:…/webapp/gateway-connections/oauth/callback?…",
      },
      webAccess: {
        multiAccount: (providers: any) => `Iniciar sessão através de ${providers} pode permitir mais do que uma conta. Todas as pessoas que iniciarem sessão atuarão em seu nome, com os mesmos chats, memória, agente e terminal. Dê a cada pessoa o seu próprio perfil ou instância do Hermes.`,
        multiAccountDocs: "Um proprietário por Hermes",
      },
    },
    search: {
      menuPlaceholder: "Pesquisar definições…",
      menuLabel: "Pesquisar definições",
      appearancePlaceholder: "Pesquisar aspeto…",
      advancedPlaceholder: "Pesquisar opções avançadas…",
      noResults: (query: any) => `Nenhuma definição corresponde a “${query}”`,
      searchAll: "Pesquisar todas as definições",
      agentPrefix: "Agente",
    },
    model: {
      moaNotConnected: "Não ligado",
      moaOpenProviders: "Abrir fornecedores",
      tasks: {
        mcp: {
          label: "MCP",
        },
      },
      subagents: {
        routing: {
          plugin: "Plugin",
          tierNormal: "Normal",
          daybreakLabel: "Daybreak",
          contextLabel: "Contexto",
          contextStandard: "Padrão",
          contextExtended: (size: any) => `Alargado (${size})`,
          contextHint: "Uma janela de contexto maior apenas para esta rota; utiliza mais do seu plano por turno.",
        },
      },
    },
    billing: {
      state: {
        autoRefill: {
          notAvailablePill: "—",
        },
      },
    },
    providers: {
      revokeFailedTitle: "Credenciais locais removidas — a revogação remota falhou",
      revokeFailedMessage: (provider: any) => `O início de sessão local de ${provider} foi removido, mas a revogação remota falhou.`,
      revokeFailedMessageWithUrl: (provider: any, url: any) => `O início de sessão local de ${provider} foi removido, mas a revogação remota falhou. Revogue o acesso em ${url}.`,
      manageConnections: "Gerir aplicações ligadas",
      signOutLocal: "Terminar sessão neste dispositivo",
      disconnectAccount: "Desligar conta",
      signOutConfirm: "Os outros dispositivos com sessão iniciada nesta conta permanecem ligados.",
      disconnectConfirm: "Isto revoga o acesso do Hermes ao fornecedor e remove as credenciais deste dispositivo.",
    },
    toolsets: {
      browserRealProfile: {
        unavailable: "Não disponível: o computador em execução Hermes não tem o Chrome, Edge, Brave ou Chromium definido como navegador predefinido, pelo que não existe nenhum perfil para copiar. Os agentes na nuvem nunca têm um.",
        unavailableNoProfile: "Ainda não disponível: o navegador predefinido do computador onde o Hermes é executado nunca foi aberto, pelo que não existe nenhum perfil para copiar. Abra-o uma vez para criar um e volte depois.",
      },
    },
  },
  skills: {
    inventoryScopeHint: "As instalações estão limitadas ao agente e computador selecionados. A ativação e as substituições de ferramentas específicas do agente encontram-se nas definições do agente. As contas de conectores alojados são partilhadas pelos agentes que utilizam a mesma conta Nous.",
    agentScopeHint: "As alterações aplicam-se apenas a este agente. As conversas existentes mantêm as ferramentas atuais.",
    toolSecretsHint: "Chaves de API, endpoints e fornecedores utilizados por este agente. Os inícios de sessão dos fornecedores podem ser partilhados entre agentes; as contas de conectores alojados são partilhadas pelos agentes que utilizam a mesma conta Nous.",
    openAgentSettings: "Definições do perfil",
    openToolLibrary: "Explorar a biblioteca de ferramentas",
    remotePluginHint: "Abra este perfil no respetivo Gateway para gerir os seus Plugins. A instalação de Plugins utiliza o Gateway ligado.",
    showAllToolsets: (count: any) => `Mostrar todos ${count}`,
    sortAlpha: "A–Z",
    provenance: {
      hub: "Hub",
    },
    tabPlugins: "Plugins",
    plugins: {
      halfDesktop: "Desktop",
      kindDesktop: "Desktop",
      restartRequired: "É necessário reiniciar",
      restartRequiredTip: "Reinicie o Hermes para que este Plugin tenha efeito.",
      restartRequiredToast: (name: any) => `${name} está ativo. Reinicie o Hermes para que tenha efeito.`,
      restartRequiredBanner: (count: any, names: any) => count === 1
                ? `${names} precisa de reiniciar o Hermes para ter efeito.`
                : `${count} Plugins precisam de reiniciar o Hermes para ter efeito: ${names}.`,
      checkForUpdates: "Procurar atualizações",
      checkingForUpdates: "A verificar…",
      updatesAvailable: (count: any) => `${count} atualização de Plugin${count === 1 ? '' : 's'} disponível`,
      checkFailed: "Não foi possível procurar atualizações",
      checkUnsupported: "Este backend não pode procurar atualizações de Plugins. Atualize o Hermes para ativar esta função",
    },
  },
  commandCenter: {
    allAgents: "Todos os agentes",
    agentLabel: "Agente",
    portalBilling: "A faturação e os créditos são geridos no Portal",
    status: "Estado",
    troubleshooting: "Resolução de problemas",
    logs: "Registos",
    thisDevice: "Este dispositivo",
    activeChats: "Chats ativos",
    versionLabel: "Versão",
  },
  messaging: {
    catalog: {
      sectionTitle: "Disponível para instalar",
      badges: {
        official: "Oficial",
        verified: "Verificado",
      },
      notInstalled: "Não instalado",
      intro: (name: any) => `${name} é um Plugin do catálogo do Hermes. A instalação ativa-o e, depois, pode introduzir aqui as respetivas credenciais.`,
      disclosure: "Informação:",
      install: "Instalar",
      installing: "A instalar…",
      installed: (name: any) => `${name} instalado`,
      installedDetail: "Introduza as credenciais para o ligar.",
      installFailed: (name: any) => `Não foi possível instalar ${name}`,
      lazyOff: "As instalações automáticas de Plugins estão desativadas (security.allow_lazy_installs), pelo que o Hermes não o instala a partir daqui.",
      runCommand: "Instale-o a partir de um terminal:",
    },
    fieldCopy: {
      MATTERMOST_URL: {
        placeholder: "https://mattermost.example.com",
      },
      MATRIX_HOMESERVER: {
        placeholder: "https://matrix.org",
      },
      MATRIX_USER_ID: {
        placeholder: "@hermes:example.org",
      },
      SIGNAL_HTTP_URL: {
        placeholder: "http://127.0.0.1:8080",
      },
    },
  },
  webhooks: {
    signatureOptions: {
      github: "GitHub",
      gitlab: "GitLab",
      linear: "Linear",
    },
    deliverOptions: {
      telegram: "Telegram",
      discord: "Discord",
      slack: "Slack",
      email: "Email",
    },
  },
  profiles: {
    remoteOverride: {
      urlPlaceholder: "https://hermes.example.com",
    },
    env: "env",
    renameDescSuffix: ".",
  },
  cron: {
    deliveryLabels: {
      telegram: "Telegram",
      discord: "Discord",
      slack: "Slack",
      email: "Email",
    },
    scriptLabel: "Script",
    scriptBadge: "script",
  },
  artifacts: {
    zero: "0",
    colLocationLink: "URL",
    chat: "Chat",
  },
  sidebar: {
    filter: {
      tokens: "Tokens",
      manual: "Manual",
      pr: "PR",
    },
    nav: {
      inbox: "Inbox",
    },
    terminal: "Terminal",
    row: {
      statusWorking: "A trabalhar",
      statusNeedsYou: "Precisa de si",
      statusNeedsInput: "Precisa de dados",
      statusDelegatingSimple: (count: any) => `${count} em execução`,
      statusDelegatingAdvanced: (count: any) => `${count} ${count === 1 ? 'subagente' : 'subagentes'}`,
      statusBackgroundSimple: "Em execução",
      statusBackgroundAdvanced: "Tarefa em segundo plano",
      popoverWorkingSimple: (count: any) => `A escrever a resposta · ${count} ${count === 1 ? 'tarefa' : 'tarefas'} em execução`,
      popoverWorkingAdvanced: (count: any) => `A escrever a resposta · ${count} ${count === 1 ? 'subagente' : 'subagentes'} em execução`,
      popoverDelegatingSimple: (count: any) => `A concluir · ${count} ${count === 1 ? 'tarefa' : 'tarefas'} restantes`,
      popoverDelegatingAdvanced: (count: any) => `${count} ${count === 1 ? 'subagente' : 'subagentes'} em execução`,
      taskStatusRunning: "Em execução",
      taskStatusDone: "Concluído",
      srDelegatingSimple: (count: any) => `resposta pronta, ${count} ${count === 1 ? 'tarefa' : 'tarefas'} ainda em execução`,
      srDelegatingAdvanced: (count: any) => `resposta pronta, ${count} ${count === 1 ? 'subagente' : 'subagentes'} ainda em execução`,
      srAllTasksDoneSimple: "todas as tarefas concluídas",
      srAllTasksDoneAdvanced: "todos os subagentes concluídos",
      rollupNeedsYou: (count: any) => `${count} precisa de si`,
      rollupWorking: (count: any) => `${count} a trabalhar`,
      rollupRunning: (count: any) => `${count} em execução`,
      ageDay: "d",
      ageHour: "h",
      ageMin: "m",
    },
  },
  composer: {
    browseAllSessions: "Explorar todas as sessões…",
    sessionControls: "Controlos da sessão",
    voiceEngineLiveShort: "GPT-Live",
    wakeWordLabel: "Palavra de ativação",
    wakeWordHint: (phrase: any) => `Diga "${phrase}" para começar`,
    urlPlaceholder: "https://example.com/post",
    themeTryPost: ".",
    url: "URL…",
    messageHermes: "Enviar mensagem ao Hermes",
    portalPlaceholders: ["Pergunte qualquer coisa ao Hermes", "Dê uma tarefa ao Hermes", "Automatize algo com o Hermes"],
    talkToHermes: "Falar com o Hermes",
    dictate: "Ditado",
    cancelDictation: "Cancelar ditado",
    stopAndSend: "Parar e enviar",
    dictationStarted: "Ditado iniciado",
    dictationAdded: "Ditado adicionado à sua mensagem",
    dictationCanceled: "Ditado cancelado",
    hermesWorking: "O Hermes está a trabalhar",
    stopAnnouncement: "Parado",
    hermesListening: (agent: any) => `${agent} está a ouvir…`,
    hermesTalking: (agent: any) => `${agent} está a falar…`,
    announceListening: (agent: any) => `${agent} está a ouvir`,
    announceTalking: (agent: any) => `${agent} está a falar`,
    hermesMuted: (agent: any) => `${agent} está silenciado`,
    voiceConversationEnded: "Conversa de voz terminada",
    fileAdded: (name: any) => `${name} adicionado`,
    voiceOptions: "Opções de voz",
    voiceSettings: "Definições de voz",
    addFilesOrLinks: "Adicionar ficheiros ou ligações",
    filesAndPhotos: "Ficheiros e fotografias",
    link: "Link",
    attachTipSimple: (paste: any) => `Arraste ficheiros ou cole (${paste})`,
    attachTipAdvanced: "@ para ficheiros, / para comandos",
    moreOptions: "Mais opções",
    changeModel: "Alterar modelo",
    queuedForRun: "Em fila · envia quando esta execução terminar",
  },
  updates: {
    channels: {
      canary: "Canary",
    },
    latestBodyBackendTrack: (track: any) => `O backend está a executar a versão mais recente (${track}).`,
    latestBodyBackendAhead: (track: any) => `O backend está à frente da versão mais recente (${track}).`,
    restartToUpdate: "Reiniciar para atualizar",
    updateStagedReady: "Atualização pronta — reinicie para aplicar",
    updatePreparingBackground: "A preparar atualização em segundo plano…",
    appName: "Hermes",
    versionDetailsCommit: "Commit",
    versionDetailsDistributionStore: "Microsoft Store",
    versionDetailsRuntime: "Runtime",
  },
  install: {
    remoteUrlPlaceholder: "https://gateway.example.com/hermes",
  },
  onboarding: {
    qwenOAuthDiscontinued: "O início de sessão OAuth do Qwen foi descontinuado. Execute este comando num terminal, escolha um fornecedor Qwen com chave de API e, depois, volte e escolha «Iniciei sessão»:",
    pro: "Pro",
  },
  freeTier: {
    providerName: "Nous",
  },
  modelPicker: {
    localDownloadsHeading: "Local",
    pro: "Pro",
    usageFree: "Gratuito",
    usageBasis: (model: any) => `1× = ${model} preço`,
    usageMultiplierTip: (multiplier: any, model: any) => `Utiliza cerca de ${multiplier}× da utilização do seu plano por pedido, em comparação com ${model}.`,
    usageLessTip: (model: any) => `Utiliza menos da utilização do seu plano por pedido do que ${model}.`,
  },
  shell: {
    modelOptions: {
      ultra: "Ultra",
      daybreak: "Daybreak",
      extendedContext: (size: any) => `${size} contexto`,
    },
    gatewayMenu: {
      connectionLabel: "Ligação",
      inferenceLabel: "Inferência",
      gateway: "Gateway",
      offline: "Offline",
      machineStatus: (machine: any, status: any) => `${machine} estado: ${status}`,
      checkAgain: "Verificar novamente",
      switchToMachine: "Mudar para este gateway",
      machineSettings: "Gateways",
      restartTitle: "Reiniciar o gateway?",
      restartBody: "Turns em execução neste Gateway param. O Gateway regressa dentro de alguns segundos e volta a ligar-se automaticamente.",
    },
    approvalMode: {
      perProfile: "Por perfil",
      perProfileDescription: "Os modos de aprovação são definidos por perfil. Abra um bot ou perfil para alterar o respetivo modo.",
      manual: "Manual",
    },
    statusbar: {
      promptCacheLive: "Cache ativa",
      promptCacheCold: "Cache fria",
      promptCacheLiveTitle: (until: any) => `A cache do pedido está ativa até ${until} — a sua próxima mensagem reutiliza-a, por isso custa menos e começa mais depressa`,
      promptCacheColdTitle: "A cache do pedido está fria — a sua próxima mensagem volta a processar todo o pedido ao preço total",
      togglePromptCache: "Cache do pedido",
      gateway: "Gateway",
      backend: "Voltarend",
      gatewayOffline: "offline",
      gatewayTitle: "Gateway",
      toggleTerminal: "Terminal",
      cron: "Cron",
      webhooks: "Webhooks",
      systemResources: {
        ram: "RAM",
      },
      contextUsagePanel: {
        categories: {
          mcp: "MCP",
        },
      },
    },
  },
  rightSidebar: {
    terminal: "Terminal",
  },
  preview: {
    diff: "DIFF",
  },
  zones: {
    resizePanes: "Redimensionar painéis",
    editTitle: "Disposições",
  },
  assistant: {
    thread: {
      showNewer: "Mostrar mensagens mais recentes",
      pinPrompts: "Fixar pedidos",
      unpinPrompts: "Desafixar pedidos",
    },
    themePicker: {
      layout: "Layout",
    },
    catalogInstall: {
      kind: {
        plugin: "plugin",
      },
      commitLabel: "Commit",
    },
    tool: {
      notRecordedCalls: (count: any) => `${count} chamada${count === 1 ? '' : 's'} de ferramenta não registada${count === 1 ? '' : 's'}`,
      previewSummary: (size: any) => `A mostrar a pré-visualização (${size} total)`,
      previewSummaryUnknown: "A mostrar a pré-visualização",
      showAllOutput: "Mostrar todos",
      loadingFullOutput: "A carregar…",
      loadFullOutputFailed: "Não foi possível carregar toda a saída",
      retryLoadFullOutput: "Tentar novamente",
      prefixes: {
        browser: "Navegador",
        web: "Web",
      },
    },
  },
  prompts: {
    sudoRequestClosed: "O comando deixou de aguardar pela palavra-passe. Execute-o novamente.",
  },
  desktop: {
    sessionOpenFailed: "Não foi possível abrir esta sessão",
    sessionOwnerConflictTitle: "Não foi possível abrir este chat",
    sessionOwnerConflictBody: "Já está aberto outro chat com o mesmo ID. Feche-o primeiro ou abra este chat numa nova janela.",
    steerAttachmentsIgnoredBody: "O Steer não pode transportar anexos; utilize /queue ou envie-o depois do turno.",
    yoloTitle: "YOLO",
  },
  pageDescriptions: {
    library: "Imagens, ficheiros e ligações que os seus agentes criaram ou guardaram, tudo num só lugar.",
    agent: "O que este agente pode fazer, o que sabe e quando trabalha autonomamente.",
    providers: "Os serviços de IA utilizados pelos seus agentes. Inicie sessão com uma conta ou adicione uma chave.",
    toolsKeys: "Chaves que permitem aos seus agentes utilizar ferramentas externas, como pesquisa na Web ou voz.",
    mainModel: "O modelo com que começam os novos chats e o nível de raciocínio utilizado.",
    behavior: "Como os seus agentes comunicam consigo e o que mostram num chat.",
    projectsDiscovery: "Onde os seus agentes trabalham neste computador e que pastas o Hermes verifica para encontrar projetos.",
  },
}