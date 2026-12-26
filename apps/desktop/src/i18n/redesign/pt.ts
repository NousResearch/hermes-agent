import type { RedesignOverlay } from './types'

// Portuguese wording for the redesigned shell: only the keys whose text differs from the base catalog.
export const ptRedesign: RedesignOverlay = {
  inbox: {
    emptyDesc:
      'Esta Caixa de entrada mostra os resultados que as rotinas deste agente enviam para cá. Confira as configurações de entrega e as execuções recentes de uma rotina em Rotinas.',
    newResultsTitle: (count: number) => `${count} novos resultados de rotinas`
  },
  gatewayAutostart: {
    changeLater: 'Você pode mudar isso a qualquer momento em Configurações → Sistema → Inicialização.'
  },
  sharedMetrics: {
    collectedReliability:
      'Saúde do app: crashes, velocidade de início e de resposta, atualizações, conexões de mensageria, quantas máquinas de cada tipo você conecta, como elas fazem login e iniciam, e se a conexão funciona',
    collectedMilestones: 'Configuração: quais passos terminaram, conexões de provedores, quantas skills, plugins e rotinas',
    sending:
      'Se você compartilhar, o Hermes envia estatísticas para a Nous uma vez por dia com um ID aleatório para este agente. Exceto um aviso único de que o Hermes foi instalado, estatísticas de antes de você aceitar nunca são enviadas. Mude isso quando quiser em Configurações.',
    sendDesc:
      'Apenas contagens, enviadas uma vez por dia com um ID aleatório para este agente. Nunca as suas mensagens, arquivos, caminhos ou textos de erro.',
    consentBody:
      'O Hermes pode contar como você o usa: tamanho das conversas, quais modelos e ferramentas rodam, e quando algo falha. Ele nunca grava as suas mensagens, arquivos, caminhos ou textos de erro.',
    collectedActivity: 'Conversas: tamanho, resultado, tipo de erro, tempo ativo por dia'
  },
  appTour: {
    capabilities: {
      text: 'Skills, ferramentas e plugins que o seu agente pode usar. Adicione mais aqui.'
    },
    messaging: {
      text: 'Fale com o seu agente pelo Telegram, Slack, Discord e mais.'
    },
    newSession: {
      text: 'Uma conversa nova tem o próprio contexto. Use uma por tarefa.'
    }
  },
  firstRun: {
    intro: {
      greeting: 'Oi, eu sou o seu agente.'
    },
    guide: {
      upgradeRequired:
        'O Hermes desta máquina precisa de uma atualização para a configuração sem conversa. Nela, execute hermes update, reinicie o Hermes e tente de novo. As suas conversas continuam iguais.'
    }
  },
  connectors: {
    disclaimer: 'Conectar é opcional. Autorize apenas os apps que você quer que o agente use.',
    namedAccount: (app: string, alias: string) => `O agente deu à conta de ${app} o nome ${alias}.`,
    unavailable: 'Os conectores estão indisponíveis para esta conversa.'
  },
  catalog: {
    toolsets: {
      mostUsedBlurb: 'Os toolsets que este agente mais usa.',
      essentialsBlurb: 'Ferramentas para as tarefas cotidianas do agente.',
      themes: {
        recall: {
          blurb: 'O que o agente lembra, e as skills e o histórico que ele pode buscar.'
        },
        more: {
          blurb: 'Todo o resto que este agente pode ligar.'
        }
      }
    },
    installDescription: 'Esta skill estará disponível em conversas novas. Instale apenas fontes em que você confia.',
    installHint: 'Revise a fonte antes de instalar. As mudanças valem para as conversas novas.'
  },
  connectorsPage: {
    page: {
      noMatchBody: 'Nada aqui corresponde. Adicione o seu próprio servidor MCP para dar mais ferramentas ao agente.'
    },
    dialog: {
      disconnectBody:
        'Isto desconecta a conta de todos os agentes que usam a mesma conta Nous, não só deste agente. Você pode conectá-la de novo a qualquer momento.',
      appSwitch: (name: string) => `O agente pode usar ${name}`,
      nousLine: 'Os apps da Nous seguem a sua conta, não o agente.',
      rulesSignIn: 'Faça login para mudar o que o agente pode fazer aqui.'
    },
    accounts: {
      removeBody:
        'Isto remove a conta conectada de todos os agentes que usam a mesma conta Nous, não só deste agente. As suas outras contas continuam conectadas.'
    },
    tools: {
      summaryTitle: (name: string) => `O que o agente pode fazer com ${name}`,
      summaryPreviewTitle: (name: string) => `O que o agente poderia fazer com ${name} depois que você conectar`,
      goneBody: 'O agente não pode chamá-lo mais. A linha continua até você removê-la, então nada some.'
    }
  },
  common: {
    bots: 'Agentes'
  },
  boot: {
    steps: {
      connectingGateway: 'Conectando à máquina',
      loadingSessions: 'Carregando conversas recentes'
    },
    failure: {
      remoteTitle: 'Login necessário na máquina remota',
      remoteDescription:
        'A sua sessão da máquina remota expirou. Faça login de novo para reconectar. Nada aqui apaga as suas conversas ou configurações.',
      useLocalGateway: 'Usar a máquina local',
      gatewaySettings: 'Configurações da máquina',
      remoteSignInHint: signInLabel =>
        `Encerra a sessão salva do navegador remoto e depois abre ${signInLabel}. Use esta máquina para trocar para o backend empacotado.`,
      remoteFailureHint: 'Confira a URL e o login em Configurações da máquina, ou mude para a máquina local.',
      cloudDownDescription:
        'O agente na nuvem gerenciado pela Nous ao qual você está conectado está retornando um erro de servidor. Não dá para reiniciá-lo daqui — confira o status dele, mude para a máquina local ou busque suporte.',
      signedInMessage: 'Reconectando à máquina remota…',
      signInToRemoteGateway: 'Fazer login na máquina remota'
    }
  },
  notifications: {
    errors: {
      gatewayAuthFailed:
        'Este Hermes já não aceita o seu login salvo. Abra Máquinas e faça login de novo (ou cole um novo token de acesso), e tente outra vez.'
    },
    actions: {
      openGateways: 'Abrir Máquinas'
    },
    voice: {
      liveDelegationFailed: 'Não foi possível passar a solicitação ao agente',
      couldNotStartSession: 'Não foi possível iniciar a conversa de voz',
      liveEnded: 'A conversa de voz ao vivo terminou',
      liveEndedConnectionLost: 'A conversa de voz ao vivo perdeu a conexão.',
      liveEndedClosed: 'A conversa de voz ao vivo foi fechada pelo serviço.'
    },
    native: {
      inputBody: 'O agente está esperando a sua resposta.',
      turnDoneTitle: 'O agente terminou'
    }
  },
  promptNotices: {
    sessionCommands: {
      busy: command =>
        `conversa ocupada — o agente ainda está respondendo. Pare a resposta atual primeiro (botão Parar, ou Ctrl+C em um terminal) e depois execute /${command}.`,
      busyCompressing: command => `conversa ocupada — um /compress está em execução; execute /${command} quando ele terminar.`,
      titleSet: (title, queued) => `Título da conversa definido: ${title}${queued ? ' (na fila enquanto a conversa começa)' : ''}`,
      titleCleared: 'Título da conversa limpo.'
    },
    desktopCommands: {
      configFooter:
        'Mude as configurações em Configurações, ou edite o config.yaml com `hermes config edit` na máquina que executa o Hermes.',
      historyHermes: 'Agente',
      saveLegacyRefused:
        'Não salvo: o Hermes desta máquina não consegue exportar uma cópia censurada, nomeada ou fora do JSON. Atualize o Hermes, ou execute /save sem opções para escrever o JSON puro naquela máquina.',
      savedOnHost: path => `Salvo na máquina que executa o Hermes: ${path}`,
      exportRemote:
        'A /export empacota um agente da máquina que executa o Hermes, que não é este computador. Execute `hermes profile export` naquela máquina.',
      importRemote:
        'A /import instala um agente na máquina que executa o Hermes, que não é este computador. Execute `hermes profile import <archive>` naquela máquina.',
      checkpointsDisabled: 'Os checkpoints não estão ativados para esta conversa (defina checkpoints.enabled no config.yaml).',
      backupUsage: 'uso: /backup export [agent] | /backup import — o /backup snapshot roda no terminal'
    }
  },
  sendDiagnostics: {
    privacyNotice:
      'Isto envia um pacote de depuração para um armazenamento interno da Nous (não é um paste público). Ele inclui informações do sistema (SO, versões, provedor, quais chaves de API estão configuradas — nunca as chaves em si) e os logs completos do agente, do serviço Hermes e do desktop (até 512 KB cada), que provavelmente contêm conteúdo de conversas, saídas de ferramentas e caminhos de arquivos. Segredos são removidos antes do envio. O pacote pode ser visto apenas pela equipe da Nous e por moderadores do Discord autorizados, e é apagado automaticamente após 14 dias.'
  },
  keybinds: {
    categories: {
      profiles: 'Agentes',
      session: 'Conversa'
    },
    actions: {
      'nav.profiles': 'Abrir agentes',
      'nav.cron': 'Abrir rotinas',
      'view.toggleProfileRail': 'Mostrar/ocultar a barra de agentes',
      'profile.default': 'Mudar para o agente padrão',
      'profile.switch.1': 'Mudar para o agente 1',
      'profile.switch.2': 'Mudar para o agente 2',
      'profile.switch.3': 'Mudar para o agente 3',
      'profile.switch.4': 'Mudar para o agente 4',
      'profile.switch.5': 'Mudar para o agente 5',
      'profile.switch.6': 'Mudar para o agente 6',
      'profile.switch.7': 'Mudar para o agente 7',
      'profile.switch.8': 'Mudar para o agente 8',
      'profile.switch.9': 'Mudar para o agente 9',
      'profile.switch.10': 'Mudar para o agente 10',
      'profile.switch.11': 'Mudar para o agente 11',
      'profile.switch.12': 'Mudar para o agente 12',
      'profile.switch.13': 'Mudar para o agente 13',
      'profile.switch.14': 'Mudar para o agente 14',
      'profile.switch.15': 'Mudar para o agente 15',
      'profile.switch.16': 'Mudar para o agente 16',
      'profile.switch.17': 'Mudar para o agente 17',
      'profile.switch.18': 'Mudar para o agente 18',
      'profile.next': 'Próximo agente',
      'profile.prev': 'Agente anterior',
      'profile.toggleAll': 'Alternar a visão de todos os agentes',
      'profile.create': 'Criar agente',
      'agents.new': 'Novo agente (página Agentes)',
      'nav.artifacts': 'Abrir a biblioteca',
      'session.new': 'Nova conversa',
      'session.newTab': 'Nova aba de conversa',
      'session.next': 'Próxima conversa',
      'session.prev': 'Conversa anterior',
      'session.slot.1': 'Mudar para a conversa recente 1',
      'session.slot.2': 'Mudar para a conversa recente 2',
      'session.slot.3': 'Mudar para a conversa recente 3',
      'session.slot.4': 'Mudar para a conversa recente 4',
      'session.slot.5': 'Mudar para a conversa recente 5',
      'session.slot.6': 'Mudar para a conversa recente 6',
      'session.slot.7': 'Mudar para a conversa recente 7',
      'session.slot.8': 'Mudar para a conversa recente 8',
      'session.slot.9': 'Mudar para a conversa recente 9',
      'session.focusSearch': 'Buscar conversas',
      'session.togglePin': 'Fixar/desfixar a conversa atual',
      'session.archive': 'Arquivar a conversa atual',
      'view.toggleSidebar': 'Alternar a barra lateral de conversas',
      'view.cycleSidebarGrouping': 'Alternar o agrupamento de conversas'
    }
  },
  settings: {
    subpages: {
      gatewayConnection: 'Máquina principal'
    },
    nav: {
      gateway: 'Máquinas',
      sessions: 'Conversas'
    },
    plugins: {
      installModal: {
        profileLabel: 'Instalar para o agente',
        desktopTargetFromPackage: 'Carregado neste app a partir do pacote acima — igual para todos os agentes'
      }
    },
    backup: {
      pitchPoints: [
        'Sempre ativo: os seus agentes continuam trabalhando, respondendo e executando rotinas quando este computador está em suspensão ou desligado.',
        'Sem costura no app móvel: converse com os mesmos agentes, com o histórico incluído, direto do celular.',
        'Os mesmos agentes em todo lugar: desktop, web e celular falam com um só lugar.',
        'O seu computador continua como está: isto copia os seus agentes, não os move para fora.'
      ],
      botNote: agent =>
        `Bots de mensageria (Telegram, Discord…) chegam desligados em ${agent} e as rotinas chegam pausadas, então este computador continua respondendo. Os logins ficam aqui: faça login de novo lá.`,
      backupHelp:
        'Um arquivo com tudo: cada agente, configurações, memória, skills, rotinas, histórico de conversas e chaves. Mantenha-o privado.',
      routinesPaused: (count, agent) =>
        `${count} ${count === 1 ? 'rotina' : 'rotinas'} ${count === 1 ? 'chegou' : 'chegaram'} pausadas em ${agent}, então cada uma ainda roda só aqui. Quando você quiser, mova-as na página Rotinas: pause aqui, retome lá.`
    },
    vault: {
      otpHint:
        'A “chave de configuração” que o site mostra quando você ativa a 2FA. Com ela salva, o agente gera os códigos sozinho.'
    },
    notifications: {
      kinds: {
        input: {
          description: 'O agente fez uma pergunta ou precisa de uma senha ou segredo.'
        },
        inbox: {
          label: 'Resultados de rotinas',
          description: 'Uma rotina terminou e o resultado dela está na Caixa de entrada.'
        }
      }
    },
    searchPlaceholder: {
      gateway: 'Conexão da máquina...',
      sessions: 'Buscar conversas arquivadas...'
    },
    appearance: {
      reactionsDesc: 'Tapbacks de emoji estilo iMessage — reaja às mensagens, e o agente pode reagir às suas.',
      tipsDesc:
        'Dicas ocasionais do app e do seu agente. Cada dica aparece uma vez. Desliga automaticamente depois dos seus primeiros 30 dias; você pode ligar de novo.',
      toursDesc:
        'Deixe o agente destacar cada passo enquanto ele guia você pelo app. Desliga automaticamente depois dos seus primeiros 30 dias; você pode ligar de novo.',
      themeProfileNote: profile => `Salvo para ${profile} — cada agente mantém o próprio tema.`,
      pet: {
        intro:
          'Adote um mascote petdex animado que flutua sobre o app e reage ao que o agente está fazendo — corre enquanto ferramentas executam, comemora quando dá certo e faz cara de triste quando algo falha.'
      },
      sessionDensityTitle: 'Densidade da lista de conversas',
      sessionDensityDesc: 'Escolha quanto contexto aparece abaixo dos títulos das conversas na barra lateral.'
    },
    uninstallSection: {
      options: {
        full: {
          description: 'Remove o app, o agente e todos os dados de usuário — configuração, conversas, rotinas, segredos, logs.'
        }
      }
    },
    memoryLayers: {
      noProviderDesc:
        'O agente usa apenas a camada integrada abaixo. Escolha um provedor externo em Configurações › Memória e contexto para adicionar um.',
      builtinDesc:
        'MEMORY.md e USER.md são a memória do próprio agente, separada de qualquer provedor externo. Ambos carregam nas conversas por padrão; os interruptores de memória e de perfil de usuário em Configurações › Memória e contexto desligam cada um. Um provedor soma a esta camada; nunca a substitui.',
      selectedDesc: current => `Ainda não ativo: as conversas continuam usando ${current} até esta escolha ser salva.`,
      providerDesc: name => `${name} adiciona a própria memorização a cada conversa, por cima da camada integrada.`
    },
    about: {
      channel: {
        backendTitle: 'Canal de atualização da máquina',
        heldBody: v =>
          `Esta build é mais nova que a versão ${v}. As suas conversas já usam um runtime do Hermes que a ${v} não consegue abrir, então o Hermes fica nesta build até uma versão mais nova ser lançada.`
      }
    },
    connections: {
      title: 'Máquinas registradas',
      intro:
        'Gerencie este dispositivo e cada máquina com Hermes que ele alcança por conexões remotas, SSH ou Cloud.',
      stagedNote:
        'Toda máquina continua conectada. Agentes, conversas, mensageria e rotinas ficam com a sua máquina, e Conversas pode mostrar todas ao mesmo tempo.',
      launchModeTitle: 'Ao iniciar, voltar para Conversas na última máquina usada',
      launchModeDesc: 'Quando desligado, Conversas abre na máquina principal.',
      searchPlaceholder: 'Buscar máquinas…',
      noSearchResults: 'Nenhuma máquina corresponde à sua busca.',
      addConnection: 'Adicionar máquina',
      kindRemote: 'Máquina remota',
      kindRemoteDesc: 'Uma máquina com Hermes acessível por HTTP(S) — LAN, Tailscale ou internet.',
      urlTitle: 'URL da máquina',
      headersTitle: 'Cabeçalhos de conexão extras',
      headersDesc:
        'Enviados com cada requisição HTTP e WebSocket a esta máquina — para proxies de acesso como o Cloudflare Access (CF-Access-Client-Id / CF-Access-Client-Secret). Os valores são guardados criptografados. Cabeçalhos que o Hermes gerencia (Authorization, Cookie, Host…) são ignorados.',
      duplicateUrl: (label: string) => `Já existe uma conexão para esta URL de máquina (“${label}”).`
    },
    managedUpdates: {
      intro:
        'Atualize instalações SSH gerenciadas pelo Desktop de forma transacional: as conversas em execução terminam, o checkout remoto se atualiza e cada agente é restaurado com um recibo correlacionado.',
      progress: 'Terminando as conversas em execução, atualizando a instalação remota e restaurando agentes…',
      scopesRestored: (profiles: string) => `Agentes restaurados: ${profiles}`,
      scopeNotRestored: (profile: string, error: string) => `Agente “${profile}” não restaurado: ${error}`
    },
    gateway: {
      loading: 'Carregando as configurações da máquina...',
      unavailableTitle: 'Configurações da máquina indisponíveis',
      webappHostDesc:
        'A Webapp sempre roda na máquina que a serve. As conexões salvas abaixo são a lista desta máquina, compartilhada com o app Hermes Desktop; as outras máquinas são alcançadas por meio desta.',
      webappOauthPaste: {
        description:
          'Se a aba de login terminou em um endereço que não carrega (este navegador não está na máquina que executa o Hermes), cole esse endereço aqui.'
      },
      webAccess: {
        pendingOn: 'Salvo. O app web vai ficar disponível depois que o Hermes reiniciar.',
        pendingOff: 'Desligado. O app web continua disponível até o Hermes reiniciar.',
        unavailableDetail: reason => `O Hermes não conseguiu iniciar o app web: ${reason}`,
        restartBusy: 'Salvo. Há uma conversa em execução, então o Hermes não reiniciou. Escolha Reiniciar o Hermes quando ela terminar.',
        restartFailed: 'Salvo, mas o Hermes não conseguiu reiniciar. Escolha Reiniciar o Hermes para tentar de novo.',
        restartFailedBecause: reason => `O Hermes não conseguiu reiniciar: ${reason}`,
        startTimedOut: 'O Hermes não iniciou o app web em 90 segundos.',
        stopTimedOut: 'O Hermes não parou o app web em 90 segundos.',
        startStages: {
          restarting: 'Reiniciando o Hermes para iniciar o app web.'
        },
        restartGateway: 'Reiniciar o Hermes',
        multiAccount: providers =>
          `O login por ${providers} pode deixar entrar mais de uma conta. Todas as pessoas que fizerem login agem como você, com as mesmas conversas, memória, agentes e terminal. Dê a cada pessoa o próprio agente ou instalação do Hermes.`
      },
      title: 'Conexão da máquina',
      intro:
        'Local por padrão. Use remoto quando este app deve executar o Hermes em outro lugar. Conecte uma máquina para descobrir os agentes dela.',
      localTitle: 'Máquina local',
      localDesc: 'O Hermes em execução neste computador.',
      cloudDesc: 'Hospedado para você. Nada para instalar.',
      remoteDesc: 'O Hermes em um servidor que você executa.',
      sshDesc: 'Conecte a uma máquina por SSH.',
      remoteTitle: 'Máquina remota',
      remoteAuthHint: 'Máquinas hospedadas usam OAuth ou usuário e senha; as auto-hospedadas podem usar um token de sessão.',
      probing: 'Verificando como esta máquina se autentica…',
      authSignedInPassword:
        'Esta máquina usa usuário e senha. Você já fez login; a sessão se renova automaticamente.',
      authSignedInOauth: 'Esta máquina usa OAuth. Você já fez login; a sessão se renova automaticamente.',
      authNeedsPassword: 'Esta máquina usa usuário e senha. Faça login para autorizar este app desktop.',
      authNeedsOauth: provider => `Esta máquina usa OAuth. Faça login com ${provider} para autorizar este app desktop.`,
      plainTextConfirmTitle: 'Guardar o token de acesso em texto puro?',
      keychainEncryptionDesc:
        'Desligado por padrão. Quando ligado, tokens de acesso e credenciais de login são criptografados com o chaveiro do sistema (Keychain Access, GNOME Keyring ou Windows DPAPI) — o sistema pode pedir permissão ou uma senha. Quando desligado, ficam guardados como arquivos puros legíveis apenas pela sua conta de usuário.',
      diagnosticsDesc: 'Abre o desktop.log no seu gerenciador de arquivos — útil quando o Hermes não inicia.',
      incompleteTitle: 'Configuração da máquina remota incompleta',
      restartingTitle: 'Reiniciando a conexão da máquina',
      savedTitle: 'Configurações da máquina salvas',
      reachableTitle: 'Máquina remota alcançável',
      signedOutMessage: 'A sessão da máquina remota foi limpa.',
      failedLoad: 'Falha ao carregar as configurações da máquina',
      testFailed: 'O teste da máquina remota falhou',
      applyFailed: 'Não foi possível aplicar as configurações da máquina',
      saveFailed: 'Não foi possível salvar as configurações da máquina',
      webappHostTitle: 'Máquina do Hermes'
    },
    profileScope: {
      editsProfile: profile => `As mudanças nesta página se aplicam ao agente “${profile}”.`
    },
    model: {
      tasks: {
        profile_describer: {
          label: 'Descritor de agentes',
          hint: 'Descrições automáticas de agentes'
        },
        title_generation: {
          hint: 'Títulos de conversas'
        }
      },
      subagents: {
        routing: {
          modes: {
            profile_routes: {
              label: 'Rotas de agente',
              description: 'Subagentes rodam como um dos seus agentes, usando o modelo, as skills e as chaves dele.'
            }
          },
          pluginMissing: 'Rotas de modelo e Rotas de agente vêm do plugin Advanced Delegation.',
          pluginDisabled: 'O Advanced Delegation está instalado, mas desligado para este agente.',
          blockedDisabled: 'Os subagentes não começam até o Advanced Delegation ser ligado para este agente.',
          profileRoutesTitle: 'Agentes em que os subagentes podem rodar',
          profileRoutesHint: 'Cada agente selecionado traz o próprio modelo, skills, instruções e chaves.',
          profileEmpty: 'Ainda não há outros agentes. Crie um pela barra de agentes.',
          profileMissing: name => `${name} (o agente não existe mais)`,
          inactiveProfiles: profile =>
            `As rotas de agente escolhem em qual agente cada subagente roda. Subagentes sem escolha rodam como “${profile}”.`,
          inactiveProfilesNoDefault:
            'As rotas de agente escolhem em qual agente cada subagente roda. Subagentes sem escolha usam o modelo do agente principal.'
        }
      },
      appliesDesc: 'Vale para as conversas novas. Use o seletor de modelo no composer para trocar na hora na conversa ativa.',
      mainAppliedMessage: model => `As conversas novas vão usar ${model}.`
    },
    billing: {
      errors: {
        remoteSpendingReconnect: who => `${who} Reconecte-se em Configurações → Máquinas para autorizar este dispositivo de novo.`,
        sessionRevoked: {
          message: 'A sua sessão foi encerrada. Faça login de novo em Configurações → Máquinas.'
        },
        transport: {
          message: 'A requisição de faturamento falhou antes de chegar ao Hermes.'
        }
      }
    },
    toolsets: {
      browserRealProfile: {
        prompt: {
          body: 'Deixe o agente navegar com um instantâneo do seu perfil do navegador, para os sites abrirem já com o login feito, tanto para o agente quanto na aba de navegador do app.'
        },
        description:
          'Copia os logins e os cookies do seu navegador para um instantâneo gerenciado com o qual o agente navega, e também faz login na aba de navegador do app com eles. O seu perfil real nunca é aberto diretamente. Vale para as conversas novas.',
        enabledMessage: 'As conversas novas vão navegar com um instantâneo do seu perfil do navegador.',
        disabledMessage:
          'O instantâneo do perfil será apagado e a aba de navegador do app fará logout dele; as conversas novas usam um navegador limpo.'
      },
      modelSelectedMessage: model => `${model} vale para as conversas novas.`,
      terminalBackend: {
        selectedMessage: backend => `Os comandos de terminal agora rodam via ${backend}. Vale para as conversas novas.`,
        needsSetupConfirmDescription: detail =>
          `${detail} As conversas que começarem depois desta mudança ficarão sem terminal e sem ferramentas de arquivos até a configuração terminar.`,
        needsSetupConfirmDescriptionGeneric:
          'Este backend ainda não está configurado. As conversas que começarem depois desta mudança ficarão sem terminal e sem ferramentas de arquivos até a configuração terminar.',
        switchedToLocal: 'Os comandos de terminal agora rodam localmente. Vale para as conversas novas.'
      }
    },
    fieldDescriptions: {
      'display.personality': 'Estilo de assistente padrão para as conversas novas.',
      'memory.memoryEnabled': 'Guarda memórias duradouras que podem ajudar conversas futuras.'
    },
    sessions: {
      loading: 'Carregando as conversas arquivadas…',
      archivedTitle: 'Conversas arquivadas',
      defaultDirDesc:
        'As conversas novas começam nesta pasta a menos que você escolha outra. Deixe sem definir para usar o seu diretório de usuário.',
      failedLoad: 'Não foi possível carregar as conversas arquivadas'
    },
    localModels: {
      sideloadAlreadyPresent: 'Já está baixado.'
    }
  },
  skills: {
    plugins: {
      agentBlurb:
        'Adiciona ferramentas, hooks e provedores ao agente selecionado. As mudanças valem depois de você reiniciar o Hermes.',
      halfDesktopHint: 'este app, igual para todos os agentes',
      halfAgentIn: (profile: string) => `Agente: ${profile}`,
      defaultProfile: 'Agente padrão',
      installAgentHereNoOrigin:
        'A metade do agente não está instalada para este agente, e este pacote foi copiado à mão (sem entrada de catálogo ou remote git), então não dá para instalá-lo daqui. Copie a pasta dele para o diretório do agente ou reinstale pelo Git.',
      empty: 'Nenhum plugin instalado para este agente.',
      alreadyInstalled: (name: string) => `${name} já está instalado para este agente.`,
      updated: (name: string) => `${name} atualizado para o pin atual do catálogo. Reinicie o Hermes para aplicar.`,
      autoUpdateTip: hours =>
        `Aplica atualizações de plugin automaticamente quando o Hermes verifica (a cada ${hours} h). O código atualizado carrega nas conversas novas.`,
      uninstallConfirmBody: (name: string, profile: string) =>
        `Isto apaga os arquivos do plugin do agente ${profile}. Qualquer metade de desktop que ele trouxesse é removida junto. Reinstale-o pelo catálogo ou pelo Git quando quiser.`,
      uninstalled: (name: string) => `${name} desinstalado. Reinicie o Hermes para descarregá-lo.`,
      settingsForm: {
        secretStoredAs: (env: string) =>
          `Guardado no .env do agente como ${env}, nunca no config.yaml; deixe em branco para manter o valor atual.`
      }
    },
    remotePluginHint:
      'Abra este agente na máquina dele para gerenciar os plugins. A instalação de plugins usa a máquina conectada.',
    openAgentSettings: 'Configurações do agente',
    appliesToNewSessions: name => `${name} vale para as conversas novas.`,
    bulkUpdated: count => `${count} ${count === 1 ? 'item atualizado' : 'itens atualizados'} para as conversas novas.`,
    changesApplyNewSessions: 'As mudanças valem para as conversas novas.',
    openToolLibrary: 'Explorar o catálogo de ferramentas'
  },
  starmap: {
    emptyDesc: 'Conforme o seu agente constrói skills e memórias para o seu trabalho, elas aparecem aqui.'
  },
  gatewayGroupOpen: {
    lookupFailed: 'Não foi possível consultar este grupo na máquina. Tente de novo.'
  },
  commandCenter: {
    sectionEntries: {
      system: {
        detail: 'Status da máquina, logs e diagnósticos'
      },
      sessions: {
        title: 'Painel de conversas',
        detail: 'Buscar, fixar e gerenciar conversas'
      }
    },
    gatewayRunning: 'A mensageria está em execução',
    gatewayStopped: 'A mensageria está parada',
    restartGateway: 'Reiniciar o Hermes',
    gatewayRestartFailed: 'A reinicialização do Hermes falhou.',
    sharedGatewayRestartTitle: 'Reiniciar o Hermes para todos os agentes?',
    sharedGatewayRestartDescription: bots => `Todos os agentes deste dispositivo se reconectam: ${bots}`,
    sharedGatewayRestarted: count => `Hermes reiniciado (${count} ${count === 1 ? 'agente' : 'agentes'})`,
    searchPlaceholder: 'Buscar conversas, visualizações e ações',
    goToSession: 'Ir para a conversa',
    newSessionInProject: project => `Nova conversa em ${project}`,
    sections: {
      sessions: 'Conversas'
    },
    nav: {
      newChat: {
        title: 'Nova conversa',
        detail: 'Começar uma conversa do zero'
      },
      artifacts: {
        title: 'Biblioteca'
      }
    },
    providerSessions: 'Conversas',
    pinSession: 'Fixar conversa',
    unpinSession: 'Desfixar conversa',
    exportSession: 'Exportar conversa',
    deleteSession: 'Excluir conversa',
    noSessions: 'Ainda não há conversas.',
    hermesActiveSessions: (version, count) => `Hermes ${version} · Conversas ativas ${count}`,
    statSessions: 'Conversas',
    maintenance: {
      backupDesc: 'Compactar configuração, memórias, skills e conversas',
      resetUser: 'Redefinir o perfil de usuário'
    }
  },
  messaging: {
    states: {
      gateway_stopped: 'A mensageria está parada'
    },
    hintPendingRestart: 'Reinicie o Hermes pela barra de status para aplicar esta mudança.',
    sharedListenerUrl: 'Disponível em',
    hintGatewayStopped: 'Inicie o Hermes pela barra de status para conectar.',
    gatewayStopped: 'A mensageria está parada',
    restartToApply: 'Esta mudança passa a valer depois que você reiniciar o Hermes.',
    restartToReconnect: 'Novas credenciais passam a valer depois que você reiniciar o Hermes.',
    appliedLive: 'Aplicado sem reiniciar o Hermes.',
    connectingLive: 'Conectando com as novas credenciais.',
    restartNeeded: 'Salvo. Reinicie o Hermes para aplicar as suas configurações de mensageria.',
    relayLink: {
      managedNote: (platform: string) =>
        `O Team Gateway carrega a mensageria nesta implantação, então o Hermes desliga a conexão direta com ${platform} a cada início. Para rodá-la junto com o relay, defina GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS=true no ambiente do serviço Hermes (uma conexão direta impede a instância de escalar a zero e pode entregar mensagens duas vezes).`
    },
    telegramQr: {
      savedRestarting: 'Telegram salvo; reiniciando o Hermes…',
      savedRestartFailed: detail => `Telegram salvo; o Hermes não conseguiu reiniciar${detail}`
    },
    fieldCopy: {
      DISCORD_HOME_CHANNEL: {
        help: 'Canal em que o bot envia mensagens proativas (resultados de rotinas, lembretes).'
      },
      QQBOT_HOME_CHANNEL: {
        help: 'Canal ou grupo padrão para resultados de rotinas.'
      }
    }
  },
  webhooks: {
    disabledBody:
      'Os webhooks funcionam de forma independente dos canais de conversa. Ative-os aqui para aceitar eventos HTTP entrantes; os canais de conversa só são necessários quando uma assinatura entrega para Telegram, Discord, Slack ou outro canal.',
    restarting: 'Reiniciando o Hermes...',
    restartNeeded: 'Os webhooks estão ativados. Reinicie o Hermes para começar a receber eventos.',
    restartGateway: 'Reiniciar o Hermes',
    restartFailed: (detail: string) => `O Hermes não conseguiu reiniciar${detail}`,
    enabledRestarting: 'Webhooks ativados; reiniciando o Hermes...'
  },
  profiles: {
    close: 'Fechar agentes',
    title: 'Agentes',
    count: count => `${count} ${count === 1 ? 'agente' : 'agentes'}`,
    search: 'Buscar agentes...',
    loading: 'Carregando agentes...',
    newProfile: 'Novo agente',
    importProfile: 'Importar agente…',
    exportProfile: 'Exportar agente…',
    imported: 'Agente importado',
    exported: 'Agente exportado',
    failedImport: 'Falha ao importar o agente',
    failedExport: 'Falha ao exportar o agente',
    exportNeedsHost: name =>
      `O navegador não consegue salvar um arquivo de agente. Na máquina que executa o Hermes, execute: hermes profile export ${name}`,
    allProfiles: 'Todos os agentes',
    showAllProfiles: 'Mostrar todos os agentes',
    manageProfiles: 'Gerenciar agentes…',
    connectGateway: 'Gerenciar máquinas…',
    fleet: {
      allOnGateway: 'Todos os agentes nesta máquina',
      gateway: gateway => `Agentes em ${gateway}`,
      localDevice: 'Este dispositivo (backend local — instala o Hermes se faltar, senão abre uma conversa nova)',
      installDeviceDesc:
        'Isto vai instalar o Hermes localmente e depois abrir uma conversa nova neste computador. Nada é instalado até você confirmar.'
    },
    remoteOverride: {
      description: 'As conversas deste agente vão rodar no Hermes remoto que você escolher, em vez deste computador.',
      collisionWarning: (label: string) =>
        `Já existe uma máquina chamada “${label}” nas Configurações. Esta conexão do agente é separada e não a muda.`,
      confirmTitle: 'Conectar este agente a uma máquina remota?',
      savedTitle: 'Agente conectado',
      menuItem: 'Conectar a uma máquina remota…',
      title: profile => `Conectar ${profile} a uma máquina remota`,
      confirmNote: (profile, host) =>
        `As conversas novas de ${profile} vão rodar em ${host}. Aquele computador vai executar comandos e ler arquivos lá, não neste. Conecte-se apenas a uma máquina em que você confia.`,
      authFailedTitle: 'A máquina remota rejeitou o token salvo'
    },
    defaultProfile: 'Agente padrão',
    defaultDescription: 'Usado quando o Hermes abre e para as conversas novas. As conversas existentes ficam com os seus agentes.',
    failedSetDefault: 'Não foi possível definir o agente padrão',
    noProfiles: 'Ainda não há agentes.',
    selectPrompt: 'Selecione um agente para ver os detalhes.',
    refresh: 'Atualizar agentes',
    refreshing: 'Atualizando agentes',
    soulDesc: 'Instruções que guiam o comportamento deste agente.',
    soulMissing:
      'Este agente ainda não tem um SOUL.md. Adicione instruções abaixo e salve para criá-lo. Os presets de personalidade no config.yaml são gerenciados à parte.',
    soulPlaceholder: mode => `Instruções para este agente.\nDeixe em branco para manter o padrão ${mode}.`,
    deleteTitle: 'Excluir agente?',
    createDesc: 'Cada agente tem as próprias instruções, configurações, skills e conversas.',
    cloneFromDesc: 'Copia configurações, skills e instruções do SOUL.md do agente selecionado.',
    cloneFromDefaultDesc: 'Copia configurações, skills e instruções do SOUL.md do seu agente padrão.',
    createAction: 'Criar agente',
    renameTitle: 'Renomear agente',
    renameDescPrefix: 'Renomear atualiza o diretório do agente e quaisquer scripts wrapper em ',
    displayNameDesc: 'Define um nome de exibição mostrado em todo o app. O ID interno continua "default".',
    created: 'Agente criado',
    renamed: 'Agente renomeado',
    deleted: 'Agente excluído',
    failedLoad: 'Falha ao carregar os agentes',
    failedDelete: 'Falha ao excluir o agente',
    failedCreate: 'Falha ao criar o agente',
    failedRename: 'Falha ao renomear o agente',
    status: {
      unread: count => (count === 1 ? '1 conversa não lida' : `${count} conversas não lidas`),
      needsInput: count => (count === 1 ? '1 conversa precisa da sua resposta' : `${count} conversas precisam da sua resposta`),
      working: count => (count === 1 ? '1 conversa em execução' : `${count} conversas em execução`)
    }
  },
  cron: {
    close: 'Fechar rotinas',
    title: 'Rotinas',
    count: count => `${count} ${count === 1 ? 'rotina' : 'rotinas'}`,
    search: 'Buscar rotinas...',
    loading: 'Carregando rotinas...',
    editJob: 'Editar rotina',
    newCron: 'Nova rotina',
    emptyDescNew:
      'Execute um prompt automaticamente nos horários que você escolher e envie os resultados para o destino que preferir.',
    emptyTitleNew: 'Ainda não há rotinas',
    actionsTitle: 'Ações da rotina',
    resume: 'Retomar rotina',
    pause: 'Pausar rotina',
    edit: 'Editar rotina',
    deleteTitle: 'Excluir rotina?',
    deleteDescSuffix: ' permanentemente. Nenhuma execução nova vai começar.',
    resumed: 'Rotina retomada',
    paused: 'Rotina pausada',
    triggered: 'Rotina disparada',
    deleted: 'Rotina excluída',
    created: 'Rotina criada',
    updated: 'Rotina atualizada',
    failedLoad: 'Falha ao carregar as rotinas',
    failedUpdate: 'Falha ao atualizar a rotina',
    failedTrigger: 'Falha ao disparar a rotina',
    failedDelete: 'Falha ao excluir a rotina',
    failedSave: 'Falha ao salvar a rotina',
    editTitle: 'Editar rotina',
    createTitle: 'Nova rotina',
    createDesc:
      'Execute um prompt automaticamente em um horário. Use sintaxe cron ou uma frase natural como "a cada 15 minutos".',
    scriptOnlyEditHint: 'Esta rotina executa um script, não um prompt de IA. ID da rotina:',
    createAction: 'Criar rotina',
    tabs: {
      jobs: 'Rotinas'
    },
    blueprints: {
      dialogDesc: 'Preencha os detalhes e defina quando ela roda.',
      scheduled: 'Rotina criada a partir do blueprint'
    }
  },
  sidebar: {
    filter: {
      profile: 'Agente'
    },
    gatewayGroups: {
      grouping: 'Máquina e agente',
      aliasHint: 'Apenas o nome de exibição; os nomes da máquina e do agente continuam iguais.'
    },
    hidePinnedDetails: 'Ocultar agente e máquina',
    showPinnedDetails: 'Mostrar agente e máquina',
    profileRail: 'Barra de agentes',
    nav: {
      cron: 'Rotinas',
      'new-session': 'Nova conversa',
      artifacts: 'Biblioteca'
    },
    cronJobs: 'Rotinas',
    storageCorrupt: {
      action: 'Feche o Hermes deste agente e depois examine o arquivo sem mudá-lo, ou restaure um snapshot:',
      title: 'O banco de dados de conversas está danificado',
      body: profiles =>
        `O Hermes não consegue ler todo o histórico de conversas de ${profiles}. As conversas que faltam nesta lista não foram apagadas; o arquivo em que ficam está danificado.`
    },
    projects: {
      createdInPreviousContext:
        'Projeto criado na conexão ou no agente anterior. Volte para encontrá-lo; o IDEA.md não foi escrito.',
      showAllSessions: 'Mostrar todas as conversas',
      moveFailed: 'Não foi possível mover a conversa',
      toggle: (label, open) => `${open ? 'Mostrar' : 'Ocultar'} as conversas de ${label}`,
      showAllCount: count => `Mostrar todas as ${count} conversas`
    },
    row: {
      ownedByProfile: profile => `Agente: ${profile}`,
      copyIdFailed: 'Não foi possível copiar o ID da conversa',
      sessionActions: 'Ações da conversa',
      sessionRunning: 'Conversa em execução',
      renameTitle: 'Renomear conversa',
      untitledPlaceholder: 'Conversa sem título',
      deleteTitle: 'Excluir conversa?',
      deleted: 'Conversa excluída'
    },
    searchAria: 'Buscar conversas',
    searchPlaceholder: 'Buscar conversas…',
    noMatch: query => `Nenhuma conversa corresponde a “${query}”.`,
    sessions: 'Conversas',
    groupAriaGrouped: 'Mostrar as conversas como uma lista única',
    groupAriaUngrouped: 'Agrupar conversas por workspace',
    showSessions: 'Mostrar conversas',
    groupTitleGrouped: 'Desagrupar conversas',
    projectEmpty: 'Ainda não há conversas',
    projectLoadFailed: 'Não foi possível carregar as conversas',
    noSessions: 'Ainda não há conversas',
    noFilterMatches: 'Nenhuma conversa corresponde a estes filtros',
    newSessionIn: label => `Nova conversa em ${label}`
  },
  composer: {
    portalPlaceholders: [
      agent => `Pergunte qualquer coisa ao ${agent}`,
      agent => `Dê uma tarefa ao ${agent}`,
      agent => `Crie uma rotina com o ${agent}`
    ],
    voiceEngineChained: 'Fala para texto + voz do agente',
    voiceEngineLive: 'GPT-Live (full-duplex, delega ao agente)',
    voiceEngineGeminiLive: 'Gemini Live (full-duplex, delega ao agente)',
    voiceEngineGrokLive: 'Grok Voice (full-duplex, delega ao agente)',
    voiceEngineElevenLabsLive: 'ElevenLabs Realtime (full-duplex, delega ao agente)',
    commandDescs: {
      '/export': 'Exporta um agente (configurações, skills, tema) para um arquivo compartilhável',
      '/import': 'Importa um arquivo de agente como um agente novo',
      '/goal': 'Define um objetivo permanente em que o agente trabalha ao longo dos turnos até cumpri-lo',
      '/profile': 'Troca o agente ativo',
      '/platform': 'Pausa, retoma ou lista uma conexão de mensageria com falha',
      '/clear': 'iniciar uma nova conversa',
      '/resume': 'Retoma uma conversa salva',
      '/topic': 'Ativa ou inspeciona as conversas por tópico das DMs do Telegram',
      '/title': 'Renomeia a conversa atual',
      '/handoff': 'Transfere esta conversa para uma plataforma de mensageria',
      '/bg': 'Executa um prompt em uma conversa em segundo plano separada',
      '/heartbeat': 'Define um prompt recorrente que reentra nesta conversa quando ela está ociosa',
      '/loop': 'Reexecuta um prompt em intervalos regulares nesta conversa',
      '/status': 'Mostra o status da conversa atual',
      '/model': 'Troca o modelo desta conversa'
    },
    attachUrlDesc: 'O agente vai buscar a página e incluí-la como contexto para este turno.',
    queueLostDiscardTip:
      'O Hermes reiniciou no meio do turno e não consegue terminá-lo. Descarte-o para que os turnos enfileirados atrás dele rodem.',
    newSessionPlaceholders: [
      'O que vamos construir?',
      'Dê uma tarefa ao agente',
      'O que você tem em mente?',
      'Descreva o que você precisa',
      'O que vamos atacar?',
      'Pergunte qualquer coisa',
      'Comece com um objetivo'
    ],
    queueDroppedBody:
      'Esta entrada da fila de segundo plano foi descartada porque a conversa dela não pôde ser retomada após várias tentativas. Nada mais na fila foi afetado.',
    browseAllSessions: 'Ver todas as conversas…',
    sessionControls: 'Controles da conversa'
  },
  statusStack: {
    coding: {
      agentShip: 'Pedir ao agente para abrir o PR'
    },
    control: {
      waitSession: target => `Aguardando a conversa ${target}`,
      loopDeferredNotice: 'Um objetivo ativo controla a conversa neste momento.',
      continuationBusy: 'Objetivo retomado — conversa ocupada; pare a resposta atual primeiro (botão Parar ou Esc) para continuar',
      controlUnavailable: msg => `Controles de conversa indisponíveis: ${msg}`
    }
  },
  install: {
    setupChoiceDesc:
      'Conecte este app a uma máquina que já executa o Hermes, ou instale o Hermes localmente neste computador.',
    setupChoiceDescLocal: 'Instale o Hermes neste computador, ou conecte a uma máquina que já executa o Hermes.',
    remoteSetupDesc: 'Informe a URL da sua máquina. O Hermes Desktop vai detectar se precisa de um token ou de login pelo navegador.',
    remoteUrlTitle: 'URL da máquina',
    remoteUrlDesc: 'Use a URL base do Hermes na máquina, incluindo https:// quando remota.',
    probing: 'Detectando a autenticação da máquina...',
    authNeedsOauth: provider => `Faça login com ${provider} antes de testar esta máquina.`,
    enterUrlFirst: 'Informe primeiro a URL de uma máquina.',
    tokenDesc: 'Cole o token de sessão do arquivo .env do Hermes na máquina remota.',
    incompleteSignInTest: 'Faça login antes de testar esta máquina que usa OAuth.',
    incompleteTokenTest: 'Informe um token de sessão antes de testar esta máquina.',
    connectExistingDesc: 'Use uma máquina remota com token de sessão ou login pelo navegador. Nenhuma instalação local vai começar.',
    remoteUrlPlaceholder: 'https://hermes.example.com'
  },
  onboarding: {
    headerTitle: 'Vamos configurar o seu agente'
  },
  shell: {
    gatewayMenu: {
      gateway: 'Máquina',
      reconnectGateway: 'Reconectar a máquina',
      machineSettings: 'Máquinas',
      restartTitle: 'Reiniciar o Hermes nesta máquina?',
      switchToMachine: 'Mudar para esta máquina',
      restartBody: 'O que estiver em execução nesta máquina para. Ela volta em alguns segundos e se reconecta sozinha.'
    },
    approvalMode: {
      perProfile: 'Por agente',
      perProfileDescription: 'Os modos de aprovação são definidos por agente. Abra um agente para mudar o modo dele.'
    },
    statusbar: {
      gateway: 'Máquina',
      gatewayTitle: 'Máquina',
      cron: 'Rotinas',
      openCron: 'Abrir rotinas',
      toggleSessionTimer: 'Temporizador da conversa',
      cacheHitRateTitle: 'Taxa de acerto do cache de prompts nesta conversa — tokens em cache custam menos, então quanto maior, mais barato'
    }
  },
  rightSidebar: {
    terminalGatewayRemoved: 'Máquina removida',
    terminalGatewayRemovedBody: 'A máquina em que este terminal rodava foi removida, então ele não pode reabrir. Feche esta aba.',
    terminalGatewayNoShellBody: 'Esta máquina não tem acesso a shell, então este terminal não pode reabrir. Feche esta aba.',
    terminalGatewayTooOldBody:
      'O Hermes desta máquina é antigo demais para terminais remotas. Atualize o Hermes lá e depois abra um terminal novo.',
    terminalGatewayUnresolvedBody:
      'O Desktop não conseguiu carregar as máquinas salvas dele, então este terminal ainda não pode abrir. Ele abre assim que elas carregarem.'
  },
  preview: {
    saveScopeChanged: 'Volte para a conexão e o agente originais para salvar este rascunho.',
    web: {
      restarting: 'O agente está reiniciando o servidor...',
      askRestart: 'Pedir ao agente para reiniciar o servidor',
      lookingRestart: taskId => `O agente está procurando um servidor de prévia para reiniciar (${taskId})`,
      restartingMessage: 'O agente está trabalhando em segundo plano. Acompanhe o console de prévia para ver o progresso.',
      blankPageBody: 'Digite um endereço acima para navegar, ou peça ao agente para abrir uma página.',
      finishedRestarting: message => `O agente terminou de reiniciar o servidor de prévia${message ? `: ${message}` : ''}`,
      restartFailedMessage: 'O agente não conseguiu reiniciar o servidor.',
      stillWorking:
        'O agente ainda está trabalhando, mas nenhum resultado de reinício chegou. O comando do servidor pode estar rodando em primeiro plano.'
    }
  },
  interfaceMode: {
    hint: 'Muda o que é mostrado, não o que o agente pode fazer.',
    simple: {
      description: 'Para conversar com o seu agente. Barra lateral e conversa; sem painéis de terminal, arquivos ou diff.'
    }
  },
  assistant: {
    thread: {
      loadingResponse: 'O agente está carregando uma resposta',
      errorLayers: {
        generic: 'O agente não conseguiu terminar esta resposta',
        runtime: 'O agente teve um problema'
      },
      errorLayerBodies: {
        generic: 'Algo deu errado enquanto o agente respondia. Tente de novo, ou copie os detalhes se isso continuar acontecendo.'
      },
      errorCodes: {
        no_reply: {
          body: 'O agente terminou este turno, mas nenhuma resposta chegou a esta janela. Tente de novo para enviá-la outra vez.'
        },
        loop_error: {
          title: 'O agente não conseguiu terminar este passo'
        },
        SESSION_OWNER_BUSY: {
          title: 'O agente está ocupado nesta conversa'
        },
        cron_session_read_only: {
          title: 'Esta conversa pertence a uma rotina',
          body: 'Esta conversa só executa a rotina dela. A sua mensagem não foi executada. Abra uma conversa nova para enviá-la.'
        },
        SESSION_OWNER_UNCONFIRMED: {
          body: 'O Hermes não confirmou a sua mensagem a tempo. Se ela estava na fila, executa quando o turno anterior terminar ou for resolvido. Confira a conversa antes de enviá-la de novo.'
        },
        launch_credentials_unavailable: {
          body: 'Esta conversa começou com uma chave de API que mudou ou foi removida desde então, então a sua mensagem não foi enviada. Uma conversa aberta nunca troca sozinha para outra chave. Abra uma conversa nova para usar a sua chave atual.'
        }
      },
      errorToastTitle: 'O agente não conseguiu terminar a resposta',
      loadingSession: 'Carregando conversa',
      errorStartNewSession: 'Abrir conversa nova'
    },
    approval: {
      access: {
        alwaysDescription: 'A pasta é adicionada ao sandbox deste agente. O Hermes não pergunta de novo por ela em nenhuma conversa.'
      },
      network: {
        alwaysDescription: 'O site é adicionado aos sites permitidos deste agente. O Hermes não pergunta de novo por ele em nenhuma conversa.'
      },
      timedOutSystemLine:
        'A aprovação expirou — o comando não foi executado. Peça ao agente para tentar de novo, ou aumente o limite em Configurações → Segurança → Tempo limite de aprovação.',
      alwaysDescription: pattern =>
        `Isto adiciona o padrão “${pattern}” à sua allowlist permanente (~/.hermes/config.yaml). O agente não pergunta de novo por comandos como este — nesta conversa nem em qualquer outra.`,
      allowSession: 'Permitir nesta conversa'
    },
    themePicker: {
      basicDetail: 'Para conversar com o seu agente.'
    },
    catalogInstall: {
      targetProfile: profile => `Instala para o seu agente ${profile}`
    },
    tool: {
      cronRow: {
        running: 'Configurando uma rotina',
        leftOutUnnamed: 'Deixou uma rotina de fora',
        done: {
          create: name => `Configurou “${name}”`
        },
        unnamed: {
          create: 'Configurou uma rotina',
          update: 'Atualizou uma rotina',
          remove: 'Removeu uma rotina',
          pause: 'Pausou uma rotina',
          resume: 'Retomou uma rotina'
        }
      },
      titles: {
        cronjob: {
          done: 'Rotina',
          pending: 'Configurando rotina',
          pendingAction: 'Configurando'
        },
        session_search_recall: {
          done: 'Buscou no histórico de conversas',
          pending: 'Buscando no histórico de conversas'
        }
      }
    },
    mcpSetup: {
      reloadFailed: 'Servidor salvo, mas o recarregamento das ferramentas MCP falhou — elas carregam na próxima conversa'
    }
  },
  prompts: {
    sudoInstallDesc:
      'O agente precisa da sua senha de sudo para instalar os pacotes da Tela do Agente (TigerVNC + Xfce) na máquina dele. Ela é enviada apenas para essa máquina.',
    secretDesc: 'O agente precisa de uma credencial para continuar.',
    vaultSaveDesc: origin =>
      `O agente chegou a uma página de login em ${origin} e não tem um login para ela. Informe-o uma vez aqui; ele é criptografado nesta máquina e preenchido na página sem o modelo jamais ver a senha.`,
    vaultCodeDesc: site =>
      `${site} está pedindo um código de uso único (mensagem de texto, e-mail ou app autenticador). Informe-o aqui e o agente o digita na página; o modelo nunca o vê.`,
    vaultCodeFootnote:
      'Dica: salve a chave do autenticador com este login em Configurações → Senhas e Logins e o agente digita os códigos por você.',
    sudoDesc:
      'Revise o comando antes de digitar a sua senha de sudo. A sua senha é enviada ao agente que a executa e fica em cache nesta conversa.'
  },
  desktop: {
    profileStatus: current =>
      `Agente: ${current}. Use /profile <nome> ou o seletor de "Nova conversa" para começar uma conversa com outro agente.`,
    unknownProfile: 'Agente desconhecido',
    noProfileNamed: (target, available) => `Nenhum agente chamado "${target}". Disponíveis: ${available}`,
    newChatsProfile: name => `As conversas novas vão usar o agente ${name}.`,
    setProfileFailed: 'Falha ao definir o agente',
    resumeStrandedBody:
      'A conexão com esta conversa falhou e as tentativas automáticas desistiram. Confira se o Hermes está em execução na máquina e tente de novo.',
    poolSlotTimeoutBody:
      'Agentes demais estão em execução ao mesmo tempo para o limite deste computador. Aumente o limite em Configurações → Avançado, ou espere um terminar e tente de novo.',
    sessionUnavailable: 'Conversa indisponível',
    createSessionFailed: 'Não foi possível criar uma conversa nova',
    yoloSystem: active => `YOLO ${active ? 'ativado' : 'desativado'} para esta conversa`,
    resumeStrandedTitle: 'Não foi possível carregar esta conversa',
    sessionBusy: 'Conversa ocupada',
    cwdStagedMessage: 'Reinicie o backend do desktop para aplicar mudanças de cwd a esta conversa ativa.',
    sessionExported: 'Conversa exportada',
    sessionExportFailed: 'Não foi possível exportar a conversa',
    sessionOpenFailed: 'Não foi possível abrir esta conversa',
    sessionReconnectFailed: 'Não foi possível reconectar a esta conversa'
  },
  tips: {
    items: {
      skills: {
        text: 'Skills são pastas de instruções que o agente carrega quando o trabalho pede por elas.'
      },
      messaging: {
        title: 'O seu agente longe da sua mesa'
      },
      artifacts: {
        title: 'Tudo o que o seu agente criou',
        text: 'Imagens, arquivos e links de cada conversa, reunidos na sua biblioteca.'
      },
      cron: {
        text: 'Rotinas executam um prompt de hora em hora, à noite, ou em uma expressão cron.'
      },
      profiles: {
        title: 'Agentes são separados',
        text: 'Cada agente tem as próprias instruções, configurações, memória e conversas.'
      },
      'command-palette': {
        text: 'Conversas, configurações, skills e comandos respondem à paleta.'
      }
    }
  },
  sessionImport: {
    action: 'Importar conversa',
    search: 'Buscar nas conversas carregadas',
    scanError: 'Não foi possível encontrar conversas',
    emptyHelp: 'As conversas de Claude Code e Codex desta máquina vão aparecer aqui.',
    searchHelp: 'Tente outro título ou pasta, ou carregue mais conversas.',
    more: 'Carregar mais conversas',
    chooseHelp: 'Escolha uma conversa para ler o histórico dela antes de trazê-la para o Hermes.'
  },
  titlebar: {
    searchTitle: 'Buscar conversas, visualizações e ações',
    unreadSessions: count => (count === 1 ? '1 conversa não lida' : `${count} conversas não lidas`)
  },
  skillDeepLink: {
    installDescription: 'Esta skill estará disponível em conversas novas. Instale apenas fontes em que você confia.'
  },
  artifacts: {
    search: 'Buscar na biblioteca...',
    refresh: 'Atualizar a biblioteca',
    refreshing: 'Atualizando a biblioteca',
    indexing: 'Indexando as saídas recentes das conversas',
    noArtifactsTitle: 'Ainda não há nada na sua biblioteca',
    noArtifactsDesc: 'As imagens geradas e as saídas de arquivos vão aparecer aqui conforme as conversas as produzem.',
    failedLoad: 'A biblioteca falhou ao carregar',
    colSession: 'Conversa'
  },
  artifactPreview: {
    missingTitle: 'Item indisponível',
    missingBody: 'Este item não está mais na biblioteca.'
  },
  updates: {
    applyStatus: {
      noReturn: 'O backend não voltou a ficar online. A atualização pode não ter terminado — confira a máquina que executa o Hermes.'
    }
  },
  freeTier: {
    busyBody: wait =>
      `O Hermes não conseguiu concluir o seu login porque o serviço da Nous está ocupado. Tente de novo em ${wait}. Enquanto isso, a sua conversa continua aqui.`,
    unreachableBody:
      'O Hermes não conseguiu alcançar o serviço da Nous para concluir o seu login. Confira a sua conexão com a internet e tente de novo. A sua conversa continua aqui.',
    setupFailed: {
      locked: 'Esta conversa não pode continuar sem login. Faça login ou crie uma conta Nous gratuita para seguir.'
    }
  },
  zones: {
    closeRunningBody:
      'Esta conversa ainda está trabalhando (ou esperando a sua resposta). Fechar a aba a esconde — a conversa guarda o progresso dela e pode ser reaberta pela barra lateral.',
    newSessionTab: 'Nova aba de conversa'
  }
}
