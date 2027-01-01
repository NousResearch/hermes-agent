import type { RedesignOverlay } from './types'

export const csRedesign: RedesignOverlay = {
  inbox: {
    emptyDesc:
      'Tato schránka zobrazuje výsledky, které sem posílají rutiny. Nastavení doručování a poslední spuštění rutiny najdete v části Rutiny.',
    newResultsTitle: count => `Nové výsledky rutin: ${count}`
  },
  gatewayAutostart: { changeLater: 'Kdykoli to můžete změnit v Nastavení → Systém → Spouštění.' },
  sharedMetrics: {
    collectedReliability:
      'Zdraví aplikace: pády, rychlost spuštění a odpovědí, aktualizace, připojení ke komunikačním službám, kolik počítačů každého typu připojujete, jak se přihlašují a spouštějí a zda připojení funguje',
    collectedMilestones:
      'Nastavení: které kroky byly dokončeny, připojení poskytovatelů, počet dovedností, pluginů a rutin',
    sending:
      'Pokud sdílíte, Hermes posílá statistiky do Nous jednou denně s náhodným ID tohoto agenta. Kromě jednorázového oznámení o instalaci Hermese se statistiky z doby před zapnutím sdílení nikdy neodesílají. Kdykoli to můžete změnit v Nastavení.',
    sendDesc:
      'Pouze počty, odesílané jednou denně s náhodným ID tohoto agenta. Nikdy vaše zprávy, soubory, cesty ani text chyb.',
    consentBody:
      'Hermes může počítat, jak jej používáte: délka chatu, které modely a nástroje se spouštějí a kdy něco selže. Nikdy nezaznamenává vaše zprávy, soubory, cesty ani text chyb.',
    collectedActivity: 'Chaty: délka, výsledek, typ chyby, aktivní čas za den'
  },
  appTour: {
    capabilities: { text: 'Dovednosti, nástroje a pluginy, které váš agent může používat. Další můžete přidat zde.' },
    messaging: { text: 'Kontaktujte svého agenta z Telegramu, Slacku, Discordu a dalších.' },
    newSession: { text: 'Nový chat má vlastní kontext. Používejte jeden na každý úkol.' }
  },
  firstRun: {
    intro: { greeting: 'Dobrý den, jsem váš agent.' },
    guide: {
      upgradeRequired:
        'Hermes na tomto počítači potřebuje aktualizaci pro nastavení bez chatu. Na tom počítači spusťte hermes update, restartujte Hermese a zkuste to znovu. Vaše chaty zůstávají beze změny.'
    }
  },
  connectors: {
    disclaimer: 'Připojení je volitelné. Autorizujte pouze aplikace, které má agent používat.',
    namedAccount: (app, alias) => `Agent pojmenoval tento účet ${app} jako ${alias}.`,
    unavailable: 'Konektory nejsou pro tento chat dostupné.'
  },
  catalog: {
    toolsets: {
      mostUsedBlurb: 'Sady nástrojů, které tento agent používá nejvíce.',
      essentialsBlurb: 'Nástroje pro každodenní úkoly agenta.',
      themes: {
        recall: { blurb: 'Co si agent pamatuje a jaké dovednosti a historii může prohledávat.' },
        more: { blurb: 'Vše ostatní, co tento agent může zapnout.' }
      }
    },
    installDescription: 'Tato dovednost bude dostupná v nových chatech. Instalujte pouze zdroje, kterým důvěřujete.',
    installHint: 'Před instalací zkontrolujte zdroj. Změny se projeví v nových chatech.'
  },
  connectorsPage: {
    page: { noMatchBody: 'Nic zde neodpovídá. Přidejte vlastní server MCP, aby agent měl více nástrojů.' },
    dialog: {
      disconnectBody:
        'Tím odpojíte účet pro všechny agenty používající stejný účet Nous, nejen pro tohoto agenta. Znovu se můžete připojit kdykoli.',
      appSwitch: name => `Agent může používat ${name}`,
      nousLine: 'Aplikace Nous následují váš účet, ne agenta.',
      rulesSignIn: 'Přihlaste se, abyste změnili, co zde agent smí dělat.'
    },
    accounts: {
      removeBody:
        'Tím odeberete připojený účet všem agentům používajícím stejný účet Nous, nejen tomuto agentovi. Vaše ostatní účty zůstanou připojené.'
    },
    tools: {
      summaryTitle: name => `Co může agent dělat s ${name}`,
      summaryPreviewTitle: name => `Co bude agent moci dělat s ${name}, až se připojíte`,
      goneBody: 'Agent ho už nemůže volat. Řádek zůstane, dokud ho neodeberete, takže nic nezmizí.'
    }
  },
  common: { bots: 'Agenti' },
  boot: {
    steps: { connectingGateway: 'Připojování k počítači', loadingSessions: 'Načítání nedávných chatů' },
    failure: {
      remoteTitle: 'Vyžaduje se přihlášení ke vzdálenému počítači',
      remoteDescription:
        'Relace vzdáleného počítače vypršela. Pro opětovné připojení se přihlaste znovu. Nic zde nesmaže vaše chaty ani nastavení.',
      useLocalGateway: 'Použít místní počítač',
      gatewaySettings: 'Nastavení počítače',
      remoteSignInHint: signInLabel =>
        `Odhlásí uloženou relaci vzdáleného prohlížeče a poté otevře ${signInLabel}. Chcete-li místo toho přepnout na vestavěný backend, použijte tento počítač.`,
      remoteFailureHint:
        'Zkontrolujte adresu URL počítače a přihlášení v Nastavení počítače, nebo přepněte na místní počítač.',
      cloudDownDescription:
        'Cloudový agent spravovaný Nous, ke kterému jste připojeni, vrací chybu serveru. Odtud ho nelze restartovat — zkontrolujte jeho stav, přepněte na místní počítač, nebo si vyžádejte podporu.',
      signedInMessage: 'Opětovné připojování ke vzdálenému počítači…',
      signInToRemoteGateway: 'Přihlásit se ke vzdálenému počítači'
    }
  },
  notifications: {
    errors: {
      gatewayAuthFailed:
        'Tento Hermes už nepřijímá vaše uložené přihlášení. Otevřete Počítače a přihlaste se znovu (nebo vložte nový přístupový token) a poté to zkuste znovu.'
    },
    actions: { openGateways: 'Otevřít Počítače' },
    voice: {
      liveDelegationFailed: 'Nepodařilo se předat požadavek agentovi',
      couldNotStartSession: 'Nepodařilo se spustit hlasový chat',
      liveEnded: 'Živý hlasový chat skončil',
      liveEndedConnectionLost: 'Živý hlasový chat ztratil připojení.',
      liveEndedClosed: 'Živý hlasový chat byl službou ukončen.'
    },
    native: { inputBody: 'Agent čeká na vaši odpověď.', turnDoneTitle: 'Agent dokončil' }
  },
  promptNotices: {
    sessionCommands: {
      busy: command =>
        `chat je zaneprázdněný — agent stále odpovídá. Nejprve zastavte aktuální odpověď (tlačítko Zastavit nebo Ctrl+C v terminálu) a poté spusťte /${command}.`,
      busyCompressing: command => `chat je zaneprázdněný — běží /compress; spusťte /${command}, až skončí.`,
      titleSet: (title, queued) =>
        `Název chatu nastaven: ${title}${queued ? ' (zařazeno do fronty, než chat začne)' : ''}`,
      titleCleared: 'Název chatu vymazán.'
    },
    desktopCommands: {
      configFooter:
        'Nastavení změňte v sekci Nastavení, nebo upravte config.yaml pomocí `hermes config edit` na počítači, kde běží Hermes.',
      historyHermes: 'Agent',
      saveLegacyRefused:
        'Neuloženo: Hermes na tomto počítači nedokáže exportovat redigovanou, pojmenovanou ani ne-JSON kopii. Aktualizujte Hermese, nebo spusťte /save bez možností, čímž na tom počítači zapíšete surový JSON.',
      savedOnHost: path => `Uloženo na počítači, kde běží Hermes: ${path}`,
      exportRemote:
        '/export zabalí agenta z počítače, kde běží Hermes, což není tento počítač. Spusťte `hermes profile export` na onom počítači.',
      importRemote:
        '/import nainstaluje agenta na počítači, kde běží Hermes, což není tento počítač. Spusťte `hermes profile import <archive>` na onom počítači.',
      checkpointsDisabled: 'Kontrolní body nejsou pro tento chat zapnuté (nastavte checkpoints.enabled v config.yaml).',
      backupUsage: 'použití: /backup export [agent] | /backup import — /backup snapshot běží v terminálu'
    }
  },
  sendDiagnostics: {
    privacyNotice:
      'Tím se nahraje diagnostický balíček do interního úložiště Nous (nejde o veřejnou pastebin službu). Obsahuje systémové informace (OS, verze, poskytovatele, které API klíče jsou nastavené — nikdy samotné klíče) a úplné logy agenta, služby Hermes a desktopové aplikace (až 512 kB každý), které pravděpodobně obsahují obsah konverzací, výstupy nástrojů a cesty k souborům. Tajné údaje jsou před nahráním redigovány. Balíček mohou zobrazit pouze zaměstnanci Nous a moderátoři Discordu na seznamu povolených a po 14 dnech se automaticky smaže.'
  },
  keybinds: {
    categories: { profiles: 'Agenti', session: 'Chat' },
    actions: {
      'nav.profiles': 'Otevřít agenty',
      'nav.cron': 'Otevřít rutiny',
      'view.toggleProfileRail': 'Přepnout lištu agentů',
      'profile.default': 'Přepnout na výchozího agenta',
      'profile.switch.1': 'Přepnout na agenta 1',
      'profile.switch.2': 'Přepnout na agenta 2',
      'profile.switch.3': 'Přepnout na agenta 3',
      'profile.switch.4': 'Přepnout na agenta 4',
      'profile.switch.5': 'Přepnout na agenta 5',
      'profile.switch.6': 'Přepnout na agenta 6',
      'profile.switch.7': 'Přepnout na agenta 7',
      'profile.switch.8': 'Přepnout na agenta 8',
      'profile.switch.9': 'Přepnout na agenta 9',
      'profile.switch.10': 'Přepnout na agenta 10',
      'profile.switch.11': 'Přepnout na agenta 11',
      'profile.switch.12': 'Přepnout na agenta 12',
      'profile.switch.13': 'Přepnout na agenta 13',
      'profile.switch.14': 'Přepnout na agenta 14',
      'profile.switch.15': 'Přepnout na agenta 15',
      'profile.switch.16': 'Přepnout na agenta 16',
      'profile.switch.17': 'Přepnout na agenta 17',
      'profile.switch.18': 'Přepnout na agenta 18',
      'profile.next': 'Další agent',
      'profile.prev': 'Předchozí agent',
      'profile.toggleAll': 'Přepnout zobrazení všech agentů',
      'profile.create': 'Vytvořit agenta',
      'agents.new': 'Nový agent (stránka Agenti)',
      'nav.artifacts': 'Otevřít knihovnu',
      'session.new': 'Nový chat',
      'session.newTab': 'Nový chat na nové kartě',
      'session.next': 'Další chat',
      'session.prev': 'Předchozí chat',
      'session.slot.1': 'Přepnout na nedávný chat 1',
      'session.slot.2': 'Přepnout na nedávný chat 2',
      'session.slot.3': 'Přepnout na nedávný chat 3',
      'session.slot.4': 'Přepnout na nedávný chat 4',
      'session.slot.5': 'Přepnout na nedávný chat 5',
      'session.slot.6': 'Přepnout na nedávný chat 6',
      'session.slot.7': 'Přepnout na nedávný chat 7',
      'session.slot.8': 'Přepnout na nedávný chat 8',
      'session.slot.9': 'Přepnout na nedávný chat 9',
      'session.focusSearch': 'Hledat chaty',
      'session.togglePin': 'Připnout / odepnout aktuální chat',
      'session.archive': 'Archivovat aktuální chat',
      'view.toggleSidebar': 'Přepnout postranní panel chatů',
      'view.cycleSidebarGrouping': 'Přepnout seskupení chatů'
    }
  },
  settings: {
    subpages: { gatewayConnection: 'Hlavní počítač' },
    nav: { gateway: 'Počítače', sessions: 'Chaty' },
    plugins: {
      installModal: {
        profileLabel: 'Nainstalovat pro agenta',
        desktopTargetFromPackage: 'Načteno do této aplikace z výše uvedeného balíčku — stejné pro každého agenta'
      }
    },
    backup: {
      pitchPoints: [
        'Vždy zapnuto: vaši agenti pokračují v práci, odpovídají a spouštějí rutiny, i když je tento počítač v režimu spánku nebo vypnutý.',
        'Plynule na mobilní aplikaci: chatujte se stejnými agenty i s celou historií přímo z telefonu.',
        'Stejní agenti všude: desktop, web i mobil komunikují s jedním místem.',
        'Váš počítač zůstane tak, jak je: tohle vaše agenty zkopíruje, nepřesune je pryč.'
      ],
      botNote: agent =>
        `Komunikační boti (Telegram, Discord…) se na ${agent} přesunou vypnutí a rutiny přijdou pozastavené, takže tento počítač dál odpovídá. Přihlášení zůstávají tady: tam se přihlaste znovu.`,
      backupHelp:
        'Jeden soubor se vším: všichni agenti, nastavení, paměť, dovednosti, rutiny, historie chatů a klíče. Uchovejte jej v soukromí.',
      routinesPaused: (count, agent) =>
        `Počet rutin přenesených k agentovi ${agent}: ${count}. U tohoto agenta jsou pozastavené, takže dál běží jen tady. Až budete připraveni, na stránce Rutiny je tady pozastavte a u nového agenta spusťte.`
    },
    vault: {
      otpHint: '„Nastavovací klíč“, který web zobrazí při zapnutí 2FA. Po jeho uložení si agent kódy generuje sám.'
    },
    notifications: {
      kinds: {
        input: { description: 'Agent položil otázku nebo potřebuje heslo či tajný klíč.' },
        inbox: { label: 'Výsledky rutin', description: 'Rutina doběhla a její výsledek je v Doručené poště.' }
      }
    },
    searchPlaceholder: { gateway: 'Připojení k počítači...', sessions: 'Hledat archivované chaty...' },
    appearance: {
      reactionsDesc: 'Emoji reakce ve stylu iMessage — reagujte na zprávy a agent může reagovat na ty vaše.',
      tipsDesc:
        'Občasné tipy z aplikace a od vašeho agenta. Každý tip se zobrazí jednou. Po prvních 30 dnech se automaticky vypnou; můžete je znovu zapnout.',
      toursDesc:
        'Nechte agenta zvýraznit každý krok, když vás provádí aplikací. Po prvních 30 dnech se automaticky vypne; můžete ho znovu zapnout.',
      themeProfileNote: profile => `Uloženo pro ${profile} — každý agent si drží vlastní motiv.`,
      pet: {
        intro:
          'Pořiďte si animovaného maskota petdex, který se vznáší nad aplikací a reaguje na to, co agent dělá — běží, když se vykonávají nástroje, slaví úspěch a trucuje při chybách.'
      },
      sessionDensityTitle: 'Hustota seznamu chatů',
      sessionDensityDesc: 'Zvolte, kolik kontextu se zobrazí pod názvy chatů v postranním panelu.'
    },
    uninstallSection: {
      options: {
        full: {
          description:
            'Odstraní aplikaci, agenta a všechna uživatelská data — konfiguraci, chaty, rutiny, tajné údaje a protokoly.'
        }
      }
    },
    memoryLayers: {
      noProviderDesc:
        'Agent používá jen vestavěnou vrstvu níže. Externího poskytovatele přidáte v Nastavení › Paměť a kontext.',
      builtinDesc:
        'MEMORY.md a USER.md jsou vlastní paměť agenta, oddělená od jakéhokoli externího poskytovatele. Obě se ve výchozím nastavení načítají do chatů; přepínače paměti a uživatelského profilu v Nastavení › Paměť a kontext každou z nich vypnou. Poskytovatel tuto vrstvu doplňuje, nikdy nenahrazuje.',
      selectedDesc: current => `Zatím neaktivní: chaty dál používají ${current}, dokud tuto volbu neuložíte.`,
      providerDesc: name => `${name} přidává ke každému chatu vlastní vybavování nad vestavěnou vrstvu.`
    },
    about: {
      channel: {
        backendTitle: 'Kanál aktualizací počítače',
        heldBody: v =>
          `Toto sestavení je novější než vydání ${v}. Vaše chaty už používají běhové prostředí Hermesu, které ${v} nedokáže otevřít, takže Hermes zůstane na tomto sestavení, dokud nevyjde novější vydání.`
      }
    },
    connections: {
      title: 'Registrované počítače',
      intro:
        'Spravujte toto zařízení a každý počítač s Hermesem, ke kterému se dostane přes vzdálené, SSH nebo Cloud připojení.',
      stagedNote:
        'Každý počítač zůstává připojený. Agenti, chaty, zprávy a rutiny zůstávají u svého počítače a stránka Chaty může zobrazit všechny najednou.',
      launchModeTitle: 'Při spuštění se vrátit do Chatů na naposledy použitém počítači',
      launchModeDesc: 'Když je vypnuto, Chaty se otevřou na hlavním počítači.',
      searchPlaceholder: 'Hledat počítače…',
      noSearchResults: 'Vašemu hledání neodpovídá žádný počítač.',
      addConnection: 'Přidat počítač',
      kindRemote: 'Vzdálený počítač',
      kindRemoteDesc: 'Počítač s běžícím Hermesem dostupný přes HTTP(S) — v LAN, přes Tailscale nebo z internetu.',
      urlTitle: 'Adresa počítače',
      headersTitle: 'Další hlavičky připojení',
      headersDesc:
        'Odesílají se s každým požadavkem HTTP a WebSocket na tento počítač — pro přístupové proxy, jako je Cloudflare Access (CF-Access-Client-Id / CF-Access-Client-Secret). Hodnoty se ukládají šifrovaně. Hlavičky, které spravuje Hermes (Authorization, Cookie, Host…), se ignorují.',
      duplicateUrl: label => `Připojení k této adrese počítače už existuje („${label}“).`
    },
    managedUpdates: {
      intro:
        'Aktualizujte instalace SSH spravované desktopovou aplikací transakčně: běžící chaty doběhnou, vzdálená kopie se aktualizuje a každý agent se obnoví s odpovídajícím potvrzením.',
      progress: 'Dokončují se běžící chaty, aktualizuje se vzdálená instalace a obnovují se agenti…',
      scopesRestored: profiles => `Obnovení agenti: ${profiles}`,
      scopeNotRestored: (profile, error) => `Agent „${profile}“ nebyl obnoven: ${error}`
    },
    gateway: {
      loading: 'Načítání nastavení počítače...',
      unavailableTitle: 'Nastavení počítače není k dispozici',
      webappHostDesc:
        'Webová aplikace běží vždy na počítači, ze kterého ji Hermes poskytuje. Níže vidíte připojení uložená na tomto počítači. Stejný seznam používá i aplikace Hermes Desktop. K ostatním počítačům se připojujete přes tento počítač.',
      webappOauthPaste: {
        description:
          'Pokud karta po přihlášení skončila na adrese, která se nenačetla (tento prohlížeč není na počítači s běžícím Hermesem), vložte tu adresu sem.'
      },
      webAccess: {
        pendingOn: 'Uloženo. Webová aplikace bude dostupná po restartu Hermesu.',
        pendingOff: 'Vypnuto. Webová aplikace zůstane dostupná, dokud se Hermes nerestartuje.',
        unavailableDetail: reason => `Hermes nedokázal spustit webovou aplikaci: ${reason}`,
        restartBusy: 'Uloženo. Běží chat, takže se Hermes nerestartoval. Až skončí, zvolte Restartovat Hermes.',
        restartFailed: 'Uloženo, ale Hermes se nedokázal restartovat. Zvolte Restartovat Hermes a zkuste to znovu.',
        restartFailedBecause: reason => `Hermes se nedokázal restartovat: ${reason}`,
        startTimedOut: 'Hermes nespustil webovou aplikaci do 90 sekund.',
        stopTimedOut: 'Hermes nezastavil webovou aplikaci do 90 sekund.',
        startStages: { restarting: 'Restartuje se Hermes, aby spustil webovou aplikaci.' },
        restartGateway: 'Restartovat Hermes',
        multiAccount: providers =>
          `Přihlášení přes ${providers} může pustit víc než jeden účet. Každý, kdo se přihlásí, jedná jako vy, se stejnými chaty, pamětí, agenty a terminálem. Dopřejte každému jeho vlastního agenta nebo instalaci Hermesu.`
      },
      title: 'Připojení k počítači',
      intro:
        'Ve výchozím nastavení lokálně. Vzdálené použijte, když má tato aplikace provozovat Hermes jinde. Připojte počítač, aby se našli jeho agenti.',
      localTitle: 'Místní počítač',
      localDesc: 'Hermes běžící na tomto počítači.',
      cloudDesc: 'Hostováno pro vás. Nic nemusíte instalovat.',
      remoteDesc: 'Hermes na serveru, který provozujete.',
      sshDesc: 'Připojit se k počítači přes SSH.',
      remoteTitle: 'Vzdálený počítač',
      remoteAuthHint:
        'Hostované počítače používají OAuth nebo uživatelské jméno a heslo; vlastní mohou používat token relace.',
      probing: 'Zjišťuje se, jak se tento počítač ověřuje…',
      authSignedInPassword:
        'Tento počítač používá uživatelské jméno a heslo. Jste přihlášeni; relace se obnovuje automaticky.',
      authSignedInOauth: 'Tento počítač používá OAuth. Jste přihlášeni; relace se obnovuje automaticky.',
      authNeedsPassword:
        'Tento počítač používá uživatelské jméno a heslo. Přihlaste se a autorizujte tuto desktopovou aplikaci.',
      authNeedsOauth: provider =>
        `Tento počítač používá OAuth. Přihlaste se přes ${provider} a autorizujte tuto desktopovou aplikaci.`,
      plainTextConfirmTitle: 'Uložit přístupový token jako prostý text?',
      keychainEncryptionDesc:
        'Ve výchozím nastavení vypnuto. Když je zapnuto, přístupové tokeny a přihlašovací údaje se šifrují pomocí klíčenky systému (Keychain Access, GNOME Keyring nebo Windows DPAPI) — systém může požádat o oprávnění či heslo. Když je vypnuto, ukládají se jako prosté soubory čitelné jen vaším uživatelským účtem.',
      diagnosticsDesc: 'Zobrazit desktop.log ve správci souborů — hodí se, když se Hermes nespustí.',
      incompleteTitle: 'Nastavení vzdáleného počítače není dokončené',
      restartingTitle: 'Připojení k počítači se restartuje',
      savedTitle: 'Nastavení počítače uloženo',
      reachableTitle: 'Vzdálený počítač je dostupný',
      signedOutMessage: 'Relace vzdáleného počítače byla vymazána.',
      failedLoad: 'Nastavení počítače se nepodařilo načíst',
      testFailed: 'Test vzdáleného počítače selhal',
      applyFailed: 'Nastavení počítače se nepodařilo použít',
      saveFailed: 'Nastavení počítače se nepodařilo uložit',
      webappHostTitle: 'Počítač s Hermesem'
    },
    profileScope: { editsProfile: profile => `Změny na této stránce platí pro agenta „${profile}“.` },
    model: {
      tasks: {
        profile_describer: { label: 'Popisovač agenta', hint: 'Automatické popisy agentů' },
        title_generation: { hint: 'Názvy chatů' }
      },
      subagents: {
        routing: {
          modes: {
            profile_routes: {
              label: 'Trasy agentů',
              description: 'Subagenti běží jako jeden z vašich agentů a používají jeho model, dovednosti a klíče.'
            }
          },
          pluginMissing: 'Trasy modelů a Trasy agentů pocházejí z pluginu Advanced Delegation.',
          pluginDisabled: 'Rozšířená delegace je nainstalovaná, ale pro tohoto agenta je vypnutá.',
          blockedDisabled: 'Subagenti se nespustí, dokud pro tohoto agenta nezapnete Rozšířenou delegaci.',
          profileRoutesTitle: 'Agenti, jako které mohou subagenti běžet',
          profileRoutesHint: 'Každý vybraný agent přináší vlastní model, dovednosti, pokyny a klíče.',
          profileEmpty: 'Zatím žádní další agenti. Vytvořte je v liště agentů.',
          profileMissing: name => `${name} (agent už neexistuje)`,
          inactiveProfiles: profile =>
            `Trasy agentů určují, jako který agent každý subagent běží. Subagenti bez výběru běží jako „${profile}“.`,
          inactiveProfilesNoDefault:
            'Trasy agentů určují, jako který agent každý subagent běží. Subagenti bez výběru použijí model hlavního agenta.'
        }
      },
      appliesDesc: 'Platí pro nové chaty. Aktivní chat můžete přepnout výběrem modelu v editoru zprávy.',
      mainAppliedMessage: model => `Nové chaty budou používat ${model}.`
    },
    billing: {
      errors: {
        remoteSpendingReconnect: who =>
          `${who} Chcete-li toto zařízení znovu autorizovat, připojte ho znovu v Nastavení → Počítače.`,
        sessionRevoked: { message: 'Vaše přihlášení bylo odhlášeno. Přihlaste se znovu v Nastavení → Počítače.' },
        transport: { message: 'Požadavek na fakturaci selhal ještě před dosažením Hermes.' }
      }
    },
    toolsets: {
      browserRealProfile: {
        prompt: {
          body: 'Umožněte agentovi prohlížet web se snímkem vašeho profilu prohlížeče, aby weby byly už přihlášené — jak pro agenta, tak na kartě Prohlížeč v aplikaci.'
        },
        description:
          'Zkopíruje přihlášení a cookies z vašeho prohlížeče do spravovaného snímku, se kterým agent prohlíží web, a přihlásí pomocí něj i kartu Prohlížeč v aplikaci. Váš živý profil se nikdy neotevře přímo. Platí pro nové chaty.',
        enabledMessage: 'Nové chaty budou prohlížet web se snímkem vašeho profilu prohlížeče.',
        disabledMessage:
          'Snímek profilu bude smazán a prohlížeč v aplikaci se z něj odhlásí; nové chaty použijí čistý prohlížeč.'
      },
      modelSelectedMessage: model => `${model} platí pro nové chaty.`,
      terminalBackend: {
        selectedMessage: backend => `Terminálové příkazy nyní běží přes ${backend}. Platí pro nové chaty.`,
        needsSetupConfirmDescription: detail =>
          `${detail} Chaty spuštěné po této změně nebudou mít terminálové ani souborové nástroje, dokud nebude nastavení dokončeno.`,
        needsSetupConfirmDescriptionGeneric:
          'Tento backend ještě není nastavený. Chaty spuštěné po této změně nebudou mít terminálové ani souborové nástroje, dokud nebude nastavení dokončeno.',
        switchedToLocal: 'Terminálové příkazy nyní běží místně. Platí pro nové chaty.'
      }
    },
    fieldDescriptions: {
      'display.personality': 'Výchozí styl asistenta pro nové chaty.',
      'memory.memoryEnabled': 'Ukládat trvalé vzpomínky, které mohou pomoci v budoucích chatech.'
    },
    sessions: {
      loading: 'Načítám archivované chaty…',
      archivedTitle: 'Archivované chaty',
      defaultDirDesc:
        'Nové chaty začínají v této složce, pokud si nevyberete jinou. Ponechte ji nenastavenou, chcete-li použít svůj domovský adresář.',
      failedLoad: 'Archivované chaty se nepodařilo načíst'
    },
    localModels: { sideloadAlreadyPresent: 'Už je staženo.' }
  },
  skills: {
    plugins: {
      agentBlurb: 'Přidá vybranému agentovi nástroje, hooky a poskytovatele. Změny se projeví po restartu Hermes.',
      halfDesktopHint: 'tato aplikace, stejně pro každého agenta',
      halfAgentIn: profile => `Agent: ${profile}`,
      defaultProfile: 'Výchozí agent',
      installAgentHereNoOrigin:
        'Část pro agenta není pro tohoto agenta nainstalovaná a tento balíček byl zkopírován ručně (bez položky katalogu či vzdáleného repozitáře Git), proto jej odtud nelze nainstalovat. Zkopírujte jeho složku do adresáře agenta nebo jej přeinstalujte z Gitu.',
      empty: 'Pro tohoto agenta nejsou nainstalované žádné pluginy.',
      alreadyInstalled: name => `${name} už je pro tohoto agenta nainstalovaný.`,
      updated: name => `${name} byl aktualizován na aktuální verzi z katalogu. Použijete ji restartem Hermes.`,
      autoUpdateTip: hours =>
        `Aktualizace pluginů použít automaticky při kontrole Hermes (každých ${hours} h). Aktualizovaný kód se načte v nových chatech.`,
      uninstallConfirmBody: (name, profile) =>
        `Tím se smažou soubory pluginu z agenta ${profile}. Případná desktopová část bude odebrána spolu s ním. Kdykoli ho můžete znovu nainstalovat z katalogu nebo z Gitu.`,
      uninstalled: name => `${name} byl odinstalován. Uvolníte jej restartem Hermes.`,
      settingsForm: {
        secretStoredAs: env =>
          `Uloženo v souboru .env agenta jako ${env}, nikdy v config.yaml; ponechte prázdné pro zachování současné hodnoty.`
      }
    },
    remotePluginHint:
      'Správu pluginů tohoto agenta otevřete na jeho počítači. Instalace pluginů používá připojený počítač.',
    openAgentSettings: 'Nastavení agenta',
    appliesToNewSessions: name => `${name} platí pro nové chaty.`,
    bulkUpdated: count => `Počet položek aktualizovaných pro nové chaty: ${count}.`,
    changesApplyNewSessions: 'Změny platí pro nové chaty.',
    openToolLibrary: 'Procházet katalog nástrojů'
  },
  starmap: { emptyDesc: 'Jak si váš agent vytváří dovednosti a vzpomínky k vaší práci, objeví se tady.' },
  gatewayGroupOpen: { lookupFailed: 'Tuto skupinu se na počítači nepodařilo dohledat. Zkuste to znovu.' },
  commandCenter: {
    sectionEntries: {
      system: { detail: 'Stav počítače, záznamy a diagnostika' },
      sessions: { title: 'Panel chatů', detail: 'Hledat, připínat a spravovat chaty' }
    },
    gatewayRunning: 'Zasílání zpráv běží',
    gatewayStopped: 'Zasílání zpráv je zastaveno',
    restartGateway: 'Restartovat Hermes',
    gatewayRestartFailed: 'Restart Hermes selhal.',
    sharedGatewayRestartTitle: 'Restartovat Hermes pro všechny agenty?',
    sharedGatewayRestartDescription: bots => `Všichni agenti na tomto počítači se znovu připojí: ${bots}`,
    sharedGatewayRestarted: count => `Hermes byl restartován (počet agentů: ${count})`,
    searchPlaceholder: 'Hledat chaty, zobrazení a akce',
    goToSession: 'Přejít na chat',
    newSessionInProject: project => `Nový chat v ${project}`,
    sections: { sessions: 'Chaty' },
    nav: { newChat: { title: 'Nový chat', detail: 'Zahájit nový chat' }, artifacts: { title: 'Knihovna' } },
    providerSessions: 'Chaty',
    pinSession: 'Připnout chat',
    unpinSession: 'Odepnout chat',
    exportSession: 'Exportovat chat',
    deleteSession: 'Smazat chat',
    noSessions: 'Zatím žádné chaty.',
    hermesActiveSessions: (version, count) => `Hermes ${version} · Aktivní chaty ${count}`,
    statSessions: 'Chaty',
    maintenance: {
      backupDesc: 'Zip s konfigurací, vzpomínkami, dovednostmi a chaty',
      resetUser: 'Obnovit uživatelský profil'
    }
  },
  messaging: {
    states: { gateway_stopped: 'Zasílání zpráv je zastaveno' },
    hintPendingRestart: 'Tuto změnu použijete restartem Hermes ve stavovém řádku.',
    sharedListenerUrl: 'K dispozici na',
    hintGatewayStopped: 'Chcete-li se připojit, spusťte Hermes ve stavovém řádku.',
    gatewayStopped: 'Zasílání zpráv je zastaveno',
    restartToApply: 'Tato změna se projeví po restartu Hermes.',
    restartToReconnect: 'Nové přihlašovací údaje se projeví po restartu Hermes.',
    appliedLive: 'Použito bez restartu Hermes.',
    connectingLive: 'Připojuji se s novými přihlašovacími údaji.',
    restartNeeded: 'Uloženo. Nastavení zasílání zpráv použijete restartem Hermes.',
    relayLink: {
      managedNote: platform =>
        `Zasílání zpráv v tomto nasazení zajišťuje Team Gateway, takže Hermes přímé připojení ${platform} vypíná při každém startu. Chcete-li ho spustit vedle relay, nastavte GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS=true v prostředí služby Hermes (přímé připojení brání škálování instance na nulu a může doručovat zprávy dvakrát).`
    },
    telegramQr: {
      savedRestarting: 'Telegram uložen; restartuji Hermes…',
      savedRestartFailed: detail => `Telegram uložen; Hermes se nepodařilo restartovat${detail}`
    },
    fieldCopy: {
      DISCORD_HOME_CHANNEL: { help: 'Kanál, kam bot posílá proaktivní zprávy (výsledky rutin, připomínky).' },
      QQBOT_HOME_CHANNEL: { help: 'Výchozí kanál nebo skupina pro výsledky rutin.' }
    }
  },
  webhooks: {
    disabledBody:
      'Webhooky fungují nezávisle na kanálech pro chaty. Zapněte je zde, chcete-li přijímat příchozí HTTP události; kanály pro chaty jsou potřeba jen tehdy, když předplatné doručuje do Telegramu, Discordu, Slacku nebo jiného kanálu.',
    restarting: 'Restartuji Hermes...',
    restartNeeded: 'Webhooky jsou zapnuté. Chcete-li začít přijímat události, restartujte Hermes.',
    restartGateway: 'Restartovat Hermes',
    restartFailed: detail => `Hermes se nepodařilo restartovat${detail}`,
    enabledRestarting: 'Webhooky zapnuty; restartuji Hermes...'
  },
  profiles: {
    close: 'Zavřít agenty',
    title: 'Agenti',
    count: count => `${count} ${count === 1 ? 'agent' : count >= 2 && count <= 4 ? 'agenti' : 'agentů'}`,
    search: 'Hledat agenty...',
    loading: 'Načítám agenty...',
    newProfile: 'Nový agent',
    importProfile: 'Importovat agenta…',
    exportProfile: 'Exportovat agenta…',
    imported: 'Agent importován',
    exported: 'Agent exportován',
    failedImport: 'Nepodařilo se importovat agenta',
    failedExport: 'Nepodařilo se exportovat agenta',
    exportNeedsHost: name =>
      `Prohlížeč nemůže uložit archiv agenta. Na počítači, kde běží Hermes, spusťte: hermes profile export ${name}`,
    allProfiles: 'Všichni agenti',
    showAllProfiles: 'Zobrazit všechny agenty',
    manageProfiles: 'Spravovat agenty…',
    connectGateway: 'Spravovat počítače…',
    fleet: {
      allOnGateway: 'Všichni agenti na tomto počítači',
      gateway: gateway => `Agenti na počítači ${gateway}`,
      localDevice: 'Toto zařízení (místní backend — nainstaluje Hermes, pokud chybí, jinak otevře nový chat)',
      installDeviceDesc:
        'Tím nainstalujete Hermes lokálně a poté otevřete nový chat na tomto počítači. Nic se nenainstaluje, dokud to nepotvrdíte.'
    },
    remoteOverride: {
      description: 'Chaty tohoto agenta poběží ve vzdáleném Hermes, který vyberete, namísto tohoto počítače.',
      collisionWarning: label =>
        `Počítač s názvem „${label}“ už v Nastavení existuje. Toto připojení agenta je samostatné a nezmění ho.`,
      confirmTitle: 'Připojit tohoto agenta ke vzdálenému počítači?',
      savedTitle: 'Agent připojen',
      menuItem: 'Připojit ke vzdálenému počítači…',
      title: profile => `Připojit agenta ${profile} ke vzdálenému počítači`,
      confirmNote: (profile, host) =>
        `Nové chaty agenta ${profile} poběží na počítači ${host}. Příkazy se budou spouštět a soubory číst tam, ne na tomto počítači. Připojte se jen k počítači, kterému důvěřujete.`,
      authFailedTitle: 'Vzdálený počítač odmítl uložený token'
    },
    defaultProfile: 'Výchozí agent',
    defaultDescription: 'Použije se při otevření Hermesu a pro nové chaty. Stávající chaty zůstávají u svých agentů.',
    failedSetDefault: 'Výchozího agenta se nepodařilo nastavit',
    noProfiles: 'Zatím žádní agenti.',
    selectPrompt: 'Vyberte agenta, jehož podrobnosti chcete zobrazit.',
    refresh: 'Obnovit agenty',
    refreshing: 'Obnovování agentů',
    soulDesc: 'Instrukce, které řídí chování tohoto agenta.',
    soulMissing:
      'Tento agent zatím nemá soubor SOUL.md. Přidejte níže instrukce a uložením soubor vytvoříte. Předvolby osobnosti v souboru config.yaml se spravují zvlášť.',
    soulPlaceholder: mode =>
      `Instrukce pro tohoto agenta.\nPonechte prázdné, pokud chcete zachovat výchozí nastavení ${mode}.`,
    deleteTitle: 'Smazat agenta?',
    createDesc: 'Každý agent má vlastní instrukce, nastavení, dovednosti a chaty.',
    cloneFromDesc: 'Zkopíruje nastavení, dovednosti a instrukce SOUL.md od vybraného agenta.',
    cloneFromDefaultDesc: 'Zkopíruje nastavení, dovednosti a instrukce SOUL.md od výchozího agenta.',
    createAction: 'Vytvořit agenta',
    renameTitle: 'Přejmenovat agenta',
    renameDescPrefix: 'Přejmenování aktualizuje adresář agenta a všechny obalové skripty v ',
    displayNameDesc: 'Nastaví zobrazovaný název zobrazený v celé aplikaci. Interní ID zůstává "default".',
    created: 'Agent vytvořen',
    renamed: 'Agent přejmenován',
    deleted: 'Agent smazán',
    failedLoad: 'Nepodařilo se načíst agenty',
    failedDelete: 'Nepodařilo se smazat agenta',
    failedCreate: 'Nepodařilo se vytvořit agenta',
    failedRename: 'Nepodařilo se přejmenovat agenta',
    status: {
      unread: count =>
        count === 1
          ? '1 nepřečtený chat'
          : count >= 2 && count <= 4
            ? `${count} nepřečtené chaty`
            : `${count} nepřečtených chatů`,
      needsInput: count =>
        count === 1
          ? '1 chat čeká na vaši odpověď'
          : count >= 2 && count <= 4
            ? `${count} chaty čekají na vaši odpověď`
            : `${count} chatů čeká na vaši odpověď`,
      working: count =>
        count === 1 ? '1 chat běží' : count >= 2 && count <= 4 ? `${count} chaty běží` : `${count} chatů běží`
    }
  },
  cron: {
    close: 'Zavřít rutiny',
    title: 'Rutiny',
    count: count => `${count} ${count === 1 ? 'rutina' : count >= 2 && count <= 4 ? 'rutiny' : 'rutin'}`,
    search: 'Hledat rutiny…',
    loading: 'Načítání rutin…',
    editJob: 'Upravit rutinu',
    newCron: 'Nová rutina',
    emptyDescNew: 'Spouštějte zadání automaticky v časech, které zvolíte, a výsledky posílejte na preferované místo.',
    emptyTitleNew: 'Zatím žádné rutiny',
    actionsTitle: 'Akce rutiny',
    resume: 'Obnovit rutinu',
    pause: 'Pozastavit rutinu',
    edit: 'Upravit rutinu',
    deleteTitle: 'Smazat rutinu?',
    deleteDescSuffix: ' natrvalo. Žádné další spuštění nezačne.',
    resumed: 'Rutina obnovena',
    paused: 'Rutina pozastavena',
    triggered: 'Rutina spuštěna',
    deleted: 'Rutina smazána',
    created: 'Rutina vytvořena',
    updated: 'Rutina aktualizována',
    failedLoad: 'Nepodařilo se načíst rutiny',
    failedUpdate: 'Nepodařilo se aktualizovat rutinu',
    failedTrigger: 'Nepodařilo se spustit rutinu',
    failedDelete: 'Nepodařilo se smazat rutinu',
    failedSave: 'Nepodařilo se uložit rutinu',
    editTitle: 'Upravit rutinu',
    createTitle: 'Nová rutina',
    createDesc:
      'Spouštějte zadání automaticky podle plánu. Použijte syntaxi cron nebo přirozený výraz jako „každých 15 minut“.',
    scriptOnlyEditHint: 'Tato rutina spouští skript, nikoli AI zadání. ID rutiny:',
    createAction: 'Vytvořit rutinu',
    tabs: { jobs: 'Rutiny' },
    blueprints: {
      dialogDesc: 'Vyplňte podrobnosti a nastavte, kdy se má spustit.',
      scheduled: 'Rutina vytvořena ze šablony'
    }
  },
  sidebar: {
    filter: { profile: 'Agent' },
    gatewayGroups: {
      grouping: 'Počítač a agent',
      aliasHint: 'Pouze zobrazovaný název; názvy počítače a agenta zůstávají beze změny.'
    },
    hidePinnedDetails: 'Skrýt agenta a počítač',
    showPinnedDetails: 'Zobrazit agenta a počítač',
    profileRail: 'Panel agentů',
    nav: { cron: 'Rutiny', 'new-session': 'Nový chat', artifacts: 'Knihovna' },
    cronJobs: 'Rutiny',
    storageCorrupt: {
      action: 'Ukončete Hermes pro tohoto agenta, poté soubor prohlédněte bez jakékoli změny, nebo obnovte snímek:',
      title: 'Databáze chatů je poškozená',
      body: profiles =>
        `Hermes nedokáže přečíst celou historii chatů agentů ${profiles}. Chaty, které v tomto seznamu chybí, nebyly smazány; soubor, ve kterém jsou uloženy, je poškozený.`
    },
    projects: {
      createdInPreviousContext:
        'Projekt byl vytvořen při předchozím připojení nebo u jiného agenta. Přepněte se zpět, abyste jej našli; soubor IDEA.md nebyl zapsán.',
      showAllSessions: 'Zobrazit všechny chaty',
      moveFailed: 'Chat se nepodařilo přesunout',
      toggle: (label, open) => `${open ? 'Zobrazit' : 'Skrýt'} chaty (${label})`,
      showAllCount: count => `Zobrazit všechny chaty (${count})`
    },
    row: {
      ownedByProfile: profile => `Agent: ${profile}`,
      copyIdFailed: 'ID chatu se nepodařilo zkopírovat',
      sessionActions: 'Akce chatu',
      sessionRunning: 'Chat běží',
      renameTitle: 'Přejmenovat chat',
      untitledPlaceholder: 'Chat bez názvu',
      deleteTitle: 'Smazat chat?',
      deleted: 'Chat smazán',
      pinFailed: 'Chat se nepodařilo připnout',
      unpinFailed: 'Chat se nepodařilo odepnout'
    },
    searchAria: 'Hledat chaty',
    searchPlaceholder: 'Hledat chaty…',
    noMatch: query => `Žádné chaty neodpovídají „${query}“`,
    sessions: 'Chaty',
    groupAriaGrouped: 'Zobrazit chaty jako jeden seznam',
    groupAriaUngrouped: 'Seskupit chaty podle pracovního prostoru',
    showSessions: 'Zobrazit chaty',
    groupTitleGrouped: 'Zrušit seskupení chatů',
    projectEmpty: 'Zatím žádné chaty',
    projectLoadFailed: 'Nepodařilo se načíst chaty',
    noSessions: 'Zatím žádné chaty',
    noFilterMatches: 'Těmto filtrům neodpovídají žádné chaty',
    newSessionIn: label => `Nový chat v ${label}`
  },
  composer: {
    portalPlaceholders: [
      agent => `Zeptejte se ${agent} na cokoli`,
      agent => `Zadejte ${agent} úkol`,
      agent => `Vytvořte rutinu s ${agent}`
    ],
    voiceEngineChained: 'Přepis řeči na text + hlas agenta',
    voiceEngineLive: 'GPT-Live (plný duplex, deleguje na agenta)',
    voiceEngineGeminiLive: 'Gemini Live (plný duplex, deleguje na agenta)',
    voiceEngineGrokLive: 'Grok Voice (plný duplex, deleguje na agenta)',
    voiceEngineElevenLabsLive: 'ElevenLabs Realtime (plný duplex, deleguje na agenta)',
    commandDescs: {
      '/export': 'Exportovat agenta (nastavení, dovednosti, motiv) do sdíleného archivu',
      '/import': 'Importovat archiv agenta jako nového agenta',
      '/goal': 'Nastavit trvalý cíl, na kterém agent pracuje mezi tahy, dokud ho nedosáhne',
      '/profile': 'Přepnout aktivního agenta',
      '/platform': 'Pozastavit, obnovit nebo vypsat selhávající spojení pro zasílání zpráv',
      '/clear': 'začít nový chat',
      '/resume': 'Obnovit uložený chat',
      '/topic': 'Zapnout nebo zkontrolovat témata soukromých chatů Telegramu',
      '/title': 'Přejmenovat aktuální chat',
      '/handoff': 'Předat tento chat platformě pro zasílání zpráv',
      '/bg': 'Spustit výzvu v samostatném chatu na pozadí',
      '/heartbeat': 'Nastavit opakovanou výzvu, která do tohoto chatu znovu vstoupí, když je nečinný',
      '/loop': 'Znovu spouštět výzvu v pravidelném intervalu v tomto chatu',
      '/status': 'Zobrazit aktuální stav chatu',
      '/model': 'Přepnout model pro tento chat'
    },
    attachUrlDesc: 'Agent načte stránku a zahrne ji jako kontext pro tento tah.',
    queueLostDiscardTip:
      'Hermes se restartoval uprostřed tahu a tento nemůže dokončit. Zahoďte ho, aby se spustily tahy ve frontě za ním.',
    newSessionPlaceholders: [
      'Co budujeme?',
      'Zadejte agentovi úkol',
      'Co vás napadá?',
      'Popište, co potřebujete',
      'Do čeho se pustíme?',
      'Zeptejte se na cokoli',
      'Začněte s cílem'
    ],
    queueDroppedBody:
      'Tato položka fronty na pozadí byla zahozena, protože její chat se po opakovaných pokusech nepodařilo obnovit. Nic dalšího ve frontě nebylo ovlivněno.',
    browseAllSessions: 'Procházet všechny chaty…',
    sessionControls: 'Ovládání chatu'
  },
  statusStack: {
    coding: { agentShip: 'Požádat agenta o otevření PR' },
    control: {
      waitSession: target => `Čekání na chat ${target}`,
      loopDeferredNotice: 'Aktuální chat momentálně řídí aktivní cíl.',
      continuationBusy:
        'Cíl obnoven — chat je zaneprázdněný, pro pokračování nejprve zastavte aktuální odpověď (tlačítko Stop nebo Esc)',
      controlUnavailable: msg => `Ovládání chatu je nedostupné: ${msg}`
    }
  },
  install: {
    setupChoiceDesc:
      'Připojte tuto aplikaci ke stroji, na kterém už běží Hermes, nebo nainstalujte Hermes lokálně na tento počítač.',
    setupChoiceDescLocal: 'Nainstalujte Hermes na tento počítač nebo se připojte ke stroji, na kterém už Hermes běží.',
    remoteSetupDesc:
      'Zadejte adresu URL svého stroje. Hermes Desktop zjistí, zda potřebuje token nebo přihlášení v prohlížeči.',
    remoteUrlTitle: 'Adresa URL stroje',
    remoteUrlDesc: 'Použijte základní adresu URL Hermesu na stroji, u vzdáleného připojení včetně https://.',
    probing: 'Zjišťování ověřování stroje...',
    authNeedsOauth: provider => `Před testováním tohoto stroje se přihlaste přes ${provider}.`,
    enterUrlFirst: 'Nejprve zadejte adresu URL stroje.',
    tokenDesc: 'Vložte token relace ze souboru .env Hermesu na vzdáleném stroji.',
    incompleteSignInTest: 'Před testováním tohoto stroje, který používá OAuth, se přihlaste.',
    incompleteTokenTest: 'Před testováním tohoto stroje zadejte token relace.',
    connectExistingDesc:
      'Použijte vzdálený stroj s tokenem relace nebo přihlášením v prohlížeči. Nespustí se žádná místní instalace.',
    remoteUrlPlaceholder: 'https://hermes.example.com'
  },
  onboarding: { headerTitle: 'Nastavme vašeho agenta' },
  shell: {
    gatewayMenu: {
      gateway: 'Počítač',
      reconnectGateway: 'Znovu připojit počítač',
      machineSettings: 'Počítače',
      restartTitle: 'Restartovat Hermes na tomto počítači?',
      switchToMachine: 'Přepnout na tento počítač',
      restartBody: 'Tahy běžící na tomto počítači se zastaví. Za několik sekund se obnoví a sám se znovu připojí.'
    },
    approvalMode: {
      perProfile: 'Podle agenta',
      perProfileDescription: 'Režimy schvalování se nastavují pro jednotlivé agenty. Pro změnu režimu otevřete agenta.'
    },
    statusbar: {
      gateway: 'Počítač',
      gatewayTitle: 'Počítač',
      cron: 'Rutiny',
      openCron: 'Otevřít rutiny',
      toggleSessionTimer: 'Časovač chatu',
      cacheHitRateTitle:
        'Podíl výzev načtených z mezipaměti v tomto chatu — tokeny z mezipaměti stojí méně, takže vyšší hodnota znamená nižší náklady'
    }
  },
  rightSidebar: {
    terminalGatewayRemoved: 'Počítač odebrán',
    terminalGatewayRemovedBody:
      'Počítač, na kterém tento terminál běžel, byl odebrán, takže ho nelze znovu otevřít. Zavřete tuto kartu.',
    terminalGatewayNoShellBody:
      'Tento počítač nemá přístup k shellu, takže tento terminál nelze znovu otevřít. Zavřete tuto kartu.',
    terminalGatewayTooOldBody:
      'Hermes na tomto počítači je pro vzdálené terminály příliš starý. Aktualizujte tam Hermes a pak otevřete nový terminál.',
    terminalGatewayUnresolvedBody:
      'Desktop nedokázal načíst uložené počítače, takže tento terminál zatím nelze otevřít. Otevře se, jakmile se načtou.'
  },
  preview: {
    saveScopeChanged: 'Pro uložení tohoto konceptu se přepněte zpět na původní připojení a agenta.',
    web: {
      restarting: 'Agent restartuje server...',
      askRestart: 'Požádat agenta o restart serveru',
      lookingRestart: taskId => `Agent hledá server náhledu, který by restartoval (${taskId})`,
      restartingMessage: 'Agent pracuje na pozadí. Průběh sledujte v konzoli náhledu.',
      blankPageBody: 'Pro procházení zadejte výše adresu nebo požádejte agenta o otevření stránky.',
      finishedRestarting: message => `Agent dokončil restart serveru náhledu${message ? `: ${message}` : ''}`,
      restartFailedMessage: 'Agent nedokázal restartovat server.',
      stillWorking: 'Agent stále pracuje, ale výsledek restartu zatím nedorazil. Příkaz serveru může běžet na popředí.'
    }
  },
  interfaceMode: {
    hint: 'Mění, co se zobrazuje, ne to, co agent umí.',
    simple: {
      description: 'Pro rozhovor s vaším agentem. Postranní panel a chat; žádné panely terminálu, souborů ani rozdílů.'
    }
  },
  assistant: {
    thread: {
      loadingResponse: 'Agent načítá odpověď',
      errorLayers: { generic: 'Agent nemohl dokončit tuto odpověď', runtime: 'Agent narazil na problém' },
      errorLayerBodies: {
        generic:
          'Při odpovídání agenta se něco pokazilo. Zkuste to znovu, nebo zkopírujte podrobnosti, pokud se to opakuje.'
      },
      errorCodes: {
        no_reply: {
          body: 'Agent dokončil tento tah, ale do tohoto okna nedorazila žádná odpověď. Zkuste to znovu odeslat.'
        },
        loop_error: { title: 'Agent nemohl dokončit tento krok' },
        SESSION_OWNER_BUSY: { title: 'Agent je v tomto chatu zaneprázdněn' },
        cron_session_read_only: {
          title: 'Tento chat patří rutině',
          body: 'Tento chat spouští pouze svou rutinu. Vaše zpráva nebyla spuštěna. Pro její odeslání začněte nový chat.'
        },
        SESSION_OWNER_UNCONFIRMED: {
          body: 'Hermes včas nepotvrdil vaši zprávu. Pokud byla zařazena do fronty, spustí se, jakmile skončí nebo se vyřeší předchozí tah. Před opětovným odesláním zkontrolujte chat.'
        },
        launch_credentials_unavailable: {
          body: 'Tento chat byl spuštěn s klíčem API, který se od té doby změnil nebo byl odebrán, takže vaše zpráva nebyla odeslána. Otevřený chat nikdy sám nepřepne na jiný klíč. Pro použití aktuálního klíče začněte nový chat.'
        }
      },
      errorToastTitle: 'Agent nemohl dokončit odpověď',
      loadingSession: 'Načítání chatu',
      errorStartNewSession: 'Začít nový chat'
    },
    approval: {
      access: {
        alwaysDescription:
          'Složka je přidána do sandboxu tohoto agenta. Hermes se na ni už v žádném chatu nebude znovu ptát.'
      },
      network: {
        alwaysDescription:
          'Web je přidán mezi povolené weby tohoto agenta. Hermes se na něj už v žádném chatu nebude znovu ptát.'
      },
      timedOutSystemLine:
        'Platnost schválení vypršela — příkaz se nespustil. Požádejte agenta, aby to zkusil znovu, nebo zvyšte limit v Nastavení → Zabezpečení → Časový limit schválení.',
      alwaysDescription: pattern =>
        `Tím se vzor „${pattern}“ přidá do vašeho trvalého seznamu povolených (~/.hermes/config.yaml). Agent se už nebude na příkazy tohoto typu ptát — v tomto ani v žádném budoucím chatu.`,
      allowSession: 'Povolit pro tento chat'
    },
    themePicker: { basicDetail: 'Pro rozhovor s vaším agentem.' },
    catalogInstall: { targetProfile: profile => `Nainstaluje se pro vašeho agenta ${profile}` },
    tool: {
      cronRow: {
        running: 'Nastavuje se rutina',
        leftOutUnnamed: 'Rutina vynechána',
        done: { create: name => `Nastavena rutina „${name}“` },
        unnamed: {
          create: 'Nastavit rutinu',
          update: 'Rutina aktualizována',
          remove: 'Rutina odebrána',
          pause: 'Rutina pozastavena',
          resume: 'Rutina obnovena'
        }
      },
      titles: {
        cronjob: { done: 'Rutina', pending: 'Nastavování rutiny', pendingAction: 'Nastavování' },
        session_search_recall: { done: 'Prohledána historie chatu', pending: 'Prohledávání historie chatu' }
      }
    },
    mcpSetup: { reloadFailed: 'Server uložen, ale obnovení nástrojů MCP selhalo — načtou se v dalším chatu' }
  },
  prompts: {
    sudoInstallDesc:
      'Agent potřebuje vaše heslo sudo, aby na svém počítači nainstaloval balíčky Agent Screen (TigerVNC + Xfce). Odešle se pouze na tento počítač.',
    secretDesc: 'Agent potřebuje přihlašovací údaj, aby mohl pokračovat.',
    vaultSaveDesc: origin =>
      `Agent narazil na přihlašovací stránce na ${origin} a nemá k ní přihlášení. Zadejte ho jednou sem; na tomto počítači se zašifruje a do stránky se vyplní, aniž by model heslo kdy viděl.`,
    vaultCodeDesc: site =>
      `${site} žádá jednorázový kód (SMS, e-mail nebo aplikace pro ověřování). Zadejte ho sem a agent ho do stránky vepíše; model ho nikdy neuvidí.`,
    vaultCodeFootnote:
      'Tip: uložte klíč pro ověřovací aplikaci s tímto přihlášením v Nastavení → Hesla a přihlášení a agent bude kódy vyplňovat za vás.',
    sudoDesc:
      'Než zadáte heslo sudo, zkontrolujte příkaz. Vaše heslo se odešle agentovi, který ho spouští, a uloží se pro tento chat.'
  },
  desktop: {
    profileStatus: current =>
      `Agent: ${current}. Použijte /profile <name> nebo výběr „Nový chat“ k zahájení chatu s jiným agentem.`,
    unknownProfile: 'Neznámý agent',
    noProfileNamed: (target, available) => `Žádný agent s názvem „${target}“. Dostupné: ${available}`,
    newChatsProfile: name => `Nové chaty budou používat agenta ${name}.`,
    setProfileFailed: 'Agenta se nepodařilo nastavit',
    resumeStrandedBody:
      'Připojení k tomuto chatu selhalo a automatické pokusy to vzdaly. Zkontrolujte, že na daném počítači běží Hermes, a zkuste to znovu.',
    poolSlotTimeoutBody:
      'Běží příliš mnoho agentů najednou vzhledem k limitu tohoto počítače. Zvyšte limit v Nastavení → Pokročilé, nebo počkejte, až jeden skončí, a zkuste to znovu.',
    sessionUnavailable: 'Chat není dostupný',
    createSessionFailed: 'Nový chat se nepodařilo vytvořit',
    yoloSystem: active => `YOLO ${active ? 'zapnuto' : 'vypnuto'} pro tento chat`,
    resumeStrandedTitle: 'Tento chat se nepodařilo načíst',
    sessionBusy: 'Chat je zaneprázdněn',
    cwdStagedMessage:
      'Restartujte desktopový backend, aby se změny pracovního adresáře projevily v tomto aktivním chatu.',
    sessionExported: 'Chat exportován',
    sessionExportFailed: 'Chat se nepodařilo exportovat',
    sessionOpenFailed: 'Tento chat se nepodařilo otevřít',
    sessionReconnectFailed: 'K tomuto chatu se nepodařilo znovu připojit'
  },
  tips: {
    items: {
      skills: { text: 'Dovednosti jsou složky s pokyny, které agent načte, když to práce vyžaduje.' },
      messaging: { title: 'Váš agent i mimo váš počítač' },
      artifacts: {
        title: 'Vše, co váš agent vytvořil',
        text: 'Obrázky, soubory a odkazy ze všech chatů, shromážděné ve vaší knihovně.'
      },
      cron: { text: 'Rutiny spouštějí prompt každou hodinu, v noci nebo podle výrazu cron.' },
      profiles: { title: 'Agenti jsou oddělení', text: 'Každý agent má vlastní pokyny, nastavení, paměť a chaty.' },
      'command-palette': { text: 'Chaty, nastavení, dovednosti a příkazy se ovládají přes paletu.' }
    }
  },
  sessionImport: {
    action: 'Importovat chat',
    search: 'Hledat v načtených chatech',
    scanError: 'Chaty se nepodařilo najít',
    emptyHelp: 'Zde se zobrazí chaty Claude Code a Codex na tomto počítači.',
    searchHelp: 'Zkuste jiný název nebo složku, případně načtěte další chaty.',
    more: 'Načíst další chaty',
    chooseHelp: 'Vyberte chat a přečtěte si jeho historii, než ho přeneste do Hermesu.'
  },
  titlebar: {
    searchTitle: 'Hledat chaty, zobrazení a akce',
    unreadSessions: count => `Nepřečtené chaty: ${count}`
  },
  skillDeepLink: {
    installDescription: 'Tato dovednost bude dostupná v nových chatech. Instalujte jen zdroje, kterým důvěřujete.'
  },
  artifacts: {
    search: 'Hledat v knihovně…',
    refresh: 'Obnovit knihovnu',
    refreshing: 'Obnovování knihovny',
    indexing: 'Indexování výstupů z nedávných chatů',
    noArtifactsTitle: 'Ve vaší knihovně zatím nic není',
    noArtifactsDesc: 'Vytvořené obrázky a soubory se zde objeví, jak je chaty vytvoří.',
    failedLoad: 'Knihovnu se nepodařilo načíst',
    colSession: 'Chat'
  },
  artifactPreview: { missingTitle: 'Položka není dostupná', missingBody: 'Tato položka už není v knihovně.' },
  updates: {
    applyStatus: {
      noReturn:
        'Backend se znovu nepřipojil. Aktualizace možná nebyla dokončena — zkontrolujte počítač, na kterém Hermes běží.'
    }
  },
  freeTier: {
    busyBody: wait =>
      `Hermes nemohl dokončit vaše přihlášení, protože je služba Nous vytížená. Zkuste to znovu za ${wait}. Váš chat mezitím zůstává na místě.`,
    unreachableBody:
      'Hermes se nemohl kvůli dokončení přihlášení spojit se službou Nous. Zkontrolujte připojení k internetu a zkuste to znovu. Váš chat je stále zde.',
    setupFailed: {
      locked:
        'Tento chat nemůže bez přihlášení pokračovat. Přihlaste se nebo si vytvořte bezplatný účet Nous a pokračujte.'
    }
  },
  zones: {
    closeRunningBody:
      'Tento chat stále pracuje (nebo čeká na váš vstup). Zavřením karty ho skryjete — chat si zachová průběh a lze ho znovu otevřít z postranního panelu.',
    newSessionTab: 'Nová karta chatu'
  }
}
