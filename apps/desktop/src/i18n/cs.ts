import { defineFieldCopy } from '@/app/settings/field-copy'

import { defineLocale, type TranslationOverrides } from './define-locale'

export const csOverrides = {
  simplifiedAgents: {
    title: 'Přepracované rozhraní',
    description: 'Používat novou navigaci, postranní panel a rozvržení chatu. Vypnutím obnovíte klasické rozhraní.',
    chats: 'Chaty',
    agents: 'Agenti',
    settings: 'Nastavení agenta',
    library: 'Knihovna',
    hideChats: 'Skrýt chaty',
    showChats: 'Ukázat chaty',
    hidePanel: 'Skrýt panel',
    showPanel: 'Ukázat panel',
    noChats: 'Zatím žádné chaty',
    chatCount: n => (n === 1 ? '1 chat' : `${n} ${n >= 2 && n <= 4 ? 'chaty' : 'chatů'}`),
    chatCountAtLeast: n => `${n}+ chatů`,
    showAllChats: n => `Zobrazit vše (${n})`,
    showMoreChats: 'Zobrazit více',
    switchBackToClassic: 'Přepnout zpět na klasické',
    showFewerChats: 'Zobrazit méně',
    clearSearchToCollapse: 'Vymazáním hledání chaty sbalíte',
    feedbackTitle: 'Proč přecházíte zpět? (nepovinné)',
    feedbackPlaceholder: 'Vyberte důvod',
    feedbackThanks: 'Díky za zpětnou vazbu.',
    feedbackReasons: {
      missing_chats: 'Nemohu najít své chaty',
      hard_to_navigate: 'Hůř se v tom orientovalo',
      missing_features: 'Chyběla funkce, kterou potřebuji',
      prefer_classic: 'Raději mám klasické rozhraní',
      performance: 'Bylo to pomalé nebo rozbité',
      other: 'Něco jiného'
    }
  },
  externalOpenFailed: {
    title: 'Tento odkaz se nepodařilo otevřít',
    message: 'K otevření této adresy není zaregistrován žádný prohlížeč. Zkopírujte odkaz a otevřete jej ručně.',
    copyUrl: 'Kopírovat odkaz',
    close: 'Zavřít',
    missing: {
      title: 'Soubor nenalezen',
      message: 'Tento soubor neexistuje — mohl být smazán nebo přesunut, případně je na jiném počítači.'
    }
  },
  githubPrLink: {
    stateMerged: 'Sloučeno',
    stateOpen: 'Otevřeno',
    stateDraft: 'Koncept',
    stateClosed: 'Zavřeno',
    branch: 'Větev',
    privateRepo: 'Soukromý repozitář'
  },
  linearIssueLink: {
    stateTriage: 'Třídění',
    stateBacklog: 'Zásobník',
    stateUnstarted: 'K provedení',
    stateStarted: 'Probíhá',
    stateCompleted: 'Hotovo',
    stateCanceled: 'Zrušeno',
    priorityUrgent: 'Urgentní',
    priorityHigh: 'Vysoká',
    priorityMedium: 'Střední',
    priorityLow: 'Nízká',
    priority: 'Priorita',
    assignee: 'Řešitel',
    labels: 'Štítky'
  },
  sharedMetrics: {
    consentTitle: 'Sdílet statistiky používání?',
    dialogTitle: 'Statistiky používání',
    consentBody:
      'Hermes může sledovat, jak dlouho trvají vaše relace, které modely a nástroje používáte a kdy se něco nezdaří. Do statistik nikdy neukládá vaše zprávy, soubory, cesty k souborům ani text chyb.',
    whatIsCollected: 'Co se započítává',
    collectedActivity: 'Relace: délka, výsledek, typ chyby a doba aktivního používání za den',
    collectedModels:
      'Modely, celkové počty tokenů, směrování přes Welcome nebo Portal, opakované pokusy a náhradní řešení. Také co spustilo instalace, které úlohy se přerušily a zda se podařilo doručit statistiky.',
    collectedNames:
      'Funkce: použité vestavěné nástroje, příkazy a části aplikace, změněná nebo vypnutá nastavení. Denní údaje o rozložení: klasické nebo nové rozhraní, uložený styl postranního panelu a hustota zobrazení v rozhraní a v seznamu chatů (včetně výchozích hodnot). Testování funkcí: nové instalace se zapnutým sdílením mohou některé funkce získat později než ostatní. Zaznamenává se, do které ze dvou skupin instalace patří.',
    collectedMilestones: 'Nastavení: dokončené kroky, připojení k poskytovatelům a počty dovedností, pluginů a úloh',
    collectedReliability:
      'Stav aplikace: pády, rychlost spuštění a odpovědí, aktualizace a připojení ke komunikačním službám. U bran také počet připojených bran podle typu, způsob přihlašování a spouštění a úspěšnost připojení.',
    collectedUsage: 'Kvalita práce agenta: neprovedené úpravy, neúspěšná volání nástrojů, zacyklení a náklady na úlohu',
    collectedMachine:
      'Počítač: operační systém, přibližná velikost paměti RAM, typ grafického procesoru, verze Hermesu a používání místních modelů',
    sending:
      'Pokud sdílení zapnete, Hermes jednou denně odešle statistiky týmu Nous s náhodným identifikátorem tohoto profilu. Kromě jednorázové informace o instalaci Hermesu se údaje z doby před vaším souhlasem nikdy neodesílají. Volbu můžete kdykoli změnit v nastavení.',
    readDocs: 'Přečíst úplné podrobnosti',
    share: 'Sdílet s týmem Nous',
    off: 'Ne, děkuji',
    saveFailed: 'Vaši volbu se nepodařilo uložit',
    sendLabel: 'Sdílet statistiky používání s týmem Nous',
    sendDesc:
      'Jednou denně se s náhodným identifikátorem tohoto profilu odešlou jen souhrnné počty. Nikdy vaše zprávy, soubory, cesty k souborům ani text chyb.',
    unavailable: 'Chcete-li toto nastavení změnit, aktualizujte backend Hermes.',
    stripBody: 'Jen souhrnné počty. Nikdy vaše zprávy ani soubory.',
    stripReaskBody:
      'Ptáme se znovu, protože starší verze mohla uložit volbu „Ne, děkuji“ ještě před zobrazením této otázky.',
    stripChoices: { share: 'Sdílet s týmem Nous', off: 'Ne, děkuji' },
    stripDetails: 'Podrobnosti'
  },
  sandbox: {
    starting: 'Spouštění sandboxu…',
    stopping: 'Zastavování sandboxu…',
    restarting: 'Restartování sandboxu…'
  },
  gatewayAutostart: {
    sectionTitle: 'Spouštění',
    title: 'Spouštět Hermes na pozadí při přihlášení',
    tooltip:
      'Rutiny a připojení telefonu fungují bez otevření aplikace. Pokud je to vypnuté, otevřete po přihlášení Hermes, abyste je mohli používat.',
    changeLater: 'Kdykoli to můžete změnit v Nastavení → Gateway.',
    infoLabel: 'O běhu Hermesu na pozadí',
    status: {
      updating: 'Aktualizace…',
      activeLaunchd: 'Aktivní · macOS LaunchAgent',
      activeSystemd: 'Aktivní · uživatelská služba systemd',
      activeWindows: 'Aktivní · spouštění při přihlášení ve Windows',
      activeGeneric: 'Aktivní · služba po přihlášení nainstalována'
    },
    applyFailed: 'Běh na pozadí se nepodařilo zapnout. Později to můžete změnit v Nastavení.',
    loadFailed: 'Nepodařilo se načíst nastavení běhu na pozadí',
    saveFailed: 'Nepodařilo se změnit nastavení běhu na pozadí',
    unavailable: {
      managed: 'Toto spravuje konfigurace vašeho systému, takže to Hermes zde nemůže změnit.',
      aliasUnavailable:
        'V Nastavení Windows > Aplikace > Rozšířená nastavení aplikací > Aliasy spouštění aplikací zapněte alias spouštění aplikace Hermes a zkuste to znovu.',
      container: 'Není k dispozici, když Hermes běží v kontejneru.',
      unsupported: 'Tento počítač nedokáže spouštět Hermes na pozadí při přihlášení.'
    }
  },
  appTour: {
    sessions: {
      title: 'Vaše chaty',
      text: 'Tady bydlí každá konverzace. Můžete je hledat, připínat nebo znovu otevírat.'
    },
    composer: {
      title: 'Pište sem',
      text: 'Napište, co chcete udělat. Znakem @ přidáte soubor.'
    },
    newSession: {
      title: 'Začít nově',
      text: 'Nová relace má vlastní kontext. Používejte jednu na jeden úkol.'
    },
    model: { title: 'Výběr modelu', text: 'Určuje, který model vám odpovídá.' },
    modelLocal: 'Tento počítač zvládne jeden i lokálně: Nastavení > Poskytovatelé > Lokální modely.',
    capabilities: {
      title: 'Možnosti',
      text: 'Dovednosti, nástroje a pluginy, které Hermes může použít. Další přidáte tady.'
    },
    messaging: {
      title: 'Zprávy',
      text: 'Ozvěte se Hermesu z Telegramu, Slacku, Discordu a dalších.'
    },
    rightPane: {
      title: 'Pracovní panel',
      text: 'Vpravo otevírá soubory, terminál, kontrolu změn a prohlížeč v aplikaci.'
    }
  },
  inbox: {
    title: 'Doručené',
    unreadCount: count =>
      `${count} ${count === 1 ? 'nepřečtená' : count >= 2 && count <= 4 ? 'nepřečtené' : 'nepřečtených'}`,
    loading: 'Načítání schránky…',
    loadFailed: 'Schránku nelze načíst',
    emptyTitle: 'Zatím žádné výsledky',
    emptyDesc:
      'Tato schránka zobrazuje výsledky, které sem posílají naplánované úlohy. Nastavení doručování a poslední spuštění úlohy najdete v části Naplánované úlohy.',
    running: 'Běží',
    unread: 'Nepřečtené',
    noPreview: 'Dokončeno bez odpovědi.',
    refresh: 'Obnovit',
    refreshing: 'Obnovování…',
    markReadFailed: 'Výsledek nelze označit jako přečtený',
    newResultsTitle: count =>
      `${count} ${count === 1 ? 'nový výsledek' : count >= 2 && count <= 4 ? 'nové výsledky' : 'nových výsledků'} naplánovaných úloh`,
    newResultsBody: 'Otevřete schránku a přečtěte si je.'
  },
  firstRun: {
    guide: {
      title: 'Nastavte si svého agenta',
      resume: 'Pokračovat v nastavení',
      upgradeRequired:
        'Hermes na tomto počítači potřebuje aktualizaci pro nastavení bez relace. Na tomto počítači spusťte hermes update, restartujte Hermes a zkuste to znovu. Vaše chaty zůstávají beze změny.',
      intro: 'Pár volitelných předvoleb a pak pokračujete do běžného chatu. Nastavení nikdy nevytváří konverzaci.',
      appearance: 'Vzhled',
      model: 'Vybrat model',
      ready: 'Váš model je připraven.',
      providerNeeded: 'Než odešlete zprávu, připojte poskytovatele nebo použijte bezplatný model.',
      freeModel: 'Použít bezplatný model',
      freeUnavailable: 'Bezplatný model tu není dostupný. Připojte poskytovatele nebo si ho vyberte později.',
      providers: 'Připojit poskytovatele',
      finish: 'Dokončit nastavení',
      skip: 'Přeskočit nastavení',
      back: 'Zpět',
      check: 'Zkontrolovat připravenost',
      checking: 'Kontrola…',
      privacy: 'Sdílení metrik používání je volitelné.'
    },
    beats: {
      name: 'Jméno',
      theme: 'Barva zvýraznění',
      layout: 'Rozvržení',
      connectors: 'Aplikace',
      plugins: 'Pluginy',
      tour: 'Prohlídka',
      build: 'První úkol'
    },
    namePlaceholder: 'Vaše jméno',
    useName: name => `Použít „${name}“`,
    install: 'Nainstalovat',
    installed: 'Nainstalováno',
    loading: 'Načítání…',
    noPlugins: 'Teď není co zobrazit — žádné pluginy.',
    noneChosen: 'Nic',
    noAnswer: 'Bez odpovědi',
    answerRefused: 'Odpověď nebyla přijata',
    tours: {
      quick: 'Krátká prohlídka',
      full: 'Ukaž mi všechno',
      skip: 'Přeskočit a jít tvořit'
    },
    skippedAll: 'Nastavení přeskočeno',
    skip: 'Přeskočit nastavení',
    skipTip: 'Ukončí průvodce nastavením a otevře novou konverzaci.',
    skipFailed: 'Nastavení se nepodařilo přeskočit',
    slashOffTitle: 'Během nastavení jsou lomítkové příkazy vypnuté',
    slashOffBody: 'Po dokončení nastavení budou fungovat jako obvykle.',
    localModel: {
      title: 'Tento počítač zvládne spustit model lokálně',
      text: (model, size) =>
        `${model} (${size}) odpovídá vašemu hardwaru. Běží zdarma a vaše konverzace zůstávají v tomto počítači.`,
      setUp: 'Nastavit',
      notNow: 'Teď ne'
    },
    intro: {
      greeting: 'Ahoj, jsem Hermes.',
      plan: 'Nejdřív vám všechno nastavíme. Pak spolu něco pěkného vytvoříme.'
    },
    rerun: {
      title: 'Spustit úvodní nastavení znovu',
      description: 'Otevře novou konverzaci s nastavením, která vás provede prvními kroky s aktuálním modelem.',
      action: 'Spustit znovu',
      failed: 'Úvodní nastavení se nepodařilo spustit'
    }
  },
  intro: { stock: {}, custom: () => [] },
  connectors: {
    title: 'Připojte své aplikace',
    connect: 'Připojit',
    skip: 'Teď ne',
    skipRemaining: 'Přeskočit zbývající',
    cancel: 'Přestat čekat',
    retry: 'Zkusit znovu',
    grant: 'Znovu připojit',
    connected: 'Připojeno',
    checking: 'Kontrolují se vaše aplikace…',
    notConnected: 'Nepřipojeno',
    skipped: 'Přeskočeno',
    disabled: 'Nedostupné',
    failed: 'Připojení se nezdařilo',
    needsAuth: 'Platnost přístupu vypršela',
    opening: 'Otevírá se přihlášení…',
    waiting: 'Čeká se na prohlížeč…',
    timeout: 'Stále se čeká na autorizaci.',
    refresh: 'Obnovit stav',
    connectError: 'Autorizaci se nepodařilo zahájit. Zkuste to znovu.',
    connectErrorFor: app => `Autorizaci aplikace ${app} se nepodařilo zahájit.`,
    unavailable: 'Konektory nejsou pro tuto relaci dostupné.',
    ownerMissing: 'Chcete-li spravovat připojení, otevřete tuto konverzaci znovu.',
    search: 'Najít aplikaci',
    empty: 'Žádné odpovídající aplikace',
    disclaimer: 'Připojení je volitelné. Autorizujte pouze aplikace, které má Hermes používat.',
    execution: 'Nástroje konektorů',
    setup: server => `Nastavit ${server}`,
    openInBrowser: 'Otevřít v prohlížeči',
    setupCancel: 'Zrušit',
    authorizedToolsUnavailable: 'Autorizováno. Nástroje nejsou dostupné.',
    required: 'Požadované',
    namedAccount: (app, alias) => `Hermes pojmenoval tento účet ${app} jako ${alias}.`,
    renameAccount: 'Přejmenovat',
    directory: {
      suggested: 'Doporučené',
      allApps: 'Všechny aplikace',
      receiptConnected: apps => `Připojeno: ${apps}`,
      receiptNone: 'Nepřipojily se žádné nové aplikace',
      receiptTimedOut: 'Zavřeno po 10 minutách',
      finishInBrowser: 'Dokončete v prohlížeči',
      signInFailed: 'Připojení se nezdařilo. Kliknutím zkuste znovu'
    }
  },
  catalog: {
    add: 'Přidat',
    added: 'Přidáno',
    discover: 'Objevovat',
    featured: 'Doporučené',
    explorePlugins: 'Prozkoumat pluginy',
    exploreSkills: 'Prozkoumat dovednosti',
    mostStarred: 'Nejvíce hvězd',
    newest: 'Nejnovější',
    recentlyUpdated: 'Nedávno aktualizované',
    mostUsed: 'Nejpoužívanější',
    relevance: 'Relevantnost',
    updateAvailable: 'Aktualizace',
    updatesAvailable: count => `Aktualizace · ${count}`,
    alphabetical: 'Název',
    sortBy: 'Řadit podle',
    seeAll: 'Zobrazit vše',
    related: 'Podobné',
    tags: 'Štítky',
    screenshots: 'Snímky obrazovky',
    listView: 'Seznam',
    cardView: 'Zobrazení karet',
    installTitle: name => `Nainstalovat „${name}“?`,
    installDescription: 'Tato dovednost bude dostupná v nových relacích. Instalujte jen zdroje, kterým důvěřujete.',
    installTo: 'Nainstalovat do',
    thisComputer: 'Tento počítač',
    installing: 'Instaluje se…',
    installComplete: name => `„${name}“ je nainstalováno`,
    destinationChanged: 'Cíl se změnil. Zavřete tento dialog a otevřete odkaz k instalaci znovu.',
    install: 'Nainstalovat',
    installed: 'Nainstalováno',
    searchSkills: 'Hledat dovednosti',
    searchCategories: 'Hledat v kategoriích',
    noCategoryMatches: query => `Žádné kategorie neodpovídají „${query}“.`,
    clearSearch: 'Vymazat hledání',
    showAllCategories: count => `Zobrazit všech ${count}`,
    searchPlugins: 'Hledat pluginy',
    allSources: 'Všechny zdroje',
    allCategories: 'Všechny kategorie',
    about: 'O katalogu',
    author: 'Autor',
    source: 'Zdroj',
    category: 'Kategorie',
    version: 'Verze',
    platforms: 'Platformy',
    requires: 'Vyžaduje',
    tools: 'Nástroje',
    hooks: 'Hooky',
    middleware: 'Middleware',
    commands: 'Příkazy',
    license: 'Licence',
    addedDate: 'Přidáno',
    updatedDate: 'Aktualizováno',
    repository: 'Repozitář',
    documentation: 'Dokumentace',
    noResults: 'Žádné výsledky',
    tryAnother: 'Zkuste jiné hledání, nebo zrušte filtry.',
    clearFilters: 'Zrušit filtry',
    filters: 'Filtry',
    filtersActive: count => `Aktivní filtry: ${count}`,
    sortedBy: label => `Řazení: ${label}`,
    updatesFilter: count => `Aktualizace ${count}`,
    updateAllCount: count => `Aktualizovat vše (${count})`,
    loadFailed: 'Katalog se nepodařilo načíst',
    retry: 'Zkusit znovu',
    more: 'Zobrazit více',
    pinned: 'Ověřený commit',
    snapshotHint: 'Z katalogu Hermes. Procházením se zdrojové repozitáře nekontaktují.',
    installHint: 'Než něco nainstalujete, projděte si zdroj. Změny se projeví v nových relacích.',
    results: count =>
      `${count.toLocaleString()} ${count === 1 ? 'výsledek' : count >= 2 && count <= 4 ? 'výsledky' : 'výsledků'}`,
    back: 'Zpět na výsledky',
    tier: 'Úroveň',
    previousSlide: 'Předchozí doporučený',
    nextSlide: 'Další doporučený',
    slideOf: (index, count) => `${index} z ${count}`,
    tierLabels: {
      official: 'Oficiální',
      verified: 'Ověřeno',
      community: 'Komunita'
    },
    tiers: {
      official: {
        title: 'Oficiální pluginy',
        blurb: 'Vytváří a udržuje Nous Research.'
      },
      verified: {
        title: 'Ověřené pluginy',
        blurb: 'Od společnosti, která integraci vytváří; ověřeno Nous.'
      }
    },
    moreToExplore: 'Další k objevování',
    moreToExploreBlurb: 'Menší kouty katalogu na jednom místě.',
    skillsFor: category => `Dovednosti pro ${category.toLowerCase()}.`,
    discoverKind: kind => `Objevte ${kind}`,
    developer: {
      heading: 'Vývojářský režim',
      title: 'Tvořte pro Hermes',
      pitch: 'Vytvořili jste nástroj, konektor, plugin nebo mod?',
      pitchFollowUp: 'Chcete, ale nevíte jak?',
      submit: 'Odeslat mod',
      docs: 'Dokumentace pro vývojáře'
    },
    provider: {
      review: action => `Zkontrolovat: ${action}`,
      confirm: action => `Potvrdit: ${action}`,
      actions: {
        install: 'nainstalovat',
        update: 'aktualizovat',
        uninstall: 'odinstalovat'
      },
      managed:
        'Nainstalováno z tohoto zdroje. Aktualizace a odebrání se nejprve zkontrolují; o tom, jak se zachází s místními úpravami, rozhoduje zdroj.',
      loading: 'Načítání zdroje…',
      empty: 'Tento zdroj nemá žádné odpovídající dovednosti.',
      signIn: 'Pro procházení tohoto zdroje se přihlaste prostřednictvím pluginu, který jej poskytuje.',
      unavailable: 'Tento zdroj není k dispozici. Vaše místní dovednosti zůstaly beze změny.',
      incomplete: 'Kontrola je neúplná nebo zásady poskytovatele neumožňují potvrzení.',
      changed: 'Tato kontrola už není aktuální. Zavřete ji a požádejte o novou kontrolu.',
      unknown: 'Výsledek zatím není známý. Před zahájením další akce obnovte původní potvrzení.',
      recover: 'Obnovit původní operaci',
      setup: 'Pouze návod k nastavení. Potvrzením se tyto pokyny nespustí.',
      more: source2 => `Načíst další ${source2}`,
      scanVerdict: 'Verdikt skenu',
      verdicts: {
        safe: 'bezpečné',
        caution: 'opatrné',
        dangerous: 'nebezpečné',
        unknown: 'neznámé'
      },
      preview: 'Náhled dovednosti',
      status: {
        not_installed: 'Není nainstalováno',
        installed: 'Nainstalováno',
        removed: 'Odstraněno mimo tento zdroj',
        unmanaged_local: 'Nespravovaná místní kopie',
        pending: 'Operace čeká na vyřízení',
        unavailable: 'Zdroj není k dispozici',
        unknown: 'Výsledek neznámý',
        completed: 'Dokončeno',
        failed: 'Operace odmítnuta'
      }
    },
    toolsets: {
      mostUsed: 'Nejpoužívanější',
      mostUsedBlurb: 'Sady nástrojů, po kterých Hermes na tomto profilu sahá nejčastěji.',
      essentials: 'Základy',
      essentialsBlurb: 'Na čem běží většina práce v Hermesu.',
      toolCount: count => `${count} ${count === 1 ? 'nástroj' : count >= 2 && count <= 4 ? 'nástroje' : 'nástrojů'}`,
      callCount: (count, calls) => `${count} volání`,
      themes: {
        work: {
          label: 'Procházet, pracovat a automatizovat',
          blurb: 'Ovládejte prohlížeč a desktop, upravujte soubory, spouštějte kód a plánujte práci.'
        },
        create: {
          label: 'Vidět, slyšet a tvořit',
          blurb: 'Prohlížejte obrázky a video, přepisujte hlas a vytvářejte média.'
        },
        recall: {
          label: 'Paměť a znalosti',
          blurb: 'Co si Hermes pamatuje, a dovednosti i historii, ve kterých umí hledat.'
        },
        connect: {
          label: 'Propojit a oslovit',
          blurb: 'Účty, další agenti, chytrá domácnost a hledání nad rámec webu.'
        },
        more: {
          label: 'Další nástroje',
          blurb: 'Všechno ostatní, co tento profil může zapnout.'
        }
      }
    }
  },
  connectorsPage: {
    title: 'Konektory',
    searchPlaceholder: count => `Hledat v aplikacích (${count})`,
    filterCategory: 'Kategorie',
    categoryAll: 'Všechny kategorie',
    uncategorised: 'Bez kategorie',
    residencyLocal: 'Na tomto zařízení',
    segment: {
      all: 'Vše',
      available: 'Dostupné',
      connected: 'Připojené',
      off: 'Vypnuté'
    },
    group: {
      connected: 'Připojené',
      connectedNote: 'Nefunkční připojení jako první.',
      available: 'Dostupné',
      off: 'Vypnuté',
      offNote: 'Přihlášení zůstávají zachována.'
    },
    card: {
      kindManaged: 'Spravované',
      kindCustom: 'MCP · Vlastní',
      kindPlugin: plugin => `MCP · Plugin ${plugin}`,
      inCatalog: 'V katalogu Hermes',
      open: name => `Otevřít ${name}`,
      turnServerOn: name => `Zapnout ${name}`,
      turnServerOff: name => `Vypnout ${name}`,
      state: {
        accessExpired: 'Platnost přístupu vypršela',
        available: 'Dostupné',
        connected: 'Připojeno',
        connecting: 'Připojování',
        connectionUnknown: 'Neznámý stav',
        couldNotConnect: 'Připojení se nezdařilo',
        offByYourOrganisation: 'Vypnuto vaší organizací',
        offForYou: 'Vypnuto pro vás',
        serverConnecting: 'Připojování…',
        serverError: 'Chyba',
        serverNeedsAuth: 'Potřebuje ověření',
        serverOff: 'Vypnuto',
        serverOn: 'Zapnuto',
        serverOnUnused: 'Zapnuto, nepoužíváno'
      },
      fact: {
        tools: count => `${count} ${count === 1 ? 'nástroj' : count >= 2 && count <= 4 ? 'nástroje' : 'nástrojů'}`,
        toolsOff: count =>
          `vypnuto: ${count} ${count === 1 ? 'nástroj' : count >= 2 && count <= 4 ? 'nástroje' : 'nástrojů'}`,
        toolsOn: count =>
          `zapnuto: ${count} ${count === 1 ? 'nástroj' : count >= 2 && count <= 4 ? 'nástroje' : 'nástrojů'}`,
        toolsSomeOn: (total, on) => `Nástrojů: ${total}, zapnuto: ${on}`
      },
      verb: {
        authenticate: 'Ověřit',
        connect: 'Připojit',
        openLogs: 'Otevřít protokoly',
        reconnect: 'Znovu připojit',
        stopWaiting: 'Přestat čekat',
        tryAgain: 'Zkusit znovu',
        turnBackOn: 'Znovu zapnout'
      },
      reason: {
        finishSignIn: 'Dokončete přihlášení v prohlížeči.',
        reconnect: 'Aby aplikace fungovala, připojte ji znovu.',
        serverError: 'Hermes se k tomuto serveru nedokázal připojit.',
        serverNeedsAuth: 'Přihlaste se, aby mohl server odpovídat.'
      }
    },
    page: {
      loading: 'Načítá se katalog a servery v tomto počítači',
      emptyTitle: 'Zatím zde nejsou žádné aplikace. Začněte přidáním serveru v tomto počítači.',
      noMatchTitle: 'Žádné odpovídající aplikace',
      noMatchBody: 'Nic zde neodpovídá. Přidáte vlastní server MCP jeho zadáním do Hermesu.',
      clearSearch: 'Vymazat hledání',
      hostedFailedTitle: 'Hostované aplikace nejsou dostupné.',
      hostedFailedBody: 'Servery v tomto počítači tím nejsou ovlivněny a stále běží. Nic nebylo vypnuto.',
      retry: 'Zkusit znovu',
      matchesElsewhere: count =>
        `V jiných skupinách odpovídá ještě ${count} ${count === 1 ? 'nástroj' : count >= 2 && count <= 4 ? 'nástroje' : 'nástrojů'}.`,
      showAllMatches: 'Zobrazit všechny shody',
      segmentNoMatch: segment => `V části ${segment} není žádná shoda, proto se zobrazují všechny výsledky.`,
      freeTierNote: 'Dokud se nepřihlásíte, připojení zůstávají v tomto počítači.',
      signInLine: 'Chcete-li používat spravované aplikace, přihlaste se k Nous.',
      signIn: 'Přihlásit se',
      managedUnavailable: 'Spravované aplikace zatím nejsou pro tento účet dostupné.',
      writeFailed: 'Změnu se nepodařilo uložit.',
      refreshFailed: 'Seznam nástrojů se nepodařilo obnovit.',
      disconnectNoAccount: 'Hermes zde nemá účet k odpojení. Obnovte stránku a zkuste to znovu.',
      disconnectRefused: 'Nous nyní nemohl toto přihlášení odebrat. Vypněte aplikaci přepínačem nebo to zkuste později.'
    },
    add: {
      action: 'Přidat vlastní',
      title: 'Připojit vlastní MCP',
      hint: 'jeden nový záznam v mcp.json na tomto zařízení',
      pasteLabel: 'Vložte příkaz nebo úryvek',
      pastePlaceholder: 'npx -y @modelcontextprotocol/server-filesystem /path/to/dir',
      pasteNoMatch: 'Text nelze rozpoznat jako server. Vyplňte místo toho pole níže.',
      name: 'Název',
      nameTaken: 'Tento název se už používá.',
      type: 'Typ',
      typeStdio: 'STDIO',
      typeHttp: 'Streamovatelné HTTP',
      command: 'Příkaz ke spuštění',
      args: 'Argumenty',
      addArg: '+ Přidat argument',
      envVars: 'Proměnné prostředí',
      addEnvVar: '+ Přidat proměnnou prostředí',
      passthrough: 'Předávání proměnných prostředí',
      addPassthrough: '+ Přidat proměnnou',
      cwd: 'Pracovní adresář',
      url: 'URL',
      headers: 'Hlavičky',
      addHeader: '+ Přidat hlavičku',
      auth: 'Ověření',
      authNone: 'Žádné',
      authOauth: 'OAuth',
      authBearer: 'Token Bearer',
      keyPlaceholder: 'KLÍČ',
      valuePlaceholder: 'hodnota',
      removeRow: 'Odebrat tento řádek',
      editJson: 'Upravit mcp.json',
      saveFailed: 'Server se nepodařilo uložit.'
    },
    dialog: {
      disconnect: 'Odpojit',
      disconnectTitle: name => `Odpojit ${name}?`,
      disconnectBody: 'Hermes přestane jednat jako tento účet. Kdykoli se můžete připojit znovu.',
      menuRefreshTools: 'Obnovit nástroje',
      moreActions: 'Další akce',
      removeServerTitle: name => `Odebrat ${name}?`,
      removeServerBody: 'Záznam bude odebrán z mcp.json v tomto počítači. Nic dalšího se nesmaže.',
      appSwitch: name => `Hermes může používat ${name}`,
      providedByPlugin: plugin => `Poskytuje plugin ${plugin}`,
      openPlugins: 'Otevřít kartu Pluginy',
      nousLine: 'Aplikace Nous se řídí vaším účtem, nikoli profilem.',
      rulesReadOnly: 'Pravidla nyní nelze měnit.',
      rulesAppOff: name => `Chcete-li měnit nástroje aplikace ${name}, zapněte ji.`,
      rulesSignIn: 'Přihlaste se a nastavte, co zde Hermes smí dělat.',
      orgNote: count =>
        `Vaše organizace vypnula ${count} ${count === 1 ? 'nástroj' : count >= 2 && count <= 4 ? 'nástroje' : 'nástrojů'}.`,
      orgLink: 'Otevřít správu konektorů',
      connectEnded: 'Přihlášení nebylo dokončeno.',
      connectOpenAgain: 'Otevřít odkaz znovu',
      tokensPerCall: 'tokenů na volání',
      usesPerMonth: 'použití za 30 dní',
      advanced: 'Pokročilé',
      advancedHint: 'záznam mcp.json a protokoly'
    },
    accounts: {
      heading: 'Účty',
      count: count => `${count} ${count === 1 ? 'účet' : count >= 2 && count <= 4 ? 'účty' : 'účtů'}`,
      addAnother: 'Přidat další účet',
      aliasLabel: 'Název účtu',
      aliasHint: 'Malá písmena, číslice a pomlčky, nejvýše 32 znaků. Například prace nebo domov.',
      aliasInvalid: 'Použijte malá písmena, číslice a pomlčky, začněte písmenem nebo číslicí.',
      aliasTaken: 'Tento název už je použitý.',
      add: 'Připojit',
      rename: 'Přejmenovat',
      renameLabel: name => `Nový název pro ${name}`,
      renameGone: 'Tento účet už tam není. Byl odebrán nebo nahrazen novým připojením.',
      remove: 'Odebrat',
      removeTitle: (app, name) => `Odebrat účet ${name} (${app})?`,
      removeBody: 'Hermes přestane vystupovat jako tento účet. Ostatní účty zůstanou připojené.',
      retiredCount: count =>
        `${count} ${count === 1 ? 'nahrazený' : count >= 2 && count <= 4 ? 'nahrazené' : 'nahrazených'}`,
      status: {
        expired: 'Přístup vypršel',
        failed: 'Připojení se nezdařilo',
        inactive: 'Neaktivní',
        pending: 'Čeká na přihlášení',
        retired: 'Nahrazeno novým připojením',
        revoked: 'Přístup odvolán'
      }
    },
    tools: {
      title: 'Nástroje',
      summaryTitle: name => `Co smí Hermes dělat s ${name}`,
      summaryPreviewTitle: name => `Co by Hermes mohl dělat s ${name} po připojení`,
      summaryCount: count => `${count} ${count === 1 ? 'nástroj' : count >= 2 && count <= 4 ? 'nástroje' : 'nástrojů'}`,
      summaryAllTools: 'Všechny nástroje',
      summaryOther: 'Ostatní',
      allToolsSwitch: 'Zapnout nebo vypnout všechny nástroje',
      summaryAllOn: 'vše zapnuto',
      summarySomeOn: (on, total) => `Zapnuto ${on} z ${total}`,
      summaryOff: 'vypnuto',
      showAllTools: count =>
        `Zobrazit všech ${count} ${count === 1 ? 'nástroj' : count >= 2 && count <= 4 ? 'nástroje' : 'nástrojů'}`,
      showSummary: 'Zobrazit souhrn',
      facetSwitch: facet => `Zapnout nebo vypnout nástroje typu ${facet}`,
      moreHints: count => `+${count}`,
      staleSignIn: 'Přihlaste se a načtěte nejnovější seznam nástrojů.',
      searchCountPlaceholder: count => `Hledat v ${count} ${count === 1 ? 'nástroji' : 'nástrojích'}`,
      toolList: name => `Nástroje ${name}`,
      categorySelect: count => `Kategorie: ${count}`,
      showDeprecated: count => `Zobrazit zastaralé (${count})`,
      hideDeprecated: count => `Skrýt zastaralé (${count})`,
      quickReadOnly: 'Pouze čtení',
      quickNoDestructive: 'Vypnout destruktivní nástroje',
      quickEverythingOn: 'Zapnout vše',
      lockedHint: 'vypnuto vaší organizací',
      turnToolOn: tool => `Zapnout ${tool}`,
      turnToolOff: tool => `Vypnout ${tool}`,
      showDetails: tool => `Zobrazit, co dělá ${tool}`,
      hideDetails: tool => `Skrýt popis nástroje ${tool}`,
      noMatch: 'Těmto filtrům neodpovídá žádný nástroj.',
      loading: 'Načítá se seznam nástrojů',
      unavailableLine: 'Seznam nástrojů není dostupný.',
      needsAuthTitle: name => `Přihlaste se k ${name} a načtěte jeho nástroje.`,
      needsAuthBody: 'Přihlášení zůstává v tomto počítači. Nic jej neopustí.',
      retry: 'Zkusit znovu',
      goneTitle: name => `${name} už není v katalogu.`,
      goneBody: 'Hermes jej už nemůže volat. Řádek zůstane, dokud jej neodeberete, aby nic nezmizelo samo.',
      remove: 'Odebrat',
      offTitle: name => `${name} je vypnuto.`,
      offBody: 'Zapněte jej přepínačem výše a načtěte jeho nástroje.',
      signedOutTitle: 'Přihlaste se k Nous a načtěte seznam nástrojů.',
      signedOutBody: 'Servery v tomto počítači tím nejsou ovlivněny.',
      conflictTitle: 'Během vašich úprav někdo toto pravidlo změnil.',
      conflictBody: (theyOff, theyOn) => {
        const they = [
          theyOff > 0
            ? theyOff === 1
              ? `vypnula 1 nástroj, který máte zapnutý`
              : theyOff <= 4
                ? `vypnula ${theyOff} nástroje, které máte zapnuté`
                : `vypnula ${theyOff} nástrojů, které máte zapnuté`
            : '',
          theyOn > 0
            ? theyOn === 1
              ? `nechala zapnutý 1 nástroj, který jste vypnuli`
              : theyOn <= 4
                ? `nechala zapnuté ${theyOn} nástroje, které jste vypnuli`
                : `nechala zapnutých ${theyOn} nástrojů, které jste vypnuli`
            : ''
        ].filter(Boolean)
        return `${they.length > 0 ? `Vaše organizace ${they.join(' a ')}. ` : ''}Vaše úpravy zůstávají na obrazovce; nic se neuložilo.`
      },
      conflictReload: 'Načíst jejich verzi',
      conflictSave: 'Přepsat jejich verzi',
      saveFailed: 'Pravidla nástrojů se nepodařilo uložit.',
      footerDirty: (off, backOn) =>
        `vypnuto: ${off} ${off === 1 ? 'nástroj' : off >= 2 && off <= 4 ? 'nástroje' : 'nástrojů'}, zpět zapnuto: ${backOn === 0 ? 'žádný' : backOn}`,
      discard: 'Zahodit',
      save: 'Uložit změny',
      saving: 'Ukládání…'
    },
    vocabulary: {
      facetRead: {
        label: 'Přečteno',
        long: 'Čte data z této aplikace. Nic nemění.'
      },
      facetWrite: {
        label: 'Zápis',
        long: 'Vytváří nebo mění obsah v této aplikaci.'
      },
      facetDestructive: {
        label: 'Destruktivní',
        long: 'Může z této aplikace něco trvale odstranit.'
      },
      facetUnclassified: {
        label: 'Neznámý účinek',
        long: 'Aplikace neuvedla, co tento nástroj dělá.'
      },
      hintReadOnly: {
        label: 'Pouze čtení',
        long: 'Nástroj uvádí, že pouze čte.'
      },
      hintCreate: { label: 'Vytváří', long: 'Vytvoří něco nového.' },
      hintUpdate: { label: 'Aktualizace', long: 'Změní něco, co už existuje.' },
      hintDelete: { label: 'Odstraňuje', long: 'Něco odstraní.' },
      hintDestructive: {
        label: 'Destruktivní',
        long: 'Změnu nelze v tomto prostředí vrátit zpět.'
      },
      hintIdempotent: {
        label: 'Opakovatelné',
        long: 'Dvojí spuštění má stejný účinek jako jedno spuštění.'
      },
      hintOpenWorld: {
        label: 'Externí',
        long: 'Přistupuje k něčemu mimo tuto aplikaci.'
      }
    }
  },
  sessionImport: {
    title: 'Pokračovat z jiné aplikace',
    subtitle: 'Přeneste konverzaci do Hermesu a pokračujte tam, kde jste skončili.',
    action: 'Importovat relaci',
    readingFrom: 'Načítání z',
    connectedComputer: 'připojeného počítače',
    destination: 'Importovat do',
    all: 'Vše',
    search: 'Hledat v načtených relacích',
    scanning: 'Vyhledávání konverzací',
    scanError: 'Relace se nepodařilo najít',
    scanHelp: 'Zkontrolujte připojení k backendu a zkuste to znovu. Starší backend může vyžadovat aktualizaci.',
    empty: 'Nebyly nalezeny žádné konverzace',
    emptyHelp: 'Zde se zobrazí relace Claude Code a Codexu uložené v tomto backendu.',
    noMatches: 'Žádné odpovídající konverzace',
    searchHelp: 'Zkuste jiný název či složku nebo načtěte další relace.',
    skipped: 'Některé protokoly byly prázdné, nečitelné nebo příliš velké pro náhled.',
    more: 'Načíst další relace',
    messages: 'zpráv',
    choose: 'Konverzace, ve které stojí za to pokračovat',
    chooseHelp: 'Před přenesením relace do Hermesu ji vyberte a prohlédněte si její historii.',
    previewLoading: 'Otevírání náhledu',
    previewError: 'Náhled nedostupný',
    previewHelp: 'Zdroj mohl být přesunut nebo změněn. Obnovte seznam a zkuste to znovu.',
    previewLimit: 'Náhled byl kvůli přehlednosti zkrácen. Importuje se celá konverzace.',
    you: 'Vy',
    snapshot: 'Tato konverzace už v Hermesu je. Pokračujte otevřením její existující kopie.',
    copyNotice:
      'Zkopíruje text konverzace. Zdrojové soubory zůstanou beze změny. Výstupy nástrojů ani uvažování se nepřenášejí.',
    importing: 'Importování…',
    open: 'Otevřít v Hermesu',
    continue: 'Pokračovat v Hermesu',
    importError: 'Tuto konverzaci se nepodařilo importovat.'
  },
  common: {
    apply: 'Použít',
    back: 'Zpět',
    save: 'Uložit',
    saving: 'Ukládání…',
    cancel: 'Zrušit',
    change: 'Změnit',
    choose: 'Vybrat',
    clear: 'Vymazat',
    close: 'Zavřít',
    collapse: 'Sbalit',
    confirm: 'Potvrdit',
    connect: 'Připojit',
    connecting: 'Připojování',
    continue: 'Pokračovat',
    bots: 'Boti',
    copied: 'Zkopírováno',
    copy: 'Kopírovat',
    copyFailed: 'Kopírování se nezdařilo',
    delete: 'Odstranit',
    docs: 'Dokumentace',
    done: 'Hotovo',
    error: 'Chyba',
    expand: 'Rozbalit',
    failed: 'Nezdařilo se',
    formatJson: 'Formátovat JSON',
    free: 'Zdarma',
    loading: 'Načítání…',
    notSet: 'Nenastaveno',
    refresh: 'Obnovit',
    remove: 'Odebrat',
    replace: 'Nahradit',
    retry: 'Zkusit znovu',
    run: 'Spustit',
    send: 'Odeslat',
    set: 'Nastavit',
    skip: 'Přeskočit',
    update: 'Aktualizovat',
    tryHint: term => `Zkuste „${term}“`,
    on: 'Zapnuto',
    off: 'Vypnuto'
  },
  chatAgentChip: {
    hideAgentName: 'Skrýt název agenta',
    showAgentName: 'Zobrazit název agenta'
  },
  fileMenu: {
    revealFinder: 'Zobrazit ve Finderu',
    revealExplorer: 'Zobrazit v Průzkumníku',
    revealFileManager: 'Otevřít nadřazenou složku',
    revealInSidebar: 'Zobrazit ve stromu souborů',
    copyPath: 'Kopírovat cestu',
    copyRelativePath: 'Kopírovat relativní cestu',
    download: 'Stáhnout',
    downloadSaved: 'Uloženo',
    downloadFailed: 'Stažení se nezdařilo',
    rename: 'Přejmenovat…',
    delete: 'Odstranit',
    renameTitle: 'Přejmenovat',
    renameLabel: 'Nový název',
    deleteTitle: name => `Odstranit ${name}?`,
    deleteBody: 'Položka bude přesunuta do koše, odkud ji lze obnovit.',
    pathCopied: 'Cesta zkopírována',
    revealMissing: 'Tato složka v tomto počítači není',
    revealUnavailable:
      'Tato cesta není v tomto počítači — nachází se na počítači s backendem. Použijte „Zobrazit ve stromu souborů“.'
  },
  boot: {
    ready: 'Hermes Desktop je připraven',
    loadingDesktopHeadline: 'Načítání desktopové aplikace…',
    loadingSubtitle: 'Otevře se zde, jakmile bude váš agent připraven. Může to chvíli trvat.',
    desktopBootFailedWithMessage: message => `Spuštění Desktopu se nezdařilo: ${message}`,
    steps: {
      connectingGateway: 'Připojování k aktivní desktopové bráně',
      loadingSettings: 'Načítání nastavení Hermes',
      loadingSessions: 'Načítání nedávných relací',
      retryingRemoteBackend: 'Obnovování připojení ke vzdálenému backendu Hermes…',
      startingDesktopConnection: 'Spouštění desktopového připojení',
      startingHermesDesktop: 'Spouštění Hermes Desktop…'
    },
    webapp: {
      ready: 'Hermes je připraven',
      loadingHeadline: 'Načítání webové aplikace…',
      steps: {
        startingConnection: 'Spouštění připojení',
        startingHermes: 'Spouštění Hermes…'
      }
    },
    errors: {
      backgroundExited:
        'Služba zajišťující vaše chaty se neočekávaně ukončila. Restartujte ji a pokračujte — vaše chaty i nastavení jsou v bezpečí.',
      backgroundExitedDuringStartup: 'Hermes se ukončil ihned po spuštění.',
      backendStopped: 'Hermes přestal pracovat na pozadí',
      restartHermes: 'Restartovat Hermes',
      openLogs: 'Otevřít protokoly',
      desktopBootFailed: 'Hermes se nepodařilo spustit',
      gatewayConnectionLost: 'Hermes ztratil připojení',
      gatewayConnectionLostDetail:
        'Hermes se stále pokouší znovu připojit. Můžete dál číst a připravovat zprávy. Pokud problém přetrvá, připojte se znovu nebo zkontrolujte nastavení připojení.',
      reconnectNow: 'Připojit znovu',
      connectionSettings: 'Nastavení připojení',
      gatewaySignInRequired: 'Vzdálený Hermes vás odhlásil',
      gatewaySignInRequiredDetail: 'Znovu se přihlaste a obnovte připojení. Vaše chaty i nastavení jsou v bezpečí.',
      signInAgain: 'Znovu se přihlásit',
      ipcBridgeUnavailable: 'Hermes Desktop se nemohl spojit s vlastní vrstvou na pozadí. Restartujte aplikaci.',
      machineSignedOut: machine => `Došlo k odhlášení z počítače ${machine}`,
      machineUpdating: machine => `Na počítači ${machine} probíhá aktualizace Hermesu`,
      machineUpdatingDetail:
        'Po dokončení aktualizace se Hermes sám znovu připojí a chaty na tomto počítači půjdou opět otevřít.'
    },
    causes: {
      exitedEarly: 'Služba Hermesu na pozadí se ihned po spuštění zastavila.',
      timedOut: 'Služba Hermesu na pozadí neodpověděla včas.',
      permission: 'Hermes nemohl zapisovat do své datové složky (problém s oprávněním).',
      diskFull: 'Disk je plný, takže Hermes nemohl nastartovat.',
      portInUse: 'Síťový port potřebný pro Hermes používá jiný program.',
      installMissing: 'Část instalace Hermesu chybí. Obnovte ji volbou Opravit instalaci.',
      savedState: 'Hermes se nespustil, protože tato verze nedokáže přečíst část vaší uložené práce.'
    },
    failure: {
      title: 'Hermes se nepodařilo spustit',
      description:
        'Služba Hermesu na pozadí se nespustila. Vyzkoušejte některý z kroků obnovení níže. Žádný z nich nesmaže vaše chaty ani nastavení.',
      details: 'Podrobnosti',
      remoteTitle: 'Je vyžadováno přihlášení ke vzdálené bráně',
      remoteDescription:
        'Platnost relace vzdálené brány vypršela. Pro obnovení připojení se znovu přihlaste. Vaše chaty ani nastavení se neodstraní.',
      webappTitle: 'Přihlášení do Hermesu',
      webappDescription: 'Spusťte na tomto počítači hermes webapp, aby se tento prohlížeč přihlásil.',
      retry: 'Zkusit znovu',
      repairInstall: 'Opravit instalaci',
      useLocalGateway: 'Použít místní bránu',
      gatewaySettings: 'Nastavení brány',
      back: 'Zpět',
      openLogs: 'Otevřít protokoly',
      repairHint: 'Oprava znovu spustí instalační program a na novém počítači může trvat několik minut.',
      bundledReinstallHint:
        'Tato přibalená instalace se z aplikace nedokáže opravit sama — přeinstalujte aplikaci a obnovte tak její backend.',
      reinstallApp: 'Přeinstalovat aplikaci',
      savedStateGuide: 'Otevřít návod k obnovení',
      savedStateHint:
        'Pokud jste nedávno přešli na starší verzi Hermesu, nainstalujte znovu tu novější. Jinak podle návodu obnovte chaty do stavu před aktualizací.',
      remoteSignInHint: signInLabel =>
        `Odhlásí uloženou vzdálenou relaci prohlížeče a potom otevře ${signInLabel}. Pomocí místní brány můžete přepnout na přibalený backend.`,
      signOutAndSignIn: 'Odhlásit a znovu přihlásit',
      remoteFailureHint: 'Zkontrolujte URL a přihlášení v nastavení brány nebo přepněte na místní bránu.',
      cloudDownTitle: 'Agent Nous Cloud není dostupný',
      cloudDownDescription:
        'Cloudový agent spravovaný Nous, ke kterému se tato brána připojuje, vrací chybu serveru. Odtud jej nelze restartovat. Zkontrolujte jeho stav, přepněte na místní bránu nebo kontaktujte podporu.',
      cloudDownHint: 'Tlačítka níže otevřou Nous Portal se stavem a ovládáním instance a Discord pro podporu.',
      cloudDownCheckPortal: 'Zkontrolovat stav na portálu',
      cloudDownDiscord: 'Získat pomoc na Discordu',
      hideRecentLogs: 'Skrýt nedávné protokoly',
      showRecentLogs: 'Zobrazit nedávné protokoly',
      signedInTitle: 'Přihlášení proběhlo',
      signedInMessage: 'Obnovování připojení ke vzdálené bráně…',
      signInIncompleteTitle: 'Přihlášení nebylo dokončeno',
      signInIncompleteMessage: 'Přihlašovací okno bylo zavřeno před dokončením ověření.',
      browserSignInIncompleteMessage: 'Přihlášení v prohlížeči nebylo dokončeno.',
      signInFailed: 'Přihlášení se nezdařilo',
      signInToRemoteGateway: 'Přihlásit se ke vzdálené bráně',
      signInWithProvider: provider => `Přihlásit se pomocí ${provider}`,
      identityProvider: 'váš poskytovatel identity'
    },
    updateHold: {
      title: 'Dřívější aktualizace stále blokuje Hermes',
      titleUnverified: 'Hermes neumí potvrdit, že poslední aktualizace doběhla',
      description:
        'Hermes odkládá spuštění, aby nenačetl soubory, které může aktualizace ještě měnit. Spustí se sám, jakmile blokování pomine.',
      heldByProcess: pid =>
        `Aktualizace (proces ${pid}) skončila, ale proces, který spustila, stále drží instalaci Hermesu.`,
      heldUnknown: 'Aktualizace skončila, ale proces, který spustila, stále drží instalaci Hermesu.',
      unverified: 'Pomocník aktualizace teď nemohl zjistit, kdo vlastní instalaci Hermesu. Hermes to zkouší dál.',
      since: time => `Čeká se od ${time}`,
      lastChecked: time => `Naposledy ověřeno ${time}`,
      recoveryHint:
        'Obvykle to během pár minut samo zmizí. Pokud ne: ukončete Hermes, ukončete zbylé procesy git nebo hermes (případně restartujte počítač) a Hermes znovu otevřete.',
      checkAgain: 'Zkontrolovat znovu',
      quit: 'Ukončit Hermes',
      openLogs: 'Otevřít protokoly',
      startAnyway: 'Přesto spustit…',
      confirmTitle: 'Spustit Hermes, i když ho aktualizace stále drží?',
      confirmBody:
        'Zbylý proces aktualizace může stále měnit soubory Hermesu. Spuštění teď může načíst napůl aktualizovanou instalaci, která nemusí fungovat, dokud aktualizaci nespustíte znovu. Hermes tuto volbu zapíše do protokolu a značku aktualizace ponechá.',
      confirmKeepWaiting: 'Dál čekat',
      confirmStart: 'Přesto spustit',
      startAnywayRefused:
        'To, co drží instalaci, se změnilo dřív, než se Hermes stihl spustit. Prohlédněte to a zkuste to znovu.'
    },
    crashNotice: {
      rendererTitle: 'Hermes znovu načetl okno',
      rendererMessage: reason =>
        `Okno se nečekaně zastavilo (Chromium nahlásilo: ${reason}) a Hermes ho znovu načetl. Chaty uložené předtím zůstávají.`,
      killedHint:
        '„killed“ znamená, že okno ukončilo něco mimo něj – často systém, který uvolňoval paměť, ale může jít i o jiný program.',
      uncleanTitle: 'Hermes se naposledy neukončil normálně',
      uncleanMessage:
        'Hermes naposledy skončil bez normálního ukončení – například spadl, byl vynuceně ukončen, systém ho ukončil kvůli nedostatku paměti nebo se vypnul počítač. Chaty uložené předtím zůstávají; odpověď, která ještě běžela, může být neúplná.',
      nextSteps:
        'Pokud se to stane znovu, otevřete protokoly nebo v terminálu spusťte hermes debug share --local. Zprávu si projděte a před sdílením s podporou z ní odstraňte soukromé údaje. Toto oznámení nic neodesílá.',
      openLogs: 'Otevřít protokoly',
      getHelp: 'Získat pomoc'
    }
  },
  notifications: {
    region: 'Oznámení',
    hide: 'Skrýt',
    show: 'Zobrazit',
    more: count => `${count} ${count >= 1 && count <= 4 ? 'další oznámení' : 'dalších oznámení'}`,
    clearAll: 'Vymazat vše',
    dismiss: 'Skrýt oznámení',
    details: 'Podrobnosti',
    copyDetail: 'Kopírovat podrobnosti',
    copyDetailFailed: 'Podrobnosti oznámení se nepodařilo zkopírovat',
    compressDeferredDone: 'Komprese kontextu byla dokončena',
    backendOutOfDateTitle: 'Backend není aktuální',
    backendOutOfDateMessage:
      'Backend Hermes je starší než toto sestavení Desktopu a nemusí fungovat správně. Aktualizujte jej na odpovídající verzi.',
    desktopOutOfDateTitle: 'Aplikace Hermes není aktuální',
    desktopOutOfDateMessage:
      'Tato aplikace Hermes je starší než backend, ke kterému je připojená, a nemusí fungovat správně. Aktualizujte aplikaci, aby verze odpovídaly.',
    updateDesktopApp: 'Aktualizovat aplikaci',
    installMethodUnsupportedTitle: 'Nepodporovaný způsob instalace',
    updateHermes: 'Aktualizovat Hermes',
    updateReadyTitle: 'Aktualizace je připravena',
    updateReadyMessage: count =>
      `K dispozici ${count} ${count === 1 ? 'nová změna' : count >= 2 && count <= 4 ? 'nové změny' : 'nových změn'}.`,
    updateReadyMessageUnknown: 'Je k dispozici nová aktualizace.',
    updateReadyMessageAppInstaller:
      'Je připravena nová verze Hermes. Aktualizujte ji nyní a Windows to za vás dokončí.',
    seeWhatsNew: 'Co je nového',
    mcp: {
      needsAuthTitle: 'Server MCP vyžaduje nové ověření',
      needsAuthMessage: name => `${name}: server MCP vyžaduje nové ověření.`,
      errorTitle: 'Server MCP není dostupný',
      errorMessage: name => `${name}: kontrola stavu serveru MCP se nezdařila.`,
      signIn: 'Přihlásit se',
      view: 'Zobrazit',
      disable: 'Zakázat',
      disabledMessage: name => `MCP ${name} bylo vypnuto. Kdykoli je můžete znovu zapnout v části Schopnosti → MCP.`,
      disableFailed: name => `MCP ${name} se nepodařilo vypnout.`
    },
    configIssues: {
      title: 'Problémy v config.yaml',
      message: count =>
        `Hermes našel ${count} ${count === 1 ? 'problém' : count >= 2 && count <= 4 ? 'problémy' : 'problémů'} v souboru config.yaml. Tato nastavení mohou být ignorována, dokud nebudou opravena.`
    },
    errors: {
      elevenLabsNeedsKey: 'Hlasový vstup vyžaduje klíč ElevenLabs. Přidejte jej v Nastavení → Klíče.',
      noSttProvider:
        'Pro tohoto agenta není připraven žádný poskytovatel převodu řeči na text. Vyberte ho v Nastavení → Hlas.',
      elevenLabsRejectedKey:
        'ElevenLabs váš API klíč nepřijal. Aktualizujte jej v Nastavení → Klíče a zkuste to znovu.',
      diskFull: 'Disk je plný. Uvolněte místo a zkuste to znovu.',
      storageFailure: 'Hermes nemohl zapisovat do své datové složky. Otevřete Údržbu a proveďte kontrolu a opravu.',
      gatewayAuthFailed:
        'Tento Hermes už vaše uložené přihlášení nepřijímá. Otevřete Brány a přihlaste se znovu (nebo vložte nový přístupový token), potom akci zopakujte.',
      methodNotAllowed:
        'Služba Hermesu na pozadí není synchronizovaná s aplikací, pravděpodobně po aktualizaci. Pro nápravu ji restartujte.',
      microphonePermission: 'Přístup k mikrofonu byl zamítnut.',
      tooLarge: 'Chybová zpráva byla příliš velká na zobrazení.',
      errorPage: status =>
        status === null ? 'Server vrátil chybu. Zkuste to znovu.' : `Server vrátil chybu (${status}). Zkuste to znovu.`,
      openaiRejectedApiKey: 'OpenAI váš API klíč nepřijalo. Aktualizujte jej v Nastavení → Klíče a zkuste to znovu.',
      openaiTtsNeedsKey: 'Hlas vyžaduje klíč OpenAI. Přidejte jej v Nastavení → Klíče.',
      codeSkewRestartRequired:
        'Hermes byl aktualizován, ale stále běží ve staré verzi. Dokončete aktualizaci restartováním.',
      rpcOutOfSync: 'Aplikace a backend mají rozdílné verze. Aktualizujte obě části.',
      gatewayNoReply: 'Hermes odpovídá příliš dlouho. Může být zaneprázdněný; zkuste to za chvíli.',
      gatewayDisconnected: 'Spojení s Hermesem se ztratilo. Znovu se připojí sám; zkuste to za chvíli.',
      gatewayConnectionChanged: 'Hermes se znovu připojil, zatímco toto běželo. Zkuste to znovu.',
      gatewayNotConnected: 'Hermes ještě není připojený. Zkuste to za chvíli.',
      gatewayUnreachable: 'Na Hermese se nelze dovolat. Ověřte, že běží, a zkuste to znovu.',
      gatewayRestarting: 'Hermes se restartuje. Zkuste to za chvíli.',
      restartHermesFailed: 'Hermes se nepodařilo restartovat'
    },
    actions: {
      restartHermes: 'Restartovat Hermes',
      openKeys: 'Otevřít Klíče',
      openGateways: 'Otevřít Brány',
      openMaintenance: 'Otevřít Údržbu',
      undoArchive: 'Zpět'
    },
    voice: {
      configureSpeechToText: 'Pro použití hlasového režimu nastavte převod řeči na text.',
      couldNotStartSession: 'Hlasovou relaci se nepodařilo spustit',
      autoFallback: (engine, vendor, next) =>
        `${engine} se nepodařilo spustit s vaším účtem ${vendor}, proto Auto pro toto volání použije ${next}.`,
      authFallbackQuota: (engine, account, vendor) =>
        `Hlasový limit účtu ${account} je vyčerpán, proto toto volání ${engine} běží na vašem API klíči ${vendor} (účtováno po minutách).`,
      authFallbackRefused: (engine, account, vendor) =>
        `Tarif účtu ${account} volání ${engine} odmítl, proto toto volání běží na vašem API klíči ${vendor} (účtováno po minutách).`,
      authFallbackToNous: (engine, account, vendor, fromKey) =>
        fromKey
          ? `Váš API klíč ${vendor} nemohl toto volání ${engine} přijmout, takže běží na vašich kreditech Nous (účtováno po sekundách).`
          : `Váš tarif účtu ${account} nemohl toto volání ${engine} přijmout, takže běží na vašich kreditech Nous (účtováno po sekundách).`,
      subscriptionRefused: (engine, account, vendor, hasKey) =>
        hasKey
          ? `${engine} se nepodařilo spustit s vaším tarifem účtu ${account}: hlasový limit je vyčerpán nebo hlas není součástí tarifu. Přepněte ${engine} na svůj API klíč ${vendor}, ať můžete dál mluvit.`
          : `${engine} se nepodařilo spustit s vaším tarifem účtu ${account}: hlasový limit je vyčerpán nebo hlas není součástí tarifu. Přidejte API klíč ${vendor}, ať můžete dál mluvit.`,
      useApiKey: vendor => `Použít API klíč ${vendor}`,
      microphoneAccessDenied: 'Přístup k mikrofonu byl zamítnut.',
      microphoneConstraintsUnsupported: 'Toto zařízení nepodporuje požadované parametry mikrofonu.',
      microphoneFailed: 'Mikrofon selhal',
      microphoneInUse: 'Mikrofon již používá jiná aplikace.',
      microphoneNeedsHttps:
        'Mikrofon potřebuje zabezpečené připojení. Webapp otevřete přes HTTPS nebo přes SSH tunel na adresu 127.0.0.1, abyste ho mohli použít.',
      microphonePermissionDenied: 'Přístup k mikrofonu byl zamítnut.',
      microphoneStartFailed: 'Nahrávání z mikrofonu se nepodařilo spustit.',
      microphoneUnsupported: 'Toto prostředí nepodporuje nahrávání z mikrofonu.',
      noMicrophone: 'Nebyl nalezen žádný mikrofon.',
      chosenMicrophoneMissing: name => `Mikrofon „${name}“ není připojený. Používá se výchozí mikrofon.`,
      noSpeechDetected: 'Nebyla rozpoznána žádná řeč',
      playbackFailed: 'Přehrávání hlasu se nezdařilo',
      ackCode: 'Už na tom pracuji.',
      ackDefault: 'Moment.',
      ackSteer: 'Rozumím, přidávám to.',
      ackWeb: 'Právě to kontroluji.',
      promptApproval: what => `Hermes chce ${what}. Má pokračovat? Řekněte ano, nebo ne.`,
      promptChoices: list => `Možnosti: ${list}.`,
      promptNotChosen: 'Nic jsem nevybral.',
      fullAnswerInChat: 'Celá odpověď je v chatu.',
      progressCode: 'Stále na tom pracuji, teď procházím podrobnosti.',
      progressCodeLater: 'Stále pracuji, dávám to dohromady.',
      progressDefault: 'Stále na tom pracuji.',
      progressDefaultLater: 'Stále na tom pracuji, tento úkol chvíli potrvá.',
      progressRead: 'Stále zkoumám, pročítám podrobnosti.',
      progressReadLater: 'Stále čtu, vytahuji to podstatné.',
      progressSearch: 'Stále zkoumám, procházím zdroje.',
      progressSearchLater: 'Stále zkoumám, porovnávám, co jsem našel.',
      speechFailed: p =>
        `Nelze předčítat odpovědi: ${p} selhal. Odpovědi zůstanou v chatu; zkontrolujte Nastavení > Hlas.`,
      speechKeyRejected: p => `Nelze předčítat odpovědi: ${p} odmítl klíč. Opravte ho v Nastavení > Hlas.`,
      speechProviderUnknown: 'poskytovatel hlasu',
      speechUnavailable:
        'Odpovědi nelze přečíst nahlas: pro tohoto agenta není nastaven žádný hlas. Odpovědi zůstanou v chatu.',
      recordingFailed: 'Nahrávání hlasu se nezdařilo',
      sayStopToEnd: phrase => `Hlasový chat ukončíte vyslovením „${phrase}“.`,
      transcriptionFailed: 'Přepis hlasu se nezdařil',
      transcriptionUnavailable: 'Přepis hlasu zatím není dostupný.',
      tryRecordingAgain: 'Zkuste nahrávání zopakovat.',
      unavailable: 'Hlas není dostupný',
      liveEnded: 'Živá hlasová relace skončila',
      liveEndedConnectionLost: 'Živá hlasová relace ztratila připojení.',
      liveEndedClosed: 'Služba živou hlasovou relaci ukončila.',
      liveEndedSessionLimit: 'Živé hlasové volání dosáhlo 10minutového limitu služby.',
      liveCallAgain: 'Zavolat znovu',
      liveError: 'Živý hlas',
      liveDelegationFailed: 'Požadavek se nepodařilo předat Hermesu',
      liveUnavailable: reason =>
        `Hlasový chat GPT-Live není dostupný: ${reason}. Místo něj se použije převod řeči na text.`
    },
    native: {
      approvalTitle: 'Je vyžadováno schválení',
      approvalTitleNamed: session => `Je vyžadováno schválení — ${session}`,
      approveAction: 'Schválit',
      rejectAction: 'Odmítnout',
      accessTitle: 'Je vyžadován přístup ke složce',
      accessTitleNamed: session => `Je vyžadován přístup ke složce — ${session}`,
      accessReadBody: folder => `Pouze pro čtení: ${folder}`,
      accessReadWriteBody: folder => `Čtení i zápis: ${folder}`,
      networkTitle: 'Je vyžadován přístup k webu',
      networkTitleNamed: session => `Je vyžadován přístup k webu — ${session}`,
      scheduleTitle: 'Hermes chce naplánovat úlohu',
      scheduleTitleNamed: session => `Hermes chce naplánovat úlohu — ${session}`,
      scheduleEditTitle: 'Hermes chce upravit úlohu',
      scheduleEditTitleNamed: session => `Hermes chce upravit úlohu — ${session}`,
      allowAction: 'Povolit',
      denyAction: 'Zamítnout',
      inputTitle: 'Je vyžadován vstup',
      inputTitleNamed: session => `Je vyžadován vstup — ${session}`,
      inputBody: 'Hermes čeká na vaši odpověď.',
      turnDoneTitle: 'Hermes dokončil úlohu',
      turnDoneBody: 'Zpráva dokončena.',
      turnErrorTitle: 'Tah se nezdařil',
      backgroundDoneTitle: 'Úloha na pozadí byla dokončena',
      backgroundFailedTitle: 'Úloha na pozadí se nezdařila',
      creditsTitle: 'Kredity',
      spendTitle: 'Hermes chce za poplatek vytvořit video',
      spendTitleNamed: session => `Hermes chce za poplatek vytvořit video – ${session}`
    }
  },
  remoteDisplayBanner: {
    message: reason =>
      `Je aktivní softwarové vykreslování, protože bylo rozpoznáno vzdálené zobrazení (${reason}). Hardwarová akcelerace GPU je vypnutá, aby nedocházelo k blikání.`
  },
  butterbar: {
    goTo: (index, total) => `Zobrazit oznámení ${index} z ${total}`,
    legal: {
      before: 'Používání Hermes Agent se řídí našimi ',
      terms: 'Podmínkami služby',
      between: ' a ',
      privacy: 'Zásadami ochrany osobních údajů',
      after: '.'
    }
  },
  promptNotices: {
    legacySendUnconfirmed:
      'Server nemohl potvrdit dřívější odeslání této zprávy, takže už mohla proběhnout. Než ji pošlete znovu, zkontrolujte konverzaci.',
    restoredDraftAttachmentsDropped:
      'Přílohy neodeslané zprávy se nepodařilo obnovit. Před odesláním je znovu přiložte.',
    mcpReloadDeferred:
      'Tato konverzace je zaneprázdněná: změna MCP se projeví, až její tah skončí a MCP se znovu načte, nebo až konverzaci otevřete znovu',
    mcpReloadUnavailable: servers => `Nepřipojeno: ${servers}`,
    compactedTurnUnavailable: 'Tato zpráva byla při komprimaci chatu shrnuta, takže už ji nelze obnovit ani upravit.',
    staleTurnUnavailable: 'Tato zpráva už v historii tohoto chatu není.',
    sessionCommands: {
      undoUsage: 'použití: /undo [N]',
      undoNothing: 'není co vrátit',
      undidOne: count => `vrácena ${count} zpráva — odebraná zpráva je v editoru`,
      undidOther: count => `počet vrácených zpráv: ${count} — odebraná zpráva je v editoru`,
      retryNothing: 'není co zopakovat',
      retryUnsupported: '/retry: opakování nepodporuje média ani neznámé části obsahu',
      busy: command =>
        `relace je zaneprázdněná — Hermes stále odpovídá. Nejprve zastavte aktuální odpověď (tlačítko Stop, nebo Ctrl+C v terminálu) a potom spusťte /${command}.`,
      titleSet: (title, queued) =>
        `Název relace nastaven: ${title}${queued ? ' (zařazeno do fronty, než se relace inicializuje)' : ''}`,
      titleCleared: 'Název relace byl vymazán.',
      busyCompressing: command => `relace je zaneprázdněná — běží /compress; spusťte /${command}, až skončí.`,
      steerUsage: 'použití: /steer <zadání>',
      steerQueued: preview => `usměrnění ve frontě — dorazí po dalším volání nástroje: „${preview}“`,
      steerNoActiveTurn: preview => `žádný aktivní tah — zařazeno na příště: „${preview}“`,
      steerRejected: 'usměrnění odmítnuto — žádný aktivní tah, zařazeno na další tah',
      queued: preview => `ve frontě: „${preview}“`,
      queueFailed: 'zprávu se nepodařilo zařadit do fronty',
      countOne: count => `${count} zpráva ve frontě`,
      countOther: count => `Zprávy ve frontě: ${count}`,
      queueEditKeptTitle: 'Zpráva ve frontě se nezměnila',
      queueEditKept:
        'Zpráva se spustila nebo byla zamítnuta dřív, než se vaše úprava uložila. Upravený text máte ve vstupním poli.',
      queueEditUnconfirmedTitle: 'Úprava nebyla potvrzena',
      queueEditUnconfirmed:
        'Hermes nemohl vaši úpravu potvrdit. Uložte znovu, ať se stejná úprava zkusí znovu; nikdy se nezařadí dvakrát.'
    },
    desktopCommands: {
      error: message => `chyba: ${message}`,
      rollbackUsage: 'použití: /rollback [list] | diff <n|hash> | <n|hash> [soubor] [--all]',
      checkpointsDisabled:
        'Kontrolní body nejsou pro tuto relaci povoleny (nastavte checkpoints.enabled v config.yaml).',
      checkpointsEmpty: 'Pro tento pracovní adresář zatím nejsou žádné kontrolní body.',
      checkpointsHeader: 'Kontrolní body (nejnovější první):',
      checkpointsHint:
        'Obnovte pomocí /rollback <n> [soubor] (s --all se přepíší i vaše vlastní úpravy); náhled zobrazíte pomocí /rollback diff <n>.',
      noDiff: 'Od tohoto kontrolního bodu žádné změny.',
      rollbackFailed: error => `Vrácení změn selhalo: ${error}`,
      unknownError: 'neznámá chyba',
      restored: hash => (hash ? `Obnoven kontrolní bod ${hash}.` : 'Obnoven kontrolní bod.'),
      rewound: count => `Počet zpráv vrácených v této konverzaci: ${count}.`,
      reopenForRewind: 'Znovu otevřete chat, aby se zobrazila dřívější podoba konverzace.',
      agentsEmpty: 'V tomto chatu nejsou žádní aktivní subagenti ani procesy na pozadí.',
      subagentsHeader: count => `Subagenti (${count}):`,
      subagentFallback: 'subagent',
      statusRunning: 'běží',
      toolCalls: count => `${count} volání nástrojů`,
      processesHeader: count => `Procesy na pozadí (${count}):`,
      configHeader: 'Konfigurace (zobrazení, schvalování, vkládání a nastavení hlasu; ostatní položky se nezobrazují):',
      configDefaults: '(výchozí hodnoty)',
      configFooter:
        'Nastavení měňte v Nastavení, nebo upravte config.yaml pomocí `hermes config edit` na hostiteli brány.',
      historyHeader: count => `Historie konverzace (počet zpráv: ${count}):`,
      historyEmpty: 'Zatím žádné zprávy.',
      historyYou: 'Vy',
      historyHermes: 'Hermes',
      saveUsage: 'použití: /save [json|md|html] [název-souboru] [redact]',
      backupUsage: 'použití: /backup export [profil] | /backup import – /backup snapshot běží v terminálu',
      saveLegacyRefused:
        'Neuloženo: tato brána neumí exportovat redigovanou, pojmenovanou ani ne-JSON kopii. Aktualizujte bránu, nebo spusťte /save bez voleb, aby se na hostiteli brány zapsal surový JSON.',
      savedOnHost: path => `Uloženo na hostiteli brány: ${path}`,
      unknownPath: '(neznámá cesta)',
      saveUnsupported: 'chyba: tato verze Desktopu neumí ukládat soubory',
      saveDialogTitle: 'Uložit konverzaci',
      savedTo: path => `Konverzace uložena do ${path}`,
      saveCancelled: 'Neuloženo (zrušeno).',
      exportRemote:
        '/export zabalí profil z hostitele brány, což není tento počítač. Spusťte `hermes profile export` na tomto hostiteli.',
      importRemote:
        '/import instaluje profil na hostiteli brány, což není tento počítač. Spusťte `hermes profile import <archiv>` na tomto hostiteli.',
      timestampsUsage: 'použití: /timestamps [on|off|status]',
      timestampsOn:
        'Časová razítka: zapnuto (v tomto okně; chcete-li je zachovat, nastavte display.timestamps v config.yaml)',
      timestampsOff:
        'Časová razítka: vypnuto (v tomto okně; chcete-li je zachovat, nastavte display.timestamps v config.yaml)'
    }
  },
  keepAwakeOffer: {
    title: 'Počítač usnul, když Hermes pracoval',
    message:
      'Hermes může držet počítač vzhůru, dokud úloha běží. Obrazovka se stále vypne a na baterii se počítač může i tak uspat.',
    action: 'Nenechávat počítač spát během práce'
  },
  connectorOffer: {
    heading: 'Ponechte si připojené aplikace',
    body: 'Přihlaste se zdarma účtem Nous a aplikace, které jste připojili (třeba Gmail nebo Slack), zůstanou u vašeho účtu.'
  },
  freePlanLimit: {
    title: 'Dosáhli jste bezplatného limitu',
    body: time =>
      (time ? `Využití zdarma se obnoví v ${time}. ` : '') +
      'Tarify začínají na $20 měsíčně se zahrnutým využitím u jakéhokoli modelu a Hermes v cloudu, který funguje dál, i když je váš počítač vypnutý.',
    status: time => (time ? `Dosažen limit zdarma · Obnoví se v ${time}` : 'Dosažen limit zdarma'),
    viewPlans: 'Zobrazit nabídku tarifů',
    sendWhenResets: 'Odeslat po obnovení limitu',
    sendsAt: time => `Odešle se v ${time}`,
    welcomeBack: 'Vítejte zpět! Mám odeslat váš předchozí prompt?',
    sendPrompt: 'Odeslat předchozí prompt'
  },
  billingBlock: {
    titleNous: 'Kredity Nous byly vyčerpány',
    titleProvider: provider => `Kredity byly vyčerpány — ${provider}`,
    fallbackMessage: 'Na účtu nezbývají žádné kredity. Chcete-li pokračovat, přidejte další.',
    openBilling: 'Otevřít fakturaci',
    addCredits: 'Přidat kredity',
    dismiss: 'Skrýt'
  },
  sendDiagnostics: {
    title: 'Odeslat diagnostiku společnosti Nous',
    privacyNotice:
      'Diagnostický balíček se odešle do interního úložiště Nous. Nebude veřejně dostupný. Obsahuje údaje o systému (operační systém, verze, poskytovatel a informace o tom, které klíče API jsou nastavené, nikdy však samotné klíče) a úplné protokoly agenta, brány a desktopové aplikace (každý až 512 KB). Protokoly pravděpodobně obsahují části konverzací, výstupy nástrojů a cesty k souborům. Před odesláním Hermes skryje tajné údaje. Balíček mohou zobrazit jen pracovníci Nous a pověření moderátoři Discordu. Po 14 dnech se automaticky smaže.',
    upload: 'Odeslat',
    uploading: 'Odesílání…',
    cancel: 'Zrušit',
    close: 'Zavřít',
    copyLink: 'Kopírovat odkaz',
    uploadIdFallback: id => `Nebyl vrácen odkaz pro zobrazení. Sdělte podpoře ID nahrání ${id}.`,
    doneTitle: 'Diagnostika byla odeslána',
    doneDescription:
      'Balíček byl odeslán soukromě. Sdílejte následující odkaz ve vlákně podpory, aby tým mohl zobrazit protokoly.',
    failedTitle: 'Odeslání se nezdařilo',
    failedHint:
      'Můžete také v terminálu spustit `hermes debug share --nous` nebo pomocí `hermes debug share --local` vypsat zprávu bez odeslání.',
    handoffLead: 'Pokračovat v diskusi:',
    links: {
      github: 'Problémy na GitHubu',
      portal: 'Podpora Nous Portal',
      discord: 'Discord'
    }
  },
  titlebar: {
    hideSidebar: 'Skrýt postranní panel',
    showSidebar: 'Zobrazit postranní panel',
    search: 'Hledat',
    searchTitle: 'Hledat relace, zobrazení a akce',
    swapSidebarSides: 'Prohodit strany postranních panelů',
    hideRightSidebar: 'Skrýt pravý postranní panel',
    showRightSidebar: 'Zobrazit pravý postranní panel',
    unreadSessions: count =>
      count === 1
        ? '1 nepřečtená relace'
        : `${count} ${count >= 2 && count <= 4 ? 'nepřečtené relace' : 'nepřečtených relací'}`,
    muteHaptics: 'Vypnout haptickou odezvu',
    unmuteHaptics: 'Zapnout haptickou odezvu',
    openSettings: 'Otevřít nastavení',
    openStarmap: 'Otevřít graf paměti',
    enterHud: 'Režim HUD',
    exitHud: 'Ukončit režim HUD',
    resetHudLayout: 'Obnovit velikost a polohu HUD',
    layoutEditor: 'Editor rozvržení',
    layoutEditorTitle: mod => `Editor rozvržení — kliknutím s klávesou ${mod} obnovíte rozvržení`
  },
  keybinds: {
    title: 'Klávesové zkratky',
    subtitle: open => `Kliknutím na zkratku ji změníte · ${open} znovu otevře tento panel.`,
    search: 'Hledat zkratky…',
    rebind: 'Změnit zkratku',
    reset: 'Obnovit výchozí',
    resetAll: 'Obnovit vše',
    clear: 'Vymazat',
    pressKey: 'Stiskněte klávesu…',
    set: 'nastavit',
    conflictWith: label => `Používá ji také „${label}“`,
    categories: {
      composer: 'Editor zprávy',
      profiles: 'Profily',
      session: 'Relace',
      navigation: 'Navigace',
      view: 'Zobrazení',
      editor: 'Editor souborů (pevné klávesové zkratky)'
    },
    actions: {
      'keybinds.openPanel': 'Otevřít klávesové zkratky',
      'nav.commandPalette': 'Otevřít paletu příkazů',
      'nav.commandCenter': 'Otevřít centrum příkazů',
      'nav.settings': 'Otevřít nastavení',
      'nav.profiles': 'Otevřít profily',
      'nav.capabilities': 'Otevřít dovednosti',
      'nav.messaging': 'Otevřít zprávy',
      'nav.artifacts': 'Otevřít artefakty',
      'nav.cron': 'Otevřít naplánované úlohy',
      'nav.agents': 'Otevřít agenty',
      'nav.back': 'Zpět',
      'nav.forward': 'Vpřed',
      'session.new': 'Nová relace',
      'session.newTab': 'Nová karta relace',
      'session.newWindow': 'Nové okno',
      'session.next': 'Další relace',
      'session.prev': 'Předchozí relace',
      'session.slot.1': 'Přepnout na nedávnou relaci 1',
      'session.slot.2': 'Přepnout na nedávnou relaci 2',
      'session.slot.3': 'Přepnout na nedávnou relaci 3',
      'session.slot.4': 'Přepnout na nedávnou relaci 4',
      'session.slot.5': 'Přepnout na nedávnou relaci 5',
      'session.slot.6': 'Přepnout na nedávnou relaci 6',
      'session.slot.7': 'Přepnout na nedávnou relaci 7',
      'session.slot.8': 'Přepnout na nedávnou relaci 8',
      'session.slot.9': 'Přepnout na nedávnou relaci 9',
      'session.focusSearch': 'Hledat relace',
      'session.togglePin': 'Připnout nebo odepnout aktuální relaci',
      'session.archive': 'Archivovat aktuální relaci',
      'session.undoArchive': 'Vrátit archivaci',
      'conversation.scrollPageUp': 'Posunout konverzaci o stránku nahoru',
      'conversation.scrollPageDown': 'Posunout konverzaci o stránku dolů',
      'workspace.newWorktree': 'Nový pracovní strom',
      'workspace.openFolder': 'Otevřít složku jako projekt',
      'composer.focus': 'Přejít do editoru zprávy',
      'composer.modelPicker': 'Otevřít výběr modelu',
      'composer.voice': 'Spustit nebo zastavit hlasovou konverzaci',
      'composer.dictate': 'Spustit / zastavit diktování',
      'composer.reasoningUp': 'Zvýšit úroveň uvažování',
      'composer.reasoningDown': 'Snížit úroveň uvažování',
      'view.toggleSidebar': 'Přepnout postranní panel relací',
      'view.cycleSidebarGrouping': 'Přepnout seskupení relací',
      'view.toggleRightSidebar': 'Přepnout pravý postranní panel',
      'view.toggleReview': 'Přepnout panel kontroly',
      'view.toggleStatusbar': 'Přepnout stavový řádek',
      'view.toggleTabStrip': 'Přepnout karty',
      'view.toggleProfileRail': 'Přepnout lištu profilů',
      'view.toggleSimpleMode': 'Přepnout jednoduchý režim',
      'view.showFiles': 'Zobrazit prohlížeč souborů',
      'view.showBrowser': 'Zobrazit / skrýt prohlížeč',
      'view.toggleHud': 'Přepnout režim HUD',
      'hud.snapToPointer': 'Přesunout HUD k ukazateli (globálně, když je HUD otevřený)',
      'view.showTerminal': 'Přepnout terminál',
      'view.newTerminal': 'Nový terminál',
      'view.nextTerminal': 'Další terminál',
      'view.prevTerminal': 'Předchozí terminál',
      'view.closeTerminal': 'Zavřít terminál',
      'view.selectionToComposer': 'Odeslat výběr do editoru zprávy',
      'view.terminalCopy': 'Kopírovat výběr z terminálu',
      'view.terminalPaste': 'Vložit do terminálu',
      'view.closeTab': 'Zavřít kartu',
      'view.reopenTab': 'Znovu otevřít zavřenou kartu',
      'view.flipPanes': 'Prohodit strany postranních panelů',
      'view.findInPage': 'Najít na stránce',
      'view.findNext': 'Najít další shodu',
      'view.findPrevious': 'Najít předchozí shodu',
      'view.editPreview': 'Upravit soubor v náhledu',
      'view.tabSlot.1': 'Přepnout na kartu 1',
      'view.tabSlot.2': 'Přepnout na kartu 2',
      'view.tabSlot.3': 'Přepnout na kartu 3',
      'view.tabSlot.4': 'Přepnout na kartu 4',
      'view.tabSlot.5': 'Přepnout na kartu 5',
      'view.tabSlot.6': 'Přepnout na kartu 6',
      'view.tabSlot.7': 'Přepnout na kartu 7',
      'view.tabSlot.8': 'Přepnout na kartu 8',
      'view.tabSlot.9': 'Přepnout na kartu 9',
      'appearance.toggleMode': 'Přepnout světlý nebo tmavý režim',
      'profile.default': 'Přepnout na výchozí profil',
      'profile.switch.1': 'Přepnout na profil 1',
      'profile.switch.2': 'Přepnout na profil 2',
      'profile.switch.3': 'Přepnout na profil 3',
      'profile.switch.4': 'Přepnout na profil 4',
      'profile.switch.5': 'Přepnout na profil 5',
      'profile.switch.6': 'Přepnout na profil 6',
      'profile.switch.7': 'Přepnout na profil 7',
      'profile.switch.8': 'Přepnout na profil 8',
      'profile.switch.9': 'Přepnout na profil 9',
      'profile.switch.10': 'Přepnout na profil 10',
      'profile.switch.11': 'Přepnout na profil 11',
      'profile.switch.12': 'Přepnout na profil 12',
      'profile.switch.13': 'Přepnout na profil 13',
      'profile.switch.14': 'Přepnout na profil 14',
      'profile.switch.15': 'Přepnout na profil 15',
      'profile.switch.16': 'Přepnout na profil 16',
      'profile.switch.17': 'Přepnout na profil 17',
      'profile.switch.18': 'Přepnout na profil 18',
      'profile.next': 'Další profil',
      'profile.prev': 'Předchozí profil',
      'profile.toggleAll': 'Přepnout zobrazení všech profilů',
      'profile.create': 'Vytvořit profil',
      'agents.new': 'Nový profil (stránka Profily)',
      'composer.send': 'Odeslat zprávu',
      'composer.newline': 'Vložit nový řádek',
      'composer.steer': 'Upravit probíhající tah',
      'composer.queue': 'Zařadit zprávu do fronty',
      'composer.sendQueued': 'Odeslat další tah ve frontě',
      'composer.mention': 'Odkázat na soubory, složky nebo URL',
      'composer.slash': 'Paleta lomítkových příkazů',
      'composer.help': 'Rychlá nápověda',
      'composer.history': 'Procházet místní nabídku nebo historii',
      'composer.cancel': 'Zavřít místní nabídku nebo zrušit běh',
      'editor.cancel': 'Zrušit úpravy',
      'editor.comment': 'Přidat nebo odebrat komentář na řádcích',
      'editor.deleteLine': 'Smazat řádek',
      'editor.indent': 'Zvětšit odsazení řádků',
      'editor.moveLine': 'Přesunout řádek nahoru nebo dolů',
      'editor.outdent': 'Zmenšit odsazení řádků',
      'editor.redo': 'Znovu',
      'editor.save': 'Uložit soubor',
      'editor.undo': 'Zpět'
    }
  },
  findInPage: { next: 'Další výskyt', previous: 'Předchozí výskyt' },
  language: {
    label: 'Jazyk',
    description: 'Vyberte jazyk rozhraní aplikace.',
    saving: 'Ukládání jazyka…',
    saveError: 'Změna jazyka se nezdařila',
    switchTo: 'Přepnout jazyk',
    searchPlaceholder: 'Hledat jazyky…',
    noResults: 'Nebyly nalezeny žádné jazyky'
  },
  settings: {
    subpages: {
      appearanceTheme: 'Motiv',
      appearanceTypography: 'Typografie',
      appearanceWindowLayout: 'Okno a rozvržení',
      appearanceChatDisplay: 'Zobrazení chatu',
      appearancePet: 'Mazlíček',
      appearanceGeneral: 'Obecné',
      modelMain: 'Hlavní model',
      modelAuxiliary: 'Pomocné modely',
      modelMoa: 'Směs agentů',
      modelFallbacks: 'Záložní modely',
      chatBehavior: 'Chování',
      chatAttachments: 'Přílohy',
      workspaceProjects: 'Projekty a vyhledávání',
      workspaceShell: 'Prostředí shellu',
      workspaceFiles: 'Soubory a spouštění',
      safetyApprovals: 'Schválení',
      safetyPrivacy: 'Soukromí a síť',
      safetyCheckpoints: 'Kontrolní body',
      browserProfile: 'Profil prohlížeče',
      browserNetwork: 'Místní a privátní adresy URL',
      memoryPersistent: 'Trvalá paměť',
      memoryContext: 'Kontext a komprese',
      voiceConversation: 'Hlasová konverzace',
      voiceTranscription: 'Převod řeči na text',
      voiceSpeech: 'Převod textu na řeč',
      advancedRuntime: 'Limity agenta',
      advancedTools: 'Přístup k nástrojům',
      advancedTerminal: 'Backend terminálu',
      advancedOutput: 'Limity výstupu',
      advancedDelegation: 'Dílčí agenti',
      advancedDesktop: 'Desktop a spouštění',
      gatewayConnection: 'Hlavní brána',
      gatewayDevices: 'Uložená připojení',
      gatewayManagedUpdates: 'Vzdálené aktualizace',
      gatewayManagedUpdatesUnavailable:
        'Vzdálené aktualizace vyžadují desktopovou verzi s podporou spravovaných aktualizací přes SSH.',
      gatewayManagedUpdatesEmpty:
        'Chcete-li zde spravovat aktualizace, přidejte připojení SSH v části Uložená připojení.',
      keyboardShortcuts: 'Klávesové zkratky',
      hudGesture: 'Gesto HUD',
      screenCapture: 'Snímání obrazovky',
      notificationAlerts: 'Upozornění na ploše',
      notificationSounds: 'Zvuky',
      archivedSessions: 'Archivace a uchovávání',
      defaultDirectory: 'Výchozí složka projektu',
      vaultCredentials: 'Uložené přihlašovací údaje',
      vaultSources: 'Správci hesel',
      appUpdates: 'Aktualizace verze',
      uninstall: 'Odinstalovat',
      billingOverview: 'Přehled',
      billingPlans: 'Tarify'
    },
    closeSettings: 'Zavřít nastavení',
    exportConfig: 'Exportovat konfiguraci',
    importConfig: 'Importovat konfiguraci',
    resetToDefaults: 'Obnovit výchozí nastavení',
    resetConfirm: 'Obnovit všechna nastavení Hermes na výchozí hodnoty?',
    exportFailed: 'Export se nezdařil',
    resetFailed: 'Obnovení se nezdařilo',
    pluginPages: {
      blurb:
        'Volby, které přidávají nainstalované pluginy. Každý plugin má vlastní stránku a některé pod ní přidávají další.',
      empty: 'Zatím žádný plugin nemá nastavení.',
      manage: 'Spravovat pluginy',
      agentSettings: 'Nastavení agenta',
      pageCount: n => (n === 1 ? '1 stránka' : n >= 2 && n <= 4 ? `${n} stránky` : `${n} stránek`),
      missing: 'Tento plugin nemá stránku nastavení. Může být vypnutý nebo odinstalovaný.'
    },
    nav: {
      providers: 'Poskytovatelé',
      providerAccounts: 'Účty',
      providerApiKeys: 'Klíče API',
      providerCustomEndpoints: 'Vlastní koncové body',
      providerLocalModels: 'Místní modely',
      gateway: 'Brány',
      apiKeys: 'Nástroje a klíče',
      keybinds: 'Klávesové zkratky',
      keysTools: 'Nástroje',
      keysSettings: 'Nastavení',
      keysCustom: 'Vlastní',
      mcp: 'MCP',
      archivedChats: 'Archivované chaty',
      sessions: 'Relace',
      usage: 'Využití',
      system: 'Systém',
      backup: 'Záloha a přenos',
      backupOnly: 'Záloha',
      about: 'O aplikaci',
      billing: 'Fakturace',
      notifications: 'Oznámení',
      vault: 'Hesla a přihlášení',
      plugins: 'Pluginy'
    },
    plugins: {
      title: 'Pluginy pro Desktop',
      openFolder: 'Otevřít složku desktopových pluginů',
      rescan: 'Znovu prohledat',
      reveal: 'Zobrazit ve správci souborů',
      failed: 'selhalo',
      kinds: {
        bundled: 'dodané s aplikací',
        disk: 'na disku',
        runtime: 'za běhu'
      },
      installModal: {
        runInBackground: 'Spustit na pozadí',
        installFromGit: 'Instalovat z Gitu',
        reviewRepository: 'Zkontrolovat repozitář',
        repoPlaceholder: 'https://github.com/owner/repo',
        title: 'Nainstalovat plugin',
        description: 'Před instalací si prohlédněte obsah tohoto repozitáře.',
        repoLabel: 'Repozitář',
        verified: 'Ověřeno',
        unverified: 'Neověřeno',
        reviewedByNous: 'Zkontrolováno Nous.',
        installsAndEnables: profile => `Nainstaluje pro profil ${profile} a hned zapne.`,
        installsOnly: profile => `Nainstaluje pro profil ${profile}.`,
        advanced: 'Pokročilé',
        versionLabel: 'Verze',
        reviewedPin: sha => (sha ? `Zkontrolovaný pin ${sha}` : 'Zkontrolovaný pin'),
        latestCommit: 'Nejnovější commit',
        sourceMoved: sha =>
          sha
            ? `Repozitář se od vaší kontroly změnil. Před instalací si prohlédněte novou verzi (commit ${sha}).`
            : 'Repozitář se od vaší kontroly změnil. Načítám novou verzi…',
        legacyBackendConfirm:
          'Tento backend je starší než aplikace, takže nemůže zaručit, že se nainstaluje právě verze, kterou jste zkontrolovali: pokud se repozitář mezitím změnil, nainstaluje se novější verze. Aktualizujte backend a tato záruka bude platit.',
        installAnyway: 'Přesto nainstalovat',
        partialInstall: sha =>
          sha
            ? `Je nainstalovaná jen část tohoto pluginu: část pro agenta je na commitu ${sha}, ale desktopová část nemohla následovat, protože se repozitář od vaší kontroly změnil. Zapněte Vynutit přeinstalaci v Pokročilém nastavení, aby se obě části nahradily zobrazenou verzí, nebo zrušte a zůstane jen část pro agenta.`
            : 'Je nainstalovaná jen část tohoto pluginu: část pro agenta je nainstalovaná, ale desktopová část nemohla následovat, protože se repozitář od vaší kontroly změnil. Zapněte Vynutit přeinstalaci v Pokročilém nastavení, aby se obě části nahradily zobrazenou verzí, nebo zrušte a zůstane jen část pro agenta.',
        nothingToInstall: 'Tento balíček tu nemá co nainstalovat.',
        includesHeading: 'Tento balíček obsahuje',
        agentLabel: 'Plugin agenta',
        desktopLabel: 'Uživatelské rozhraní Desktopu',
        profileLabel: 'Nainstalovat pro profil',
        agentTargetLocal: (profile, dir) => `Nainstaluje se do backendu profilu ${profile} (${dir})`,
        agentTargetRemote: profile => `Nainstaluje se do připojeného backendu ${profile}`,
        toolsConnected: n => (n === 1 ? 'Připojen 1 nástroj' : `Připojeno nástrojů: ${n}`),
        skillsReady: names =>
          names.length === 1 ? `Dovednost ${names[0]} je připravena` : `Připraveno dovedností: ${names.length}`,
        nextChat: 'další nástroje budou dostupné v příštím chatu',
        serverNotConnected: (server, reason) => `Server MCP ${server} není připojen${reason ? `: ${reason}` : '.'}`,
        missingEnvAction: 'Nastavit',
        alreadyInstalled: name => `${name} už je nainstalován.`,
        desktopTarget: 'Nainstaluje se do místní složky desktop-plugins této aplikace',
        desktopTargetFromPackage: 'Načteno do této aplikace z výše uvedeného balíčku — stejné pro všechny profily',
        desktopOnlyNote: 'Balíčky pouze pro Desktop neinstalují plugin agenta do backendu.',
        insecureWarning:
          'Tato URL používá nezabezpečené nebo místní schéma. Pro produkční instalace použijte raději https:// nebo git@.',
        securityIntro:
          'Instalujte pouze ze zdrojů, kterým důvěřujete — pokud chcete zjistit, co bude přidáno, prohlédněte si níže uvedený repozitář.',
        sourceHeading: 'Zdrojový kód',
        viewRepository: 'Zobrazit repozitář',
        viewPluginFiles: 'Zobrazit soubory pluginu',
        enableAgent: 'Po instalaci povolit plugin agenta',
        forceReinstall: 'Vynutit přeinstalaci (nahradit, pokud je již nainstalován)',
        pinToCommit: 'Připnout ke commitu (volitelné)',
        pinToCommitPlaceholder: 'Úplný 40znakový SHA commitu',
        pinToCommitHint:
          'Každý, kdo nainstaluje tento SHA, získá stejný kód; plugin pak odmítne aktualizace, dokud nebude připnut jinam. Chcete-li nejnovější commit, ponechte pole prázdné.',
        pinToCommitInvalid: 'Je vyžadován úplný 40znakový SHA commitu (větve ani značky nejsou přijímány).',
        install: 'Nainstalovat',
        installing: 'Instaluje se…',
        probing: 'Kontroluje se repozitář…',
        probeUnavailable: 'Kontrola pluginu není v tomto prostředí dostupná.',
        desktopUnavailable: 'Instalace pluginů pro Desktop není v tomto prostředí dostupná.',
        selectComponent: 'Vyberte alespoň jednu komponentu k instalaci.',
        agentSuccess: name => `Plugin agenta ${name} byl nainstalován`,
        desktopSuccess: name => `Plugin pro Desktop ${name} byl nainstalován`,
        agentFailed: 'Instalace pluginu agenta se nezdařila',
        installUncertain:
          'Hermes přestal čekat na výsledek instalace, ale plugin se možná stále instaluje. Zavřete toto okno a před dalším pokusem o instalaci použijte v Pluginech možnost Znovu prohledat.',
        desktopFailed: 'Instalace pluginu pro Desktop se nezdařila',
        missingEnv: (name, vars) =>
          `${name} je nainstalovaný, ale před použitím potřebuje klíč: ${vars}. Přidejte ho teď, jinak nástroje pluginu selžou.`
      }
    },
    vault: {
      title: 'Hesla a přihlášení',
      blurb:
        'Řekněte „přihlas se na GitHub“ a agent se přihlásí za vás. Při prvním setkání s přihlašovací stránkou si přímo tam vyžádá údaje; příště už vše proběhne automaticky. Hesla jsou v tomto počítači šifrovaná a vyplňují se přímo do stránky — model je nikdy neuvidí.',
      count: n => `Uloženo: ${n}`,
      loadFailed: 'Položky trezoru se nepodařilo načíst',
      empty: 'Zatím není nic uloženo',
      emptyDesc:
        'Nemusíte sem nic přidávat. Požádejte agenta, aby se přihlásil na web, a on si jednorázově vyžádá přihlašovací údaje přímo na místě. Chcete-li je zadat předem, použijte Přidat.',
      add: 'Přidat',
      addTitle: 'Přidat přihlášení, kartu nebo adresu',
      addDescription: 'Údaje se v tomto počítači uloží zašifrovaně. Agent heslo nikdy neuvidí.',
      added: 'Uloženo.',
      adding: 'Ukládání…',
      addConfirm: 'Uložit',
      kindField: 'Druh',
      kinds: {
        login: 'Přihlášení',
        payment: 'Platební karta',
        address: 'Adresa'
      },
      labelField: 'Název',
      labelPlaceholder: 'např. pracovní účet GitHub',
      labelRequired: 'Název je povinný.',
      originField: 'Adresa webu',
      originPlaceholder: 'https://github.com',
      originPlaceholderCheckout: 'https://shop.example.com',
      originInvalid: 'Zadejte platnou adresu URL, například https://example.com.',
      identifierTypeField: 'Typ identifikátoru',
      identifierTypes: {
        email: 'E-mail',
        phone: 'Telefon',
        username: 'Uživatelské jméno'
      },
      identifierField: 'Identifikátor',
      identifierShown: identifier => identifier,
      passwordField: 'Heslo',
      loginFieldsRequired: 'Identifikátor a heslo jsou povinné.',
      cardNumberField: 'Číslo karty',
      cardNameField: 'Jméno na kartě',
      expMonthField: 'Měsíc platnosti',
      expYearField: 'Rok platnosti',
      cvcField: 'CVC',
      postalField: 'PSČ',
      addressLine1Field: 'Adresa – řádek 1',
      addressLine2Field: 'Adresa – řádek 2',
      cityField: 'Město',
      stateField: 'Stát / region',
      countryField: 'Země',
      optional: '(volitelné)',
      createdOn: date => `Přidáno ${date}`,
      deleteAction: 'Odebrat uloženou položku',
      editAction: 'Upravit uloženou položku',
      editTitle: 'Upravit uloženou položku',
      editDescription:
        'Uložená tajemství se už nikdy nezobrazují. Nechte pole tajemství prázdné, pokud chcete zachovat uloženou hodnotu.',
      editConfirm: 'Uložit změny',
      saving: 'Ukládání…',
      updated: 'Uložená položka aktualizována',
      keepSecretPlaceholder: 'Ponechat prázdné',
      editOutdated: 'Tato položka se změnila. Zavřete ji a otevřete znovu, ať upravíte nejnovější verzi.',
      editUnsupported:
        'Tato verze Hermesu zatím neumí upravovat uložené položky. Aktualizujte Hermes nebo položku smažte a znovu přidejte.',
      otpField: 'Klíč autentizátoru',
      otpPlaceholder: 'Tajný klíč Base32 nebo odkaz otpauth://',
      otpHint: '„Nastavovací klíč“, který web zobrazí při zapnutí 2FA. Po jeho uložení si Hermes generuje kódy sám.',
      twoFactorBadge: 'Automatické 2FA',
      deleteTitle: 'Smazat tuto položku?',
      deleteDescription: label => `Položka „${label}“ bude odstraněna. Tuto akci nelze vrátit zpět.`,
      deleteConfirm: 'Odstranit',
      sources: {
        title: 'Správci hesel',
        blurb:
          'Nainstalovaní správci hesel se rozpoznají automaticky. Když z nich agent poprvé potřebuje přihlášení, požádá vás o odemknutí (jednou za relaci); v paměti zůstane pouze token relace a agent nikdy neuvidí hlavní heslo ani přihlašovací údaje.',
        toggleFailed: 'Správce hesel se nepodařilo aktualizovat',
        notInstalled: name =>
          `Nebyl rozpoznán. Nainstalujte nástroj ${name} pro příkazový řádek a přihlaste se v něm; Hermes jej automaticky rozpozná.`,
        disabledDesc: 'Rozpoznán, ale pro Hermes vypnut.',
        lockedDesc: 'Rozpoznán. Agent vás při potřebě přihlášení požádá o odemknutí, případně jej odemkněte nyní.',
        unlockedDesc:
          'Zůstává odemčené, dokud nezvolíte Zamknout nebo dokud se Hermes neukončí, aby plánované úlohy a chaty měly dál přístup. Interaktivní relace 1Password mohou vypršet dříve.',
        statusLocked: 'Zamčeno',
        statusNotDetected: 'Nerozpoznáno',
        statusOff: 'Vypnuto',
        statusUnlocked: 'Odemčeno',
        unlock: 'Odemknout',
        unlocking: 'Odemykání…',
        lock: 'Zamknout',
        unlocked: name => `${name} je pro tuto relaci odemčen.`,
        unlockTitle: name => `Odemknout ${name}`,
        unlockDescription:
          'Zadejte hlavní heslo. Předá se správci hesel v tomto počítači a poté se zahodí — nikdy se neukládá, nezapisuje do protokolu ani nezobrazuje agentovi.',
        masterPasswordPlaceholder: 'Hlavní heslo'
      }
    },
    notifications: {
      title: 'Oznámení',
      intro: 'Oznámení operačního systému (nikoli oznámení v aplikaci). Pro každé zařízení zvlášť.',
      enableAll: 'Povolit oznámení',
      enableAllDesc: 'Vypnutím ztišíte všechna níže uvedená oznámení.',
      focusedHint: 'Upozornění na dokončení se zobrazí pouze tehdy, když je Hermes na pozadí.',
      kinds: {
        approval: {
          label: 'Vyžadováno schválení',
          description: 'Příkaz čeká, až jej schválíte, nebo odmítnete.'
        },
        input: {
          label: 'Vyžadován vstup',
          description: 'Hermes položil otázku nebo potřebuje heslo či tajný údaj.'
        },
        turnDone: {
          label: 'Odpověď je připravena',
          description: 'Tah byl dokončen, když byl Hermes na pozadí.'
        },
        turnError: {
          label: 'Tah se nezdařil',
          description: 'Chyba tahu běžícího na pozadí.'
        },
        backgroundDone: {
          label: 'Úloha na pozadí dokončena',
          description: 'Příkaz terminálu běžící na pozadí byl dokončen.'
        },
        inbox: {
          label: 'Výsledky plánovaných úloh',
          description: 'Plánovaná úloha skončila a její výsledek je v Inboxu.'
        },
        credits: {
          label: 'Upozornění na kredity',
          description: 'Přístup ke kreditům byl pozastaven nebo obnoven.'
        },
        plugin: {
          label: 'Oznámení pluginů',
          description: 'Plugin pro Desktop odeslal oznámení, když byl Hermes na pozadí.'
        }
      },
      browserPermission: {
        title: 'Upozornění prohlížeče',
        allow: 'Povolit',
        states: {
          default:
            'Zobrazovat upozornění z tohoto prohlížeče, i když je karta na pozadí. Dokud to nepovolíte, bliká jen titulek karty.',
          granted: 'Povoleno. Upozornění se zobrazují, když je karta na pozadí; bliká i titulek karty.',
          denied: 'Zablokováno v nastavení stránek tohoto prohlížeče. Titulek karty přesto bliká.',
          insecure: 'Vyžaduje HTTPS, například Tailscale serve. Přes obyčejné HTTP bliká jen titulek karty.',
          unsupported: 'Tento prohlížeč neumí zobrazovat upozornění. Titulek karty přesto bliká.'
        }
      },
      phonePresence: {
        title: 'Tento počítač pro oznámení do telefonu',
        description:
          'Co toto okno sděluje Hermesovi o tom, že jste právě u počítače. Co s tím plugin pro oznámení do telefonu udělá, určuje on sám.',
        unsupported: 'Oznámení do telefonu nejsou aktivitou na tomto backendu ovlivněna.',
        disconnected: 'Nepřipojeno.',
        watchingComputer: time =>
          `Dokud je v tomto okně otevřená konverzace, Hermes se dozvídá, kdy jste tento počítač naposledy použili. Poslední vstup před ${time}.`,
        watchingWindow: time =>
          `Dokud je v tomto okně otevřená konverzace, Hermes se dozvídá, kdy jste toto okno naposledy použili. Poslední vstup před ${time}.`,
        watchingWindowNoInput:
          'Dokud je v tomto okně otevřená konverzace, Hermes se dozvídá, kdy jste toto okno naposledy použili. Zatím nebyl zaznamenán žádný vstup.'
      },
      test: 'Odeslat zkušební oznámení',
      testTitle: 'Hermes',
      testBody: 'Oznámení fungují.',
      testSent:
        'Test byl odeslán. Pokud se nic nezobrazí, zkontrolujte oprávnění k oznámením operačního systému a režim Soustředění nebo Nerušit.',
      testUnsupported: 'Tento systém nepodporuje nativní oznámení.',
      muteSoundsTitle: 'Ztlumit zvuky rozhraní',
      muteSoundsDesc:
        'Vypne zvuky automatického dokončení, probouzecího slova a přemýšlení, haptickou odezvu i zvuky systémových oznámení. Ukázky zvuků a mluvené odpovědi se přehrávají dál.',
      completionSoundTitle: 'Zvuk dokončení',
      completionSoundDesc: 'Přehraje se po dokončení tahu agenta. Zde vyberte předvolbu a přehrajte si náhled.',
      completionSoundPreview: 'Náhled',
      completionSoundVolumeTitle: 'Hlasitost zvuku dokončení',
      completionSoundVolumeDesc: 'Nastaví, jak hlasitě se přehraje zvuk na konci tahu.'
    },
    sections: {
      model: 'Model',
      chat: 'Chat',
      appearance: 'Vzhled',
      workspace: 'Pracovní prostor',
      safety: 'Bezpečnost',
      memory: 'Paměť a kontext',
      voice: 'Hlas',
      advanced: 'Pokročilé'
    },
    searchPlaceholder: {
      about: 'O aplikaci Hermes Desktop',
      config: 'Hledat v nastavení…',
      gateway: 'Připojení k bráně…',
      keys: 'Hledat klíče API…',
      mcp: 'Hledat servery MCP…',
      sessions: 'Hledat archivované relace…'
    },
    modeOptions: {
      light: { label: 'Světlý', description: 'Světlé plochy aplikace' },
      dark: {
        label: 'Tmavý',
        description: 'Pracovní prostor s nízkým oslněním'
      },
      system: {
        label: 'Systémový',
        description: 'Řídit se vzhledem operačního systému'
      }
    },
    appearance: {
      redesign: {
        toolViewTitle: 'Volání nástrojů',
        toolViewDesc: 'Jednoduchý režim skrývá surová data nástrojů; Technický zobrazuje celý vstup i výstup.',
        product: 'Jednoduchý',
        introSplashTitle: 'Uvítací obrazovka',
        embedsTitle: 'Náhledy odkazů'
      },
      chatTextScaleTitle: 'Velikost textu chatu',
      chatTextScaleDesc:
        'Mění velikost textu konverzace a editoru zpráv vzhledem k měřítku rozhraní. Postranní panely a ovládací prvky zůstávají stejně velké.',
      title: 'Vzhled',
      intro: 'Pouze pro Desktop. Režim určuje jas, motiv barevnou paletu a vzhled chatu.',
      colorMode: 'Barevný režim',
      colorModeDesc: 'Vyberte pevný režim, nebo nechte Hermes řídit se nastavením systému.',
      toolViewTitle: 'Zobrazení volání nástrojů',
      toolViewDesc:
        'Režim „Produktový“ skrývá nezpracovaná data nástrojů; režim „Technický“ zobrazuje úplné vstupy a výstupy.',
      hideCodeDiffsTitle: 'Skrýt rozdíly v kódu',
      hideCodeDiffsDesc:
        'Zobrazovat úpravy souborů jako řádky nástrojů s počtem přidaných a odebraných řádků, bez samotného kódu.',
      hideThreadTimelineTitle: 'Skrýt časové osy vláken',
      hideThreadTimelineDesc: 'Skrýt navigační pruhy podél pravého okraje jednotlivých konverzací.',
      reasoningCollapsedTitle: 'Ve výchozím nastavení sbalit uvažování',
      reasoningCollapsedDesc: 'Průběžné uvažování zůstane dostupné, ale nerozbalí se, dokud je neotevřete.',
      uiScaleTitle: 'Měřítko rozhraní',
      uiScaleDesc: percent =>
        `Mění velikost textu a ovládacích prvků v celé aplikaci. Fungují také klávesové zkratky Cmd/Ctrl spolu s +, − a 0. Aktuálně: ${percent} %.`,
      sessionDensityTitle: 'Hustota seznamu relací',
      sessionDensityDesc: 'Určuje, kolik kontextu se zobrazí pod názvy relací v postranním panelu.',
      sessionDensityCompact: 'Kompaktní',
      sessionDensityComfortable: 'Pohodlná',
      sessionDensityDetailed: 'Podrobná',
      tabStripTitle: 'Pruh karet',
      tabStripDesc:
        'Zobrazit karty nad zónou. U jediného panelu se automaticky skryjí, pokud není otevřen jiný chat nebo dlaždicová zóna.',
      tabStripAuto: 'Automaticky',
      tabStripAlways: 'Vždy',
      tabStripNever: 'Nikdy',
      appActionsTitle: 'Akce aplikace',
      appActionsDesc:
        'Umístění položek Nastavení, Rozvržení a HUD v titulním pruhu. Pravá strana ponechá vlevo místo pro karty.',
      appActionsLeft: 'Vlevo',
      appActionsRight: 'Vpravo',
      terminalFontTitle: 'Písmo terminálu',
      terminalFontDesc:
        'Vyberte nainstalované písmo pro terminály Desktopu. Nerd Fonts zobrazují Powerlevel10k a ikony shellu; ponecháte-li pole prázdné, použije se přibalené písmo JetBrains Mono.',
      terminalFontPlaceholder: 'MesloLGS NF nebo seznam písem CSS',
      terminalFontPreview: 'Náhled znaků',
      terminalFontReset: 'Použít výchozí',
      chatFontTitle: 'Písmo chatu',
      chatFontDesc:
        'Vyberte nainstalované písmo pro chat i zbytek aplikace. Hodí se například lépe čitelné písmo OpenDyslexic; ponecháte-li pole prázdné, použije se písmo motivu.',
      chatFontPlaceholder: 'OpenDyslexic nebo seznam písem CSS',
      chatFontPreview: 'Náhled',
      chatFontSample: 'Příliš žluťoučký kůň úpěl ďábelské ódy. 0123456789',
      chatFontReset: 'Použít písmo motivu',
      translucencyTitle: 'Průhlednost okna',
      translucencyDesc:
        'Plocha bude viditelná skrz celé okno, včetně textu. Nastavuje se zvlášť pro světlý a tmavý režim.',
      translucencyGlassDesc:
        'Matné sklo zobrazí plochu s plynulým rozostřením, zatímco text zůstane ostrý. Nastavuje se zvlášť pro světlý a tmavý režim.',
      translucencyModeClear: 'Čiré',
      translucencyModeGlass: 'Sklo',
      translucencyTintTitle: 'Odstín',
      translucencyFadeTitle: 'Útlum',
      translucencyFrostTitle: 'Rozostření',
      translucencyFrost: {
        'under-window': 'Silné',
        popover: 'Jemné',
        titlebar: 'Světlé',
        header: 'Výrazné'
      },
      translucencyScopeTitle: 'Oblast',
      translucencyScope: {
        window: 'Celé okno',
        sidebar: 'Pouze postranní panel'
      },
      backdropTitle: 'Pozadí chatu',
      backdropDesc: 'Jemný obrázek sochy za konverzací.',
      edgeHoverRevealTitle: 'Zobrazovat skryté panely při najetí na okraj okna',
      edgeHoverRevealDesc:
        'Když kurzorem narazíte na okraj okna, vysune se skrytý postranní panel nebo panel souborů. Vypnuto je nechá zavřené, dokud nepoužijete jejich přepínač nebo zkratku.',
      composerAutopredictTitle: 'Návrhy v editoru',
      composerAutopredictDesc:
        'Zobrazovat během psaní vložené návrhy doplnění (šedý text) z minulých promptů a návrhy další zprávy.',
      userBubbleTitle: 'Bublina zprávy',
      userBubbleDesc: 'Průhlednost vašich vlastních zpráv. Při 0 jsou plné, při 100 zůstane pouze obrys.',
      textDirectionTitle: 'Směr textu',
      textDirectionDesc:
        'Jak chatové zprávy a editor určují směr textu. Automaticky se řídí prvním písmenem odstavce; při chybném zarovnání smíšeného textu zvolte pevný směr. Kód zůstává vždy zleva doprava.',
      textDirection: {
        auto: 'Automaticky',
        rtl: 'Zprava doleva',
        ltr: 'Zleva doprava'
      },
      introSplashTitle: 'Úvodní obrazovka',
      introSplashDesc: 'Logo a výzva zobrazené v prázdném chatu.',
      modelPricingTitle: 'Ceny modelů',
      modelPricingDesc: 'Zobrazovat ceny vstupu, výstupu a čtení z cache za milion tokenů ve výběru modelu.',
      reactionsTitle: 'Reakce na zprávy',
      reactionsDesc: 'Emoji reakce ve stylu iMessage — na zprávy můžete reagovat vy i Hermes.',
      tipsTitle: 'Tipy v aplikaci',
      tipsDesc:
        'Občasné tipy aplikace a Hermesu. Každý se zobrazí pouze jednou. Po prvních 30 dnech se automaticky vypnou; můžete je znovu zapnout.',
      tipsReset: count => `Znovu zobrazit ${count} ${count === 1 ? 'tip' : count >= 2 && count <= 4 ? 'tipy' : 'tipů'}`,
      toursTitle: 'Prohlídky s průvodcem',
      toursDesc:
        'Hermes při provázení aplikací zvýrazní jednotlivé kroky. Po prvních 30 dnech se funkce automaticky vypne; můžete ji znovu zapnout.',
      composerPopoutTitle: 'Plovoucí editor zprávy',
      composerPopoutDesc:
        'Povolit vytažení editoru zprávy z doku. Když je tato možnost vypnutá, editor zůstane ukotvený dole.',
      fileBrowserTitle: 'Prohlížeč souborů',
      fileBrowserDesc:
        'Zobrazit prohlížeč souborů vedle chatu, když je otevřený pracovní prostor. Přepínač v záhlaví okna to také mění.',
      vibeHeartsTitle: 'Plovoucí srdce',
      vibeHeartsDesc:
        'Plovoucí srdce se zobrazí, když poděkujete, napíšete „ily“, „good bot“ nebo odešlete srdce. Tato funkce je oddělená od reakcí na zprávy.',
      embedsTitle: 'Vložené náhledy',
      embedsDesc:
        'Bohaté náhledy se načítají ze služeb třetích stran (YouTube, X, …). Volba Zeptat se zobrazí zástupný prvek, dokud každý náhled nepovolíte; Vždy je načte automaticky; Vypnuto ponechá obyčejné odkazy.',
      embedsAsk: 'Zeptat se',
      embedsAlways: 'Vždy',
      embedsOff: 'Vypnuto',
      embedsReset: count =>
        `Resetovat ${count} ${count === 1 ? 'povolenou službu' : count >= 2 && count <= 4 ? 'povolené služby' : 'povolených služeb'}`,
      resumeLastSessionTitle: 'Po spuštění znovu otevřít poslední chat',
      resumeLastSessionDesc:
        'Je-li zapnuto, aplikace po novém spuštění otevře poslední chat. Vypnutím bude vždy začínat novým chatem.',
      product: 'Produktový',
      productDesc: 'Srozumitelně podaná aktivita nástrojů se stručnými souhrny.',
      technical: 'Technický',
      technicalDesc: 'Zahrnout nezpracované argumenty a výsledky nástrojů i podrobnosti nízké úrovně.',
      themeTitle: 'Motiv',
      themeDesc: 'Pouze palety Desktopu. Vybraný režim se použije nad motivem.',
      themeSearchPlaceholder: 'Hledat ve vašich motivech nebo na VS Code Marketplace…',
      themeProfileNote: profile => `Uloženo pro profil ${profile} — každý profil má vlastní motiv.`,
      installTitle: 'Nainstalovat z VS Code',
      installDesc:
        'Vložte ID rozšíření z Marketplace (například dracula-theme.theme-dracula) a převeďte jeho barevný motiv na paletu Desktopu.',
      installPlaceholder: 'publisher.extension',
      installButton: 'Nainstalovat',
      installing: 'Instalace…',
      installError: 'Motiv se nepodařilo nainstalovat.',
      installed: name => `Motiv „${name}“ byl nainstalován.`,
      removeTheme: 'Odebrat motiv',
      importedBadge: 'Importovaný',
      pet: {
        title: 'Mazlíček',
        intro:
          'Adoptujte animovaného maskota z Petdexu, který se pohybuje nad aplikací a reaguje na činnost Hermes. Běhá při používání nástrojů, oslavuje úspěch a smutní při chybě.',
        restartHint:
          'Mazlíčci vyžadují rychlý restart, protože spuštěná aplikace byla otevřena před přidáním této funkce. Ukončete a znovu spusťte Hermes a vraťte se sem.',
        scaleTitle: 'Velikost',
        scaleDesc: 'Změnit velikost plovoucího maskota. Nastavení se všude projeví okamžitě.',
        roamTitle: 'Volný pohyb',
        roamDesc: 'Při nečinnosti se může mazlíček sám pohybovat po okně.',
        chooseTitle: 'Vybrat mazlíčka',
        chooseDesc: 'Výběrem se mazlíček v případě potřeby nainstaluje a aktivuje.',
        searchPlaceholder: 'Hledat mazlíčky…',
        unreachable: 'Galerii Petdex se nepodařilo načíst. Zkontrolujte připojení a znovu otevřete tuto stránku.',
        noMatch: query => `Dotazu „${query}“ neodpovídá žádný mazlíček.`,
        installedTag: 'nainstalovaný',
        generatedTag: 'Vygenerovaný',
        countCapped: (cap, total) => `Zobrazeno ${cap} z ${total} — zadáním textu seznam zúžíte.`,
        count: n => `${n} ${n === 1 ? 'mazlíček' : n >= 2 && n <= 4 ? 'mazlíčci' : 'mazlíčků'}.`,
        uninstall: name => `Odinstalovat ${name}`,
        delete: name => `Odstranit ${name}`,
        deleteTitle: name => `Odstranit ${name}?`,
        deleteBody: 'Mazlíček bude trvale odstraněn a nebude možné jej znovu nainstalovat.',
        deleteConfirm: 'Odstranit',
        rename: name => `Přejmenovat ${name}`,
        renameTitle: 'Přejmenovat mazlíčka',
        renamePlaceholder: 'Jméno mazlíčka',
        renameSave: 'Uložit',
        exportPet: name => `Exportovat ${name}`,
        adoptFailed: slug => `Mazlíčka ${slug} se nepodařilo adoptovat`,
        uninstallFailed: slug => `Mazlíčka ${slug} se nepodařilo odinstalovat`,
        renameFailed: slug => `Mazlíčka ${slug} se nepodařilo přejmenovat`,
        exportFailed: slug => `Mazlíčka ${slug} se nepodařilo exportovat`,
        noneAvailable: 'Momentálně není k dispozici žádný mazlíček, kterého by bylo možné zapnout.',
        turnOnFailed: 'Mazlíčka se nepodařilo zapnout.',
        turnOffFailed: 'Mazlíčka se nepodařilo vypnout.'
      }
    },
    fieldLabels: defineFieldCopy({
      model: 'Výchozí model',
      modelContextLength: 'Kontextové okno hlavního modelu (přepsání)',
      fallbackProviders: 'Záložní modely',
      toolsets: 'Povolené sady nástrojů',
      timezone: 'Časové pásmo',
      'display.personality': 'Osobnost',
      'display.showReasoning': 'Bloky uvažování',
      'desktop.repoScanEnabled': 'Automatické vyhledávání repozitářů',
      'desktop.repoScanRoots': 'Kořenové složky pro vyhledávání repozitářů',
      'desktop.repoScanExcludePaths': 'Vyloučené cesty repozitářů',
      'agent.maxTurns': 'Maximální počet kroků agenta',
      'agent.imageInputMode': 'Obrázkové přílohy',
      'agent.apiMaxRetries': 'Opakování požadavků API',
      'agent.serviceTier': 'Úroveň služby',
      'agent.toolUseEnforcement': 'Vynucení používání nástrojů',
      'terminal.cwd': 'Pracovní složka',
      'terminal.backend': 'Backend pro spouštění',
      'terminal.timeout': 'Časový limit příkazu',
      'terminal.persistentShell': 'Trvalý shell',
      'terminal.envPassthrough': 'Předávání proměnných prostředí',
      'terminal.dockerImage': 'Obraz Dockeru',
      'terminal.singularityImage': 'Obraz Singularity',
      'terminal.modalImage': 'Obraz Modal',
      'terminal.daytonaImage': 'Obraz Daytona',
      fileReadMaxChars: 'Limit čtení souborů',
      'toolOutput.maxBytes': 'Limit výstupu terminálu',
      'toolOutput.maxLines': 'Limit řádků souboru',
      'toolOutput.maxLineLength': 'Limit délky řádku',
      'codeExecution.mode': 'Režim spouštění kódu',
      'approvals.mode': 'Režim schvalování',
      'approvals.timeout': 'Časový limit schválení',
      'approvals.mcpReloadConfirm': 'Potvrzovat opětovné načtení MCP',
      commandAllowlist: 'Seznam povolených příkazů',
      'security.redactSecrets': 'Skrývat citlivé údaje',
      'security.allowPrivateUrls': 'Povolit soukromé URL',
      'browser.allowPrivateUrls': 'Soukromé URL v prohlížeči',
      'browser.autoLocalForPrivateUrls': 'Místní prohlížeč pro soukromé URL',
      'browser.useRealProfile': 'Používat můj skutečný profil prohlížeče',
      'checkpoints.enabled': 'Kontrolní body souborů',
      'checkpoints.maxSnapshots': 'Limit kontrolních bodů',
      'voice.maxRecordingSeconds': 'Maximální délka nahrávání',
      'voice.clientDirect': 'Volat poskytovatele hlasu přímo',
      'voice.autoTts': 'Předčítat odpovědi',
      'voice.voiceChatMode': 'Typ hovoru',
      'voice.instructions': 'Pokyny pro hlas',
      'voice.conciseResponses': 'Krátké mluvené odpovědi',
      'voice.greeting': 'Pozdravit při připojení',
      'voice.gptLive.model': 'Model GPT-Live',
      'voice.gptLive.voice': 'Hlas GPT-Live',
      'voice.gptLive.instructions': 'Persona GPT-Live',
      'voice.grokLive.model': 'Model Grok Voice',
      'voice.grokLive.voice': 'Hlas Grok Voice',
      'voice.grokLive.instructions': 'Osobnost Grok Voice',
      'voice.elevenlabsLive.model': 'Model ElevenLabs Realtime',
      'voice.elevenlabsLive.voice': 'Hlas ElevenLabs Realtime',
      'voice.elevenlabsLive.instructions': 'Osobnost ElevenLabs Realtime',
      'voice.geminiLive.model': 'Model Gemini Live',
      'voice.geminiLive.voice': 'Hlas Gemini Live',
      'voice.geminiLive.instructions': 'Osobnost Gemini Live',
      'voice.geminiLive.googleSearch': 'Vyhledávání Google v Gemini Live',
      'voice.geminiLive.turnDetection': 'Detekce tahů Gemini Live',
      'stt.enabled': 'Převod řeči na text',
      'stt.language': 'Mluvený jazyk',
      'stt.echoTranscripts': 'Zobrazovat přepisy',
      'stt.provider': 'Poskytovatel převodu řeči na text',
      'stt.streaming': 'Přepis v reálném čase',
      'stt.local.model': 'Místní model přepisu',
      'stt.local.language': 'Jazyk přepisu',
      'stt.openai.model': 'Model OpenAI STT',
      'stt.openai.streamingModel': 'Model OpenAI pro přepis v reálném čase',
      'stt.groq.model': 'Model Groq STT',
      'stt.mistral.model': 'Model Mistral STT',
      'stt.xai.model': 'Model přepisu řeči xAI',
      'stt.deepinfra.model': 'Model přepisu řeči DeepInfra',
      'stt.gemini.model': 'Model Gemini pro přepis',
      'stt.gemini.mode': 'Režim přepisu Gemini',
      'stt.elevenlabs.modelId': 'Model ElevenLabs STT',
      'stt.elevenlabs.languageCode': 'Jazyk ElevenLabs',
      'stt.elevenlabs.tagAudioEvents': 'Označovat zvukové události',
      'stt.elevenlabs.diarize': 'Rozlišovat mluvčí',
      'tts.provider': 'Poskytovatel převodu textu na řeč',
      'tts.edge.voice': 'Hlas Edge',
      'tts.openai.model': 'Model OpenAI TTS',
      'tts.openai.voice': 'Hlas OpenAI',
      'tts.elevenlabs.voiceId': 'Hlas ElevenLabs',
      'tts.elevenlabs.modelId': 'Model ElevenLabs',
      'tts.xai.voiceId': 'Hlas xAI (Grok)',
      'tts.xai.language': 'Jazyk xAI',
      'tts.xai.speed': 'Rychlost přehrávání xAI',
      'tts.xai.autoSpeechTags': 'Automatické hlasové značky xAI',
      'tts.xai.optimizeStreamingLatency': 'Optimalizace latence streamování xAI',
      'tts.xai.sampleRate': 'Vzorkovací frekvence xAI',
      'tts.xai.bitRate': 'Datový tok xAI',
      'tts.minimax.model': 'Model MiniMax TTS',
      'tts.minimax.voiceId': 'Hlas MiniMax',
      'tts.mistral.model': 'Model Mistral TTS',
      'tts.mistral.voiceId': 'Hlas Mistral',
      'tts.gemini.model': 'Model Gemini TTS',
      'tts.gemini.voice': 'Hlas Gemini',
      'tts.neutts.model': 'Model NeuTTS',
      'tts.neutts.device': 'Zařízení NeuTTS',
      'tts.kittentts.model': 'Model KittenTTS',
      'tts.kittentts.voice': 'Hlas KittenTTS',
      'tts.piper.voice': 'Hlas Piper',
      'tts.deepinfra.model': 'Model DeepInfra TTS',
      'tts.deepinfra.voice': 'Hlas DeepInfra',
      'memory.memoryEnabled': 'Trvalá paměť',
      'memory.userProfileEnabled': 'Profil uživatele',
      'memory.memoryCharLimit': 'Kapacita paměti',
      'memory.userCharLimit': 'Kapacita profilu',
      'memory.provider': 'Poskytovatel paměti',
      'context.engine': 'Správa kontextu',
      'compression.enabled': 'Automatická komprese',
      'compression.threshold': 'Práh komprese',
      'compression.codexGpt55Autoraise': 'Automatické zvýšení komprese u Codex',
      'compression.targetRatio': 'Cílový poměr komprese',
      'compression.protectLastN': 'Chráněné nedávné zprávy',
      'auxiliary.compression.timeout': 'Časový limit modelu komprese (s)',
      'delegation.model': 'Model subagenta',
      'delegation.provider': 'Poskytovatel subagenta',
      'delegation.maxIterations': 'Limit tahů subagenta',
      'delegation.maxConcurrentChildren': 'Počet souběžných subagentů',
      'delegation.childTimeoutSeconds': 'Časový limit subagenta',
      'delegation.reasoningEffort': 'Úroveň uvažování subagenta',
      'updates.nonInteractiveLocalChanges': 'Místní změny při aktualizaci v aplikaci'
    }),
    fieldDescriptions: defineFieldCopy({
      model: 'Použije se pro nové chaty, pokud v editoru zprávy nevyberete jiný model.',
      modelContextLength:
        'Přepíše zjištěnou velikost kontextového okna pouze u hlavního modelu chatu (v tokenech). Ponechte hodnotu 0, chcete-li použít zjištěnou hodnotu vybraného modelu. Nemá vliv na pomocné modely ani modely MoA.',
      fallbackProviders: 'Záložní dvojice poskytovatel:model, které se vyzkoušejí při selhání výchozího modelu.',
      'display.personality': 'Výchozí styl asistenta pro nové relace.',
      'display.showReasoning': 'Zobrazovat části s uvažováním, pokud je backend poskytuje.',
      'desktop.repoScanEnabled': 'Prohledávat místní složky a zobrazovat repozitáře Git v Projektech.',
      'desktop.repoScanRoots': 'Složky, které se mají prohledávat. Prázdná hodnota použije domovskou složku.',
      'desktop.repoScanExcludePaths': 'Složky včetně jejich podsložek, které se při hledání repozitářů přeskočí.',
      timezone: 'Identifikátor časového pásma IANA. Prázdná hodnota použije systémové časové pásmo.',
      'browser.useRealProfile':
        'Místní prohlížení používá vaše skutečná přihlášení. Hermes zkopíruje profil vašeho výchozího prohlížeče (cookies, přihlášení, předvolby) do spravovaného snímku a ovládá jej pomocí přibaleného Chromia — váš aktivní profil se nikdy neotevře přímo a kopie se při každém spuštění znovu aktualizuje podle něj. Agentovi také umožňuje na vyžádání otevřít místní relaci se skutečným profilem, i když je nakonfigurován cloudový backend prohlížeče. Podporovány jsou pouze prohlížeče Chromium (Chrome, Edge, Brave, Brave Origin, Chromium); pokud je jako výchozí nastaven jiný prohlížeč než Chromium, zobrazí se srozumitelná chyba. Ve výchozím nastavení je tato možnost vypnutá.',
      'agent.imageInputMode': 'Určuje způsob odesílání obrázkových příloh modelu.',
      'agent.maxTurns': 'Nejvyšší počet tahů s voláním nástrojů, po kterém Hermes běh zastaví.',
      'terminal.cwd': 'Výchozí složka projektu pro práci nástrojů a terminálu.',
      'terminal.persistentShell': 'Zachovat stav shellu mezi příkazy, pokud to backend podporuje.',
      'terminal.envPassthrough': 'Proměnné prostředí předávané do spouštěných nástrojů.',
      'terminal.dockerImage': 'Obraz kontejneru používaný backendem Docker.',
      'terminal.singularityImage': 'Obraz používaný backendem Singularity.',
      'terminal.modalImage': 'Obraz používaný backendem Modal.',
      'terminal.daytonaImage': 'Obraz používaný backendem Daytona.',
      'codeExecution.mode': 'Určuje, jak přísně je spouštění kódu omezeno na aktuální projekt.',
      fileReadMaxChars: 'Nejvyšší počet znaků, které může Hermes přečíst v jednom požadavku na soubor.',
      'approvals.mode': 'Způsob zpracování příkazů vyžadujících výslovné schválení.',
      'approvals.timeout': 'Doba čekání žádosti o schválení před vypršením limitu.',
      'security.redactSecrets': 'Pokud je to možné, skrývat rozpoznané citlivé údaje před modelem.',
      'checkpoints.enabled': 'Před úpravami souborů vytvářet snímky umožňující návrat změn.',
      'memory.memoryEnabled': 'Ukládat trvalé vzpomínky, které mohou pomoci v budoucích relacích.',
      'memory.userProfileEnabled': 'Udržovat stručný profil uživatelských preferencí.',
      'context.engine': 'Strategie pro správu dlouhých konverzací blížících se limitu kontextu.',
      'compression.enabled': 'Při zvětšení konverzace shrnout starší kontext.',
      'compression.codexGpt55Autoraise': 'Zvýší kompresi na 85 % pro podporované modely ChatGPT Codex OAuth.',
      'auxiliary.compression.timeout':
        'Počet sekund čekání na pomocný model komprese při jednom volání (výchozí 120). Zvyšte u pomalých místních modelů.',
      'voice.clientDirect':
        'Když je tato aplikace připojená ke vzdálenému backendu Hermesu, volá poskytovatele převodu řeči na text a hlasového výstupu sama, s nastavením a klíčem tohoto backendu, místo aby zvuk posílala přes backend. Vypnuto posílá veškerý zvuk přes backend.',
      'voice.autoTts': 'Automaticky předčítat odpovědi asistenta.',
      'voice.voiceChatMode':
        'Auto vybere první živý hlas níže, který lze spustit (GPT-Live, pak Grok Voice, pak Gemini Live; přihlášení Nous s placeným přístupem zpřístupní GPT-Live), jinak Chained. Chained převede vaši řeč na text pro Hermes a poté odpověď nahlas přečte pomocí poskytovatelů níže. GPT-Live, Grok Voice a Gemini Live mluví jedním živým hlasovým modelem, který skutečné úkoly předává Hermesu. GPT-Live běží na přihlášení ChatGPT, API klíči OpenAI (0,05 USD za minutu za hlasovou vrstvu) nebo účtu Nous s placeným přístupem (jeho kredity, účtováno po sekundách; použije se nakonec, když ani jedna z ostatních možností není nastavená nebo volání nemůže přijmout), Grok Voice na přihlášení SuperGrok / X Premium+ nebo API klíči xAI a Gemini Live na API klíči Gemini; které z nich se použije, určují účty níže. ElevenLabs Realtime se vybere jen tehdy, když ho zvolíte: použije váš API klíč ElevenLabs a kredity tarifu (0,08 USD za minutu plus tokeny modelu).',
      'voice.greeting': 'Živý hlas po připojení volání krátce pozdraví („Ahoj, co pro vás mohu udělat?“).',
      'voice.instructions':
        'Jak má Hermes mluvit s vámi v každé hlasové konverzaci, vašimi slovy (jazyk, podrobnost, výslovnost). Posílá se s každým vysloveným tahem a přidává se k osobnosti každého živého hlasu; psané zprávy je nikdy nevidí.',
      'voice.conciseResponses':
        'Při odpovědi, která se bude předčítat, požádejte o několik krátkých, vyslovitelných vět (bez tabulek a bloků kódu). Vypněte, pokud chcete diktování zpracovávat jako psaný text.',
      'voice.gptLive.model':
        'Živý hlasový model OpenAI. Ponechte prázdné pro použití gpt-live-1.2 na Nous kreditech a gpt-live-1.1 na API klíči OpenAI; přihlášení ChatGPT vždy použije svůj vlastní model. gpt-live-1 je zastaralý.',
      'voice.gptLive.voice': 'Hlas pro režim GPT-Live. Vlastní ID hlasů jsou akceptována.',
      'voice.gptLive.instructions':
        'Další věty pro personu živého hlasu (tón, tempo, jazyk). Hermes si ponechává vlastní systémový prompt.',
      'voice.grokLive.model': 'Model hlasu xAI v reálném čase pro plně duplexní hlasový chat.',
      'voice.grokLive.voice': 'Hlas pro režim Grok Voice.',
      'voice.grokLive.instructions':
        'Další věty pro osobnost hlasu Grok Voice (tón, tempo, jazyk). Hermes si nechává svůj vlastní systémový prompt.',
      'voice.elevenlabsLive.model':
        'Model ElevenLabs Realtime: Mini je nejrychlejší a nejlevnější, Max nejdřív uvažuje, než odpoví.',
      'voice.elevenlabsLive.voice': 'Hlas pro režim ElevenLabs Realtime (název hlasu ElevenLabs Realtime).',
      'voice.elevenlabsLive.instructions':
        'Další věty pro osobnost hlasu ElevenLabs (tón, tempo, jazyk). Hermes si nechává svůj vlastní systémový prompt.',
      'voice.geminiLive.model': 'Model Gemini Live s nativním zvukem pro plně duplexní hlasový chat.',
      'voice.geminiLive.voice': 'Hlas pro režim Gemini Live.',
      'voice.geminiLive.instructions':
        'Další věty pro osobnost hlasu Gemini Live (tón, tempo, jazyk). Hermes si nechává svůj vlastní systémový prompt.',
      'voice.geminiLive.googleSearch':
        'Nechte Gemini Live odpovídat na aktuální otázky vlastním Vyhledáváním Google, místo aby se ptal Hermese.',
      'voice.geminiLive.turnDetection': 'Citlivost detekce řeči pro tahy Gemini Live.',
      'tts.xai.voiceId': 'ID hlasu xAI (například eve) nebo ID vlastního hlasu.',
      'tts.xai.language': 'Kód mluveného jazyka (například en nebo pt-BR), případně „auto“ pro automatické rozpoznání.',
      'tts.xai.speed': 'Rychlost přehrávání. 0,7 = pomaleji, 1,0 = normálně, 1,5 = rychleji.',
      'tts.xai.autoSpeechTags': 'Umožnit jazykovému modelu vložit před syntézou do textu výrazové zvukové značky.',
      'tts.xai.optimizeStreamingLatency': 'Poměr mezi latencí a kvalitou. 0 = nejlepší kvalita, 2 = nejnižší latence.',
      'tts.xai.sampleRate': 'Vzorkovací frekvence zvuku v Hz. Vyšší hodnota znamená lepší kvalitu a větší soubory.',
      'tts.xai.bitRate': 'Datový tok MP3 v bitech za sekundu. Platí pouze pro kodek MP3.',
      'tts.neutts.device': 'Místní zařízení pro inferenci NeuTTS.',
      'stt.enabled': 'Povolit místní nebo poskytovatelem zajištěný přepis řeči.',
      'stt.language':
        'Jazyk, kterým mluvíte; posílá se každému poskytovateli přepisu jako nápověda (en, es, …). Nechte prázdné, aby ho poskytovatel rozpoznal sám.',
      'stt.echoTranscripts': 'Odesílat neupravený přepis hlasových zpráv zpět do chatu.',
      'stt.streaming':
        'Zobrazovat přepis během mluvení (OpenAI, xAI, ElevenLabs). Při jakémkoli selhání se použije nahrávka.',
      'stt.elevenlabs.languageCode':
        'Volitelný kód jazyka ISO-639-3. Prázdná hodnota umožní ElevenLabs automatické rozpoznání.',
      'updates.nonInteractiveLocalChanges':
        'Při aktualizaci Hermes z aplikace (bez dotazu v terminálu) zvolte, zda místní úpravy zdrojů zachovat (stash), nebo zahodit (discard). Aktualizace z terminálu se vždy zeptají.',
      'memory.memoryCharLimit': 'Poznámky Hermesu o jeho práci a vašem nastavení. Limit se počítá ve znacích.',
      'memory.userCharLimit': 'Co o vás Hermes ví. Limit se počítá ve znacích.'
    }),
    uninstallSection: {
      dangerZone: 'Nebezpečná zóna',
      checkingInstalled: 'Kontroluje se instalovaný obsah…',
      uninstallHermes: 'Odinstalovat Hermes',
      managedBody: 'Tuto instalaci spravuje váš systém, takže se Hermes nemůže sám odstranit.',
      dataKept: path => `Vaše konfigurace, chaty a tajemství jsou v ${path}. Odstraněním aplikace se nesmažou.`,
      openAppsSettings: 'Otevřít nastavení aplikací',
      chooseHowMuch:
        'Zvolte rozsah odebrání. Aplikace se kvůli dokončení zavře; instalační program můžete kdykoli znovu otevřít a vrátit se sem.',
      confirmUninstall: 'Potvrdit odinstalaci',
      confirmBody: what => `Bude odstraněno: ${what}. Tuto akci nelze vrátit zpět.`,
      appLabel: 'Aplikace:',
      couldNotStart: 'Odinstalaci se nepodařilo spustit.',
      uninstalling: 'Odinstalování…',
      yesUninstall: 'Ano, odinstalovat',
      options: {
        gui: {
          title: 'Odinstalovat pouze grafické rozhraní chatu',
          description: 'Odebere tuto desktopovou aplikaci. Agent Hermes, konfigurace i chaty zůstanou zachovány.',
          consequence: 'desktopové grafické rozhraní chatu (tato aplikace a její data)'
        },
        lite: {
          title: 'Odinstalovat rozhraní a agenta, zachovat data',
          description:
            'Odebere aplikaci a agenta Hermes, ale zachová konfiguraci, chaty a tajné údaje pro budoucí instalaci.',
          consequence: 'grafické rozhraní chatu a agenta Hermes (konfigurace, chaty a tajné údaje zůstanou zachovány)'
        },
        full: {
          title: 'Odinstalovat vše',
          description:
            'Odebere aplikaci, agenta i všechna uživatelská data — konfiguraci, chaty, naplánované úlohy, tajné údaje a protokoly.',
          consequence:
            'VŠE — grafické rozhraní chatu, agenta Hermes i veškerou konfiguraci, chaty, tajné údaje a protokoly'
        }
      }
    },
    backup: {
      intro: 'Uložte tohoto agenta do souboru nebo zkopírujte své agenty do cloudového počítače Hermes.',
      backupCommand: 'Zálohovat tohoto agenta',
      transferCommand: 'Přenést do Hermes Cloud',
      backupTitle: 'Zálohovat tohoto agenta',
      backupHelp:
        'Jeden soubor se vším: všechny profily, nastavení, paměť, dovednosti, plány, historie konverzací a klíče. Uchovejte ho v soukromí.',
      unavailableHere:
        'Pro tohoto agenta není dostupné: jeho nastavení jsou ve vzdálené konfiguraci místo v souboru nastavení na jeho stroji a záloha i přenos kopírují právě tento soubor.',
      backup: 'Zálohovat',
      backupRunning: 'Zálohuji…',
      backupSaved: 'Uloženo.',
      backupKept: path => `Ponecháno na agentovi v ${path}`,
      backupFailed: 'Zálohu se nepodařilo dokončit',
      transferTitle: 'Přenést do Hermes Cloud',
      transferHelp:
        'Zkopírujte své agenty do cloudového počítače Hermes. Připojí se k agentům, kteří tam už jsou; nic tam se nenahradí a na tomto počítači se nic nezmění.',
      signInTitle: 'Přihlaste se do Hermes Cloud',
      signInHelp: 'Použijte účet Nous, ke kterému vaši cloudoví agenti patří.',
      signIn: 'Přihlásit se',
      allowAccessTitle: 'Povolit přístup k vašim strojům Hermes Cloud',
      allowAccessHelp:
        'Jste přihlášeni k Nous Portal. Povolte tomuto Hermesu jednou otevřít vaše stroje Hermes Cloud a zobrazí se tady.',
      allowAccess: 'Povolit přístup k vašim strojům Hermes Cloud',
      signInWebappHelp: 'Přihlaste se do Nous Portal v Nastavení ▸ Poskytovatelé a vraťte se sem.',
      openProviders: 'Otevřít poskytovatele',
      pickOrg: 'Vyberte tým',
      chooseAgent: 'Vyberte cloudový počítač',
      provisioning: 'Nastavuji…',
      down: 'Nedostupný',
      noAgentsTitle: 'Zatím žádné cloudové počítače',
      noAgentsHelp: 'Vytvořte jednoho v Nous Portal a vraťte se sem.',
      openPortal: 'Otevřít portál',
      newAgentTitle: 'Nový cloudový počítač',
      machinesNotListed: 'Vaše cloudové stroje ještě nebylo možné vypsat.',
      newAgentHelp: 'Vytvořte ho v Nous Portal a vraťte se sem.',
      pitchTitle: 'Proč přejít do Hermes Cloud?',
      pitchPoints: [
        'Vždy k dispozici: vaši agenti dál pracují, odpovídají a spouštějí naplánované úlohy, i když je tento počítač v režimu spánku nebo vypnutý.',
        'Plynule v mobilní aplikaci: chatujte se stejnými agenty, včetně historie, z telefonu.',
        'Stejní agenti všude: desktop, web i mobil mluví na jedno místo.',
        'Váš počítač zůstává, jak je: agenti se zkopírují, neodeberou.'
      ],
      agentsTitle: 'Agenti ke zkopírování',
      collision: (cloud, name) => `${cloud} už má agenta jménem ${name}. Zvolte pro tento nové jméno.`,
      invalidName: 'Použijte malá písmena, číslice, - a _ (ne „default“).',
      duplicateName: 'Jiný agent na tomto místě už toto jméno dostane.',
      renameLabel: agent => `Nové jméno pro ${agent}`,
      copyAgents: (count, cloud) =>
        `Kopírovat ${count} ${count === 1 ? 'agenta' : count >= 2 && count <= 4 ? 'agenty' : 'agentů'} do ${cloud}`,
      botNote: agent =>
        `Zprávovací boti (Telegram, Discord…) se na ${agent} přenesou vypnutí a naplánované úlohy pozastavené, takže dál odpovídá tento počítač. Přihlášení zůstávají zde: přihlaste se tam znovu.`,
      cancel: 'Zrušit',
      stepBackup: 'Balení vašich agentů',
      stepUpload: 'Nahrávám',
      stepRestore: agent => `Přidávání na ${agent}`,
      doneTitle: 'Zkopírováno',
      doneAgents: (count, cloud) =>
        `${count} ${count === 1 ? 'agent je' : count >= 2 && count <= 4 ? 'agenti jsou' : 'agentů je'} nyní na ${cloud}, vedle těch, kteří tam už jsou.`,
      signInsAgain: (providers, cloud) =>
        `Přihlaste se znovu na ${cloud} k účtům ${providers}: přihlášení nikdy neopustí tento počítač.`,
      notAdded: (name, error) => `Nepřidáno: ${name}. ${error}`,
      botsOff: (bots, agent) =>
        `${bots} se na ${agent} přesunuli vypnutí. Až budete chtít, přepněte je na stránce Zprávy: tady vypnout, tam zapnout.`,
      routinesPaused: (count, agent) =>
        `${count} ${count === 1 ? 'naplánovaná úloha je' : count >= 2 && count <= 4 ? 'naplánované úlohy jsou' : 'naplánovaných úloh je'} na ${agent} ${count === 1 ? 'pozastavená' : count >= 2 && count <= 4 ? 'pozastavené' : 'pozastavených'}, takže ${count === 1 ? 'dál běží' : 'každá dál běží'} jen zde. Až budete připraveni, ${count === 1 ? 'přesuňte ji' : 'přesuňte je'} na stránce Naplánované úlohy: pozastavte zde, obnovte tam.`,
      undo: 'Vrátit zpět',
      undoing: 'Vracím zpět…',
      openAgent: 'Otevřít agenta',
      undoneTitle: 'Vráceno zpět',
      undoneHelp: agent => `Agenti, které tento přenos přidal na ${agent}, byli odebráni. Nic jiného se tam nezměnilo.`,
      startAgain: 'Začít znovu',
      errorTitle: 'Přenos se zastavil',
      sourceChanged:
        'Zdrojová adresa se změnila nebo ji nebylo možné ověřit. Začněte znovu, aby se zdroj před přenosem potvrdil.',
      partialHelp: agent =>
        `Někteří agenti už možná na ${agent} jsou. Vrácení zpět odebere ty, které přidal tento přenos.`,
      retry: 'Zkusit znovu'
    },
    memoryLayers: {
      activeProvider: 'Aktivní poskytovatel paměti',
      selectedProvider: 'Vybraný poskytovatel paměti',
      selectedDesc: current => `Zatím není aktivní: dokud tuto volbu neuložíte, relace dál používají ${current}.`,
      builtinMemory: 'pouze vestavěná paměť',
      noProvider: 'Žádný — pouze vestavěná paměť',
      noProviderDesc:
        'Hermes používá jen vestavěnou vrstvu níže. Externího poskytovatele přidáte v Nastavení › Paměť a kontext.',
      providerDesc: name =>
        `Kromě vestavěné paměti vyhledává v každé relaci uložené informace také poskytovatel ${name}.`,
      providerNotReadyDesc: name =>
        `Vybrali jste poskytovatele ${name}. Dokud nebude připravený, nebude vyhledávat uložené informace. Vestavěná paměť funguje nezávisle na něm.`,
      providerUnknownDesc: name => `${name} je uložený poskytovatel; Hermes nedokázal zjistit, zda je připraven.`,
      statusUnavailable: 'Stav paměti není dostupný',
      statusUnavailableDesc: 'Nepodařilo se zjistit, který poskytovatel paměti je aktivní ani zda je připraven.',
      retry: 'Zkusit znovu',
      status: {
        ready: 'připraven',
        needs_config: 'nutné nastavit',
        unavailable: 'nedostupný',
        missing: 'nenainstalován'
      },
      builtinLayer: 'Vestavěná vrstva',
      onByDefault: 'Ve výchozím stavu zapnuto',
      on: 'Zapnuto',
      off: 'Vypnuto',
      onlyFile: file => `pouze ${file}`,
      builtinDesc:
        'Soubory MEMORY.md a USER.md tvoří vlastní paměť Hermesu, která je nezávislá na externím poskytovateli. Ve výchozím nastavení se do každé relace načítají oba soubory. V části Nastavení › Paměť a kontext můžete paměť i uživatelský profil vypnout samostatně. Externí poskytovatel vestavěnou paměť doplňuje, nikdy ji nenahrazuje.',
      pendingMemory: {
        title: 'Změny v paměti čekající na schválení',
        description: 'Zkontrolujte změny, které chce Hermes uložit do paměti, než se projeví.',
        loading: 'Načítám změny v paměti čekající na schválení…',
        emptyTitle: 'Žádné změny v paměti nečekají na schválení',
        emptyDescription:
          'Hermes teď nemá nic ke kontrole. Když je schvalování zapnuté, objeví se tu nové návrhy změn v paměti.',
        originBackground: 'Kontrola na pozadí',
        originForeground: 'Navržená úprava',
        originUnknown: 'Změna v paměti',
        targetMemory: 'Paměť agenta (MEMORY.md)',
        targetUser: 'Váš profil (USER.md)',
        actionAdd: 'Přidat',
        actionEdit: 'Upravit',
        actionRemove: 'Odstranit',
        before: 'Před změnou',
        after: 'Po změně',
        stale: 'Neaktuální návrh',
        unpinned: 'Nelze ověřit',
        staleWhy:
          'Záznam se od vytvoření návrhu změnil, takže návrh už nelze použít v původní podobě. Zahoďte ho a požádejte Hermese o nový návrh.',
        unpinnedWhy: 'Hermes nemůže najít záznam, ze kterého návrh vychází. Zahoďte návrh a požádejte Hermese o nový.',
        approve: 'Schválit',
        discard: 'Zahodit',
        approveAll: 'Schválit vše',
        discardAll: 'Zahodit vše',
        done: 'Hotovo',
        retry: 'Zkusit znovu',
        approvalGateOn: 'Schvalování změn: zapnuto',
        approvalGateOff: 'Schvalování změn: vypnuto',
        loadFailed: 'Změny v paměti čekající na schválení se nepodařilo načíst.',
        approveFailed: 'Tuto změnu se nepodařilo schválit.',
        discardFailed: 'Tuto změnu se nepodařilo zahodit.',
        partialFailure: count =>
          `Nepodařilo se provést ${count} ${count === 1 ? 'změnu, která zůstává' : count >= 2 && count <= 4 ? 'změny, které zůstávají' : 'změn, které zůstávají'} v seznamu.`,
        pendingRowDesc: count =>
          `${count} ${count === 1 ? 'změna čeká' : count >= 2 && count <= 4 ? 'změny čekají' : 'změn čeká'} na kontrolu.`,
        pendingRowAction: 'Zkontrolovat',
        reviewChanges: 'Zkontrolovat změny'
      }
    },
    personalities: {
      custom: 'Vlastní…',
      edit: 'Upravit',
      delete: 'Smazat',
      createTitle: 'Nová persona',
      editTitle: name => `Upravit ${name}`,
      dialogDescription:
        'Uloží se k agentovi, na kterého se tato nastavení vztahují. Nové chaty ji používají, dokud je vybraná.',
      name: 'Název',
      namePlaceholder: 'např. básník',
      nameHint: 'Jedno slovo: písmena, číslice, - nebo _. Přepněte na ni v kterémkoli chatu pomocí /personality.',
      description: 'Popis',
      descriptionPlaceholder: 'Krátká poznámka zobrazená v seznamech person',
      optional: 'nepovinné',
      systemPrompt: 'Systémový prompt',
      systemPromptPlaceholder: 'Popište, jak má Hermes mluvit a chovat se.',
      errors: {
        nameRequired: 'Zadejte název.',
        nameInvalid: 'Použijte jedno slovo: písmena, číslice, - nebo _.',
        nameTaken: 'Persona s tímto názvem už existuje.',
        promptRequired: 'Zadejte systémový prompt.'
      },
      cancel: 'Zrušit',
      create: 'Vytvořit',
      save: 'Uložit',
      deleteTitle: name => `Smazat osobnost „${name}“?`,
      deleteDescription: 'Pokud je vybraná, nové chaty se vrátí k žádné persone.',
      deleteUnsupported:
        'Tento agent odsud nemůže mazat persony: jeho Hermes je starší nebo jeho konfiguraci spravuje správce balíčků. Odstraňte záznam tam, kde je jeho konfigurace uložena.'
    },
    customEndpoints: {
      active: 'Aktivní',
      apiKeySet: 'API klíč je nastaven',
      use: 'Použít',
      editTitle: 'Upravit koncový bod',
      addTitle: 'Přidat koncový bod',
      fields: {
        name: 'Název',
        providerId: 'ID poskytovatele',
        endpointUrl: 'URL koncového bodu',
        defaultModel: 'Výchozí model',
        context: 'Kontext',
        apiKey: 'API klíč',
        apiKeyNewPlaceholder: 'Ponechte prázdné, chcete-li zachovat aktuální klíč',
        apiKeyPlaceholder: 'Nepovinné',
        useNewChats: 'Použít pro nové chaty',
        discoverModels: 'Vyhledat modely'
      },
      test: 'Otestovat',
      save: 'Uložit',
      newEndpoint: 'Nový koncový bod',
      apiMode: 'Režim API',
      autoDetect: 'Automaticky rozpoznat',
      couldNotLoad: 'Vlastní koncové body se nepodařilo načíst',
      endpointSaved: 'Vlastní koncový bod byl uložen.',
      saveFailed: 'Uložení se nezdařilo',
      endpointReachable: 'Koncový bod je dostupný.',
      endpointReachableTransport: transport => `Koncový bod je dostupný (trasa ${transport} odpověděla).`,
      endpointReachableModels: (reachable, count) => `${reachable} Nalezeno modelů: ${count}.`,
      endpointValidationFailed: 'Ověření koncového bodu se nezdařilo.',
      validationFailed: 'Ověření se nezdařilo',
      activationFailed: 'Aktivace se nezdařila',
      deleteConfirm: name => `Odstranit ${name}?`,
      deleteFailed: 'Odstranění se nezdařilo',
      title: 'Vlastní koncové body',
      deleteEndpoint: 'Odstranit koncový bod',
      emptyDescription: 'Každý agent má své vlastní koncové body. Níže přidejte koncový bod kompatibilní s OpenAI.',
      emptyTitle: 'Žádné vlastní koncové body',
      namePlaceholder: 'Axet Proxy',
      contextPlaceholder: 'Automaticky'
    },
    computerUse: {
      accessibility: 'Zpřístupnění',
      screenRecording: 'Záznam obrazovky',
      driverHealth: 'Stav ovladače'
    },
    about: {
      updates: 'Aktualizace',
      channel: {
        title: 'Kanál aktualizací',
        backendTitle: 'Kanál aktualizací backendu',
        description:
          'Stabilní instalace berou jen vydané verze. Každý commit sleduje větev main, jak změny přicházejí.',
        stable: 'Stabilní vydání',
        main: 'Každý commit',
        stableConfirmTitle: 'Přepnout na stabilní vydání?',
        stableConfirmBody:
          'Hermes přejde na nejnovější vydané vydání, které může být starší než kód, který teď běží. Data zapsaná novějším kódem se nemusí načíst správně, proto je nejdřív zazálohujte.',
        stableConfirm: 'Přepnout na stabilní',
        failed: 'Kanál aktualizací se nepodařilo změnit',
        detailsLabel: 'Kanál',
        branch: b => `Větev: ${b}`,
        change: 'Změnit',
        latestRelease: v => `Máte nejnovější stabilní vydání (${v}).`,
        rollbackTitle: v => `Zpět na stabilní vydání ${v}`,
        rollbackBody: v =>
          `Toto sestavení je novější než stabilní vydání ${v}. Jeho instalací se Hermes vrátí na toto vydání.`,
        heldBody: v =>
          `Toto sestavení je novější než stabilní vydání ${v}. Vaše relace už používají běhové prostředí gateway, které ${v} neumí otevřít, proto Hermes zůstává na tomto sestavení, dokud nevyjde novější stabilní vydání.`,
        rollbackAction: v => `Vrátit se na ${v}`,
        allChanges: 'Zobrazit všechny změny',
        packagedStableDescription:
          'Tento balíček sleduje vydání Stable. Chcete-li vyzkoušet noční náhledové buildy bez nahrazení této aplikace, nainstalujte Canary souběžně.',
        packagedStoreDescription:
          'Aktualizace této verze Stable spravuje Microsoft Store. Canary je samostatná souběžná instalace pro zkoušení nočních náhledových buildů.',
        packagedCanaryDescription:
          'Tento balíček sleduje noční náhledové buildy Canary. Pokud chcete i vydané verze, nainstalujte Stable souběžně.',
        packagedChannelDescription: c =>
          `Tento balíček je sestaven pro kanál ${c}. Pokud chcete i vydané verze, nainstalujte Stable souběžně.`,
        aboutCanary: 'O Canary',
        downloadCanary: 'Stáhnout Canary',
        downloadStable: 'Stáhnout Stable'
      },
      prestageTitle: 'Připravovat aktualizace na pozadí',
      prestageDesc: 'Stahujte a připravujte aktualizace aplikace během běhu Hermesu, aby restart trval jen sekundy.',
      prestageFailed: 'Nastavení aktualizací na pozadí se nepodařilo uložit'
    },
    config: {
      minimizeToTrayTitle: 'Minimalizovat do oznamovací oblasti',
      minimizeToTrayDesc:
        'Minimalizovaná okna nebo zavřené hlavní okno se skryjí v oznamovací oblasti (na macOS v řádku nabídek) a Hermes zůstane spuštěný. Ukončete jej volbou Ukončit Hermes v nabídce ikony nebo klávesami Cmd+Q. Ve výchozím nastavení vypnuto; platí jen pro toto zařízení.',
      minimizeToTrayUnavailable:
        'Oznamovací oblast není dostupná. Okna se budou minimalizovat a zavírat běžným způsobem. Funkci zkuste vypnout a znovu zapnout.',
      none: 'Žádné',
      noneParen: '(žádný)',
      builtinEngine: 'Vestavěný',
      builtinOnly: 'Pouze vestavěné',
      notSet: 'Není nastaveno',
      commaSeparated: 'Hodnoty oddělené čárkami',
      searchPlaceholder: 'Hledat…',
      noResults: 'Nebyly nalezeny žádné výsledky.',
      systemDefault: 'Výchozí systém',
      loading: 'Načítání konfigurace Hermes…',
      emptyTitle: 'Nic ke konfiguraci',
      emptyDesc: 'Tato sekce nemá žádná nastavení ke konfiguraci.',
      failedLoad: 'Nastavení se nepodařilo načíst.',
      autosaveFailed: 'Automatické uložení se nezdařilo.',
      imported: 'Konfigurace importována',
      invalidJson: 'Neplatný konfigurační JSON',
      toolsetsWipeConfirm:
        'Odstranit všechny povolené sady nástrojů? Tím se zakáže paměť, terminál, vyhledávání na webu, delegování a většina dalších nástrojů, dokud je znovu nepovolíte.',
      keepAwakeTitle: 'Udržovat počítač vzhůru',
      keepAwakeDesc:
        'Zabrání uspání tohoto počítače. Režim „Během práce“ brání uspání jen po dobu probíhajícího tahu, takže noční běhy mohou pokračovat, aniž by notebook zůstal vzhůru celý týden. Displej se může i nadále ztlumit.',
      keepAwakeOff: 'Vypnuto',
      keepAwakeWhileWorking: 'Během práce',
      keepAwakeAlways: 'Vždy',
      disableF12Title: 'Zakázat F12 DevTools',
      disableF12Desc:
        'Blokuje otevření vývojářských nástrojů klávesou F12. Ctrl+Shift+I (nebo Cmd+Opt+I na Macu) stále funguje.',
      alwaysExternalLinksTitle: 'Odkazy vždy otevírat v externím prohlížeči',
      alwaysExternalLinksDesc:
        'Každý odkaz otevře systémový prohlížeč namísto prohlížeče v aplikaci. Volba „Otevřít v prohlížeči aplikace“ v kontextové nabídce bude nadále fungovat.',
      attachmentSizeTitle: 'Maximální velikost obrázku pro náhled a nahrání',
      attachmentSizeDesc:
        'Určuje, jak velký místní soubor Desktop načte pro náhledy a připojení obrázku, v MB. Výchozí hodnota je 16. Vzdálené přílohy, které nejsou obrázky, mají samostatný limit 256 MB. Při velmi vysokém nastavení se celý soubor načte do paměti, což může aplikaci zmrazit nebo způsobit její pád.',
      attachmentSizeUnit: 'MB',
      attachmentSizeLabel: 'Maximální velikost obrázku pro náhled a nahrání v megabajtech',
      voiceShortcutHintTitle: 'Zkratka pro záznam hlasu',
      voiceShortcutHintDesc:
        'Zkratku pro hlasový záznam nastavíte v Nastavení → Klávesové zkratky („Spustit / zastavit hlasovou konverzaci“). Hodnota konfigurace voice.record_key platí jen pro CLI a TUI.',
      desktopReadAloudTitle: 'Číst odpovědi nahlas v této aplikaci',
      desktopReadAloudDesc:
        'Každou dokončenou odpověď v Desktopu přečte nahlas. Je to stejný přepínač jako tlačítko ve poli pro psaní; platí pro všechna otevřená okna a vypnutím se čtení zastaví i uprostřed věty. Volba „Číst odpovědi nahlas“ níže platí pro zprávy a CLI.',
      showOptions: 'Zobrazit možnosti'
    },
    hudModifier: {
      title: 'Klepnutím vyvolat HUD',
      description:
        'Stisknutím a uvolněním ⌘ + Option na Macu nebo Ctrl + Alt ve Windows/Linuxu vyvoláte HUD z libovolné aplikace. Ve výchozím nastavení vypnuto; platí jen pro toto zařízení.',
      permission:
        'V Nastavení systému → Soukromí a zabezpečení → Monitorování vstupu povolte Hermes a zkuste to znovu. Toto gesto nezaznamenává stisky kláves ani obrazovku.',
      unavailable:
        'Pomocník gesta HUD se nespustil nebo se neočekávaně zastavil. Opakujte akci nebo restartujte Hermes. Stávající zkratka HUD v Hermesu nadále funguje.',
      missingHelper:
        'V této instalaci Hermesu chybí pomocník gesta HUD. Aktualizujte nebo přeinstalujte Hermes a zkuste to znovu.',
      unsupportedSession:
        'Tato desktopová relace nepodporuje globální klepnutí modifikačních kláves. Linux vyžaduje X11; Wayland podporován není.'
    },
    screenshot: {
      enabledTitle: 'Zkratka pro snímek obrazovky',
      enabledDesc:
        'Současným stisknutím obou kláves Command v libovolné aplikaci zachytíte její okno v popředí a připojíte je k aktuálnímu konceptu v Hermesu. Nic se automaticky neodesílá. Ve výchozím nastavení vypnuto; platí pouze pro tento Mac. Obsah okna může být citlivý — před odesláním přílohu zkontrolujte.',
      statusTitle: 'Stav zkratky pro snímek obrazovky',
      checking: 'Kontrola zkratky pro snímek obrazovky…',
      disabled: 'Zkratka pro snímek obrazovky je vypnutá.',
      starting: 'Spouští se posluchač zkratky. Zatím není připraven.',
      ready: 'Zkratka je připravena. Snímky se bez odeslání připojí k aktuálnímu konceptu.',
      inputPermission:
        'Oprávnění Monitorování vstupu umožňuje Hermesu rozpoznat obě klávesy Command, když je aktivní jiná aplikace. Povolte Hermes v Nastavení systému → Soukromí a zabezpečení → Monitorování vstupu, potom se vraťte sem a zkuste to znovu.',
      screenPermission:
        'Oprávnění Záznam obrazovky umožňuje Hermesu zachytit okno aplikace v popředí při použití této zkratky. Povolte Hermes v Nastavení systému → Soukromí a zabezpečení → Záznam obrazovky, potom se vraťte sem a zkuste to znovu. Pokud vás macOS vyzve, restartujte Hermes.',
      openSettings: 'Otevřít Nastavení systému',
      retry: 'Zkusit znovu',
      unavailable: 'Zkratka pro snímek obrazovky není dostupná. Zkuste to znovu nebo ji vypněte.',
      errorTitle: 'Chyba zkratky pro snímek obrazovky',
      loadFailed: 'Stav zkratky se nepodařilo načíst. Opakováním akce zkontrolujte aktuální nastavení.',
      saveFailed: 'Změnu zkratky se nepodařilo potvrdit. Opakováním akce zkontrolujte aktuální nastavení.',
      permissionFailed:
        'Nastavení systému se nepodařilo otevřít. Otevřete Soukromí a zabezpečení ručně a zkuste to znovu.',
      captureFailed: 'Okno v popředí se nepodařilo zachytit. Nic nebylo připojeno ani odesláno.',
      contextChanged: 'Během snímání se aktuální koncept změnil. Snímek nebyl připojen ani odeslán.'
    },
    quickEntry: {
      enabledTitle: 'Rychlý vstup',
      enabledDesc:
        'Otevře odkudkoli malý editor zprávy pomocí globální zkratky, abyste mohli zprávu odeslat bez otevírání Hermes.',
      shortcutTitle: 'Rychlá vstupní zkratka',
      shortcutDesc: 'Vyžaduje alespoň jednu modifikační klávesu, např. CommandOrControl+Shift+Space.',
      active: 'Zkratka je aktivní.',
      takenBy: 'Tuto zkratku již používá jiná aplikace. Vyberte jinou.',
      invalidShortcut: 'Zkratka není platná. Musí obsahovat alespoň jednu modifikační klávesu.',
      ask: 'Zeptat se Hermese…',
      disconnected: 'Nepřipojeno – otevřete Hermese, aby se znovu připojil',
      sendTo: 'Odeslat do',
      targetSession: 'Cílový chat',
      currentChat: 'Aktuální chat',
      newSession: 'Nový chat',
      captureExpired: 'Tento snímek okna vypršel.',
      unconfirmed: 'Doručení nepotvrzeno. Než to pošlete znovu, zkontrolujte chat. Zavřete Esc.',
      sendFailed: 'Prompt se nepodařilo odeslat.',
      wrongChat: 'Prompt mohl dojít do jiného chatu. Než ho pošlete znovu, zkontrolujte to.',
      attachWindow: 'Okno…',
      windowSearch: 'Najít okno podle názvu',
      windowNone: 'Žádné otevřené okno neodpovídá.',
      windowRemove: 'Odebrat okno',
      windowCaptureFailed: 'To okno je zavřené nebo se nepodařilo vyfotit. Nic se nepřipojilo.',
      windowExpired: 'Seznam oken je zastaralý. Vyhledejte znovu.',
      windowPermission: 'Povolte Hermesu Nahrávání obrazovky, aby mohl vyfotit okno jiné aplikace.',
      windowOwnerUnavailable: 'Hermes nedokáže ověřit, která aplikace tato okna vlastní. Zkuste okno jiné aplikace.',
      windowX11FrameUnavailable:
        'Rámy oken X11 nelze ověřit. Použijte správce oken, který každému oknu dává vlastní rám, nebo posílejte jen text.',
      windowX11Unavailable:
        'Okna nelze vypsat. Ověřte, že běží X11 nebo XWayland a že jsou nainstalované xprop a xwininfo.',
      windowListFailed: 'Otevřená okna se nepodařilo vypsat.',
      windowReattach: 'Obrázek okna se neodeslal. Připojte okno znovu, aby se přidal.'
    },
    credentials: {
      pasteKey: 'Vložit klíč',
      pasteLabelKey: label => `Vložit klíč ${label}`,
      optional: 'Nepovinné',
      enterValueFirst: 'Nejdřív zadejte hodnotu.',
      couldNotSave: 'Přihlašovací údaje se nepodařilo uložit.',
      remove: 'Odebrat',
      getKey: 'Získat klíč',
      saving: 'Ukládání'
    },
    envActions: {
      actions: 'Akce',
      manageInKeys: 'Spravovat v části Klíče API',
      docs: 'Dokumentace',
      hideValue: 'Skrýt hodnotu',
      revealValue: 'Zobrazit hodnotu',
      replace: 'Nahradit',
      set: 'Nastavit',
      clear: 'Vymazat'
    },
    connections: {
      title: 'Registrované brány',
      intro:
        'Spravujte toto zařízení a všechny brány Hermes dostupné prostřednictvím vzdáleného připojení, SSH nebo Hermes Cloud.',
      stagedNote:
        'Všechny brány zůstávají připojené. Profily, chaty, zprávy a naplánované úlohy zůstávají u své brány a Relace je mohou zobrazit všechny najednou.',
      launchModeTitle: 'Při spuštění otevřít relace na naposledy použité bráně',
      launchModeDesc: 'Je-li volba vypnutá, relace se otevřou na primární bráně.',
      searchPlaceholder: 'Prohledat brány…',
      noSearchResults: 'Hledání neodpovídá žádné bráně.',
      loadFailed: 'Připojení se nepodařilo načíst',
      currentPill: 'Aktuální',
      primaryPill: 'Primární',
      managedPill: 'Spravováno aplikací',
      addConnection: 'Přidat připojení',
      editConnection: 'Upravit',
      removeConnection: 'Odebrat',
      removeConfirmTitle: 'Odstranit toto připojení?',
      removeConfirmDesc: label =>
        `Připojení „${label}“ bude z této aplikace odebráno. Samotná instance zůstane beze změny a připojení můžete kdykoli znovu přidat.`,
      makePrimary: 'Nastavit jako primární',
      testConnection: 'Otestovat',
      testOk: 'Dostupné',
      testFailed: 'Zkouška připojení selhala',
      saveFailed: 'Připojení se nepodařilo uložit',
      removeFailed: 'Připojení se nepodařilo odstranit',
      updateAll: 'Aktualizovat všechny instance',
      updateAllRunning: 'Aktualizují se všechny instance…',
      updateAllDone: 'Aktualizace odeslána',
      updateAllFailed: 'Aktualizace všech instancí se nezdařila',
      updateAllConfirmTitle: 'Aktualizovat Hermes všude?',
      updateAllConfirmDesc:
        'Hermes se na každém z nich aktualizuje a restartuje. Běžící tahy se zastaví, dokud nebude zpět.',
      updateSkippedCloud: 'Spravováno Hermes Cloud',
      updateSkippedTargetChanged: 'Neaktualizováno: nyní ukazuje na jinou adresu, než jste potvrdili',
      updateUpToDate: 'Aktuální',
      updateAvailableShort: 'Dostupná aktualizace',
      updateAllNothing: 'Všechny instance jsou aktuální.',
      updateAllUnknown: 'Nepodařilo se zkontrolovat, proto zůstává beze změny',
      kindLocal: 'Místní',
      kindRemote: 'Vzdálená brána',
      kindCloud: 'Hermes Cloud',
      kindSsh: 'SSH',
      kindLocalDesc: 'Runtime Hermes spravovaný touto aplikací.',
      kindRemoteDesc: 'Brána Hermes dostupná přes HTTP(S) v místní síti, Tailscale nebo internet.',
      kindCloudDesc: 'Hostovaná instance objevená prostřednictvím vašeho účtu Hermes Cloud.',
      kindSshDesc: 'Instalace Hermes dostupná přes SSH.',
      labelTitle: 'Název',
      labelDesc:
        'Tento název se zobrazí všude, kde se instance objeví; musí být jedinečný (např. „Homelab“ nebo „Pracovní notebook“).',
      labelPlaceholder: 'Homelab',
      urlTitle: 'URL brány',
      sshHostTitle: 'Hostitel SSH',
      headersTitle: 'Další hlavičky brány',
      headersDesc:
        'Odesílá se s každým požadavkem HTTP a WebSocket na tuto bránu, například pro přístupové proxy Cloudflare Access (CF-Access-Client-Id / CF-Access-Client-Secret). Hodnoty se ukládají šifrovaně. Hlavičky spravované Hermes (Authorization, Cookie, Host…) se ignorují.',
      headerValuePlaceholder: 'Hodnota',
      headerValueSaved: 'Uloženo — prázdné pole zachová aktuální hodnotu',
      headerAdd: 'Přidat hlavičku',
      headerRemove: 'Odebrat',
      duplicateLocal: 'Tato aplikace již spravuje jedno místní připojení. Další místní připojení nelze přidat.',
      duplicateUrl: label => `Připojení k této URL brány již existuje („${label}“).`,
      duplicateSsh: label => `Připojení k tomuto hostiteli SSH již existuje („${label}“).`,
      sameBackendHint: label => `Stejný backend jako „${label}“`,
      localAddHint:
        'Místní připojení není k dispozici: spravované místní připojení již existuje (je možné pouze jedno).',
      cloudAddHint:
        'Tip: Přihlaste se k Hermes Cloud. Agenti se načtou automaticky; tento formulář slouží pouze k ruční registraci známé URL instance.',
      save: 'Uložit připojení',
      saving: 'Ukládání…',
      cancel: 'Zrušit',
      empty: 'Zatím nejsou přidána žádná připojení.',
      updateSkippedRunningWork: 'Zatím neaktualizováno: stále zde probíhá práce'
    },
    managedUpdates: {
      title: 'Spravované aktualizace',
      intro:
        'Aktualizuje instalace SSH spravované Desktopem transakčně: dokončí aktivní relace, aktualizuje vzdálenou pracovní kopii a obnoví každý profil s odpovídajícím potvrzením.',
      sshConnection: 'Instalace SSH spravovaná aplikací Desktop',
      update: 'Aktualizovat',
      updating: 'Aktualizace...',
      progress: 'Dokončování relací, aktualizace vzdálené instalace a obnovování profilů…',
      updated: 'Aktualizováno',
      partial: 'Aktualizováno, ale obnovení se nezdařilo',
      refused: 'Odmítnuto',
      failed: 'Aktualizace selhala',
      alreadyRunning: 'Aktualizace již probíhá',
      receipt: (id, outcome) => `Potvrzení ${id} · ${outcome}`,
      receiptVersions: (pre, post) => `${pre} → ${post}`,
      scopesRestored: profiles => `Obnovené profily: ${profiles}`,
      scopeNotRestored: (profile, error) => `Profil „${profile}“ nebyl obnoven: ${error}`
    },
    gateway: {
      loading: 'Načítání nastavení brány…',
      unavailableTitle: 'Nastavení brány není dostupné',
      unavailableDesc: 'Nastavení připojení lze změnit pouze v aplikaci Hermes Desktop na počítači, kde je spuštěná.',
      webappHostTitle: 'Hostitel Hermes',
      webappHostDesc:
        'Webová aplikace běží vždy na počítači, ze kterého ji Hermes poskytuje. Níže vidíte připojení uložená na tomto počítači. Stejný seznam používá i aplikace Hermes Desktop. K ostatním branám se připojujete přes tento počítač.',
      useTokenInstead: 'Místo toho použít token relace',
      signInInstead: 'Místo toho se přihlásit',
      webappOauthPaste: {
        title: 'Dokončení přihlášení',
        description:
          'Pokud přihlašovací karta skončila na adrese, která se nenačetla (tento prohlížeč není na počítači brány), vložte sem tuto adresu.',
        placeholder: 'http://127.0.0.1:…/webapp/gateway-connections/oauth/callback?…',
        finish: 'Dokončit',
        failed: 'Přihlášení se nepodařilo dokončit'
      },
      webAccess: {
        title: 'Webový přístup',
        intro:
          'Otevřete Hermes na tomto počítači z telefonu nebo z jiného počítače, přihlášeni účtem Nous. Kdokoli se přihlásí, může na tomto počítači spouštět příkazy.',
        failed: 'Webový přístup se nepodařilo změnit',
        running: 'Běží',
        stopped: 'Zastaveno',
        starting: 'Spouští se',
        stopping: 'Zastavuje se',
        restartNeeded: 'Nutný restart',
        unavailable: 'Nedostupné',
        notRunningDetail: 'Spusťte ho, abyste mohli Hermes otevřít z jiného zařízení.',
        needsNous: 'Nejprve se přihlaste účtem Nous v části Poskytovatelé.',
        runningLan: 'Tuto adresu otevřete na zařízení ve stejné síti.',
        runningPublic: 'Obsluhováno přes vaši URL.',
        runningLocal:
          'Otevřít ji může jen tento počítač. Zastavte ji a znovu spusťte, abyste ji mohli otevřít z jiných zařízení.',
        pendingOn: 'Uloženo. Gateway bude webovou aplikaci obsluhovat po restartu.',
        pendingOff: 'Vypnuto, ale gateway dál obsluhuje webovou aplikaci až do restartu.',
        unavailableDetail: reason => `Gateway nemohla obsluhovat webovou aplikaci: ${reason}`,
        restartBusy:
          'Uloženo. Běží chat, takže se gateway nerestartovala. Po jeho skončení zvolte Restartovat gateway.',
        restartFailed: 'Uloženo, ale gateway se nepodařilo restartovat. Zkuste to znovu volbou Restartovat gateway.',
        restartFailedBecause: reason => `Gateway se nepodařilo restartovat: ${reason}`,
        startTimedOut: 'Gateway nezačala obsluhovat webovou aplikaci do 90 sekund.',
        stopTimedOut: 'Gateway nepřestala obsluhovat webovou aplikaci do 90 sekund.',
        startStages: {
          preparing: 'Připravuje se webová aplikace. Sestavení může trvat několik minut.',
          building: 'Sestavuje se webová aplikace. Může to trvat několik minut.',
          registering: 'Nastavuje se přihlášení Nous pro tuto adresu.',
          restarting: 'Restartuje se gateway, aby obsluhovala webovou aplikaci.'
        },
        startElapsed: time => `Uplynulo ${time}`,
        start: 'Spustit',
        stop: 'Zastavit',
        restartGateway: 'Restartovat gateway',
        modeLan: 'Tato síť',
        modeLanDetail: url => `Zařízení ve vaší Wi-Fi otevřou ${url}. Používejte jen v síti, které důvěřujete.`,
        lanUnencrypted: 'Spojení není šifrované: ostatní v této síti mohou číst, co posíláte a přijímáte.',
        noLan: 'Tento počítač nemá síťovou adresu, na kterou by se jiná zařízení dostala.',
        modePublic: 'Vlastní URL',
        modePublicDetail: port =>
          `Adresa HTTPS, kterou už provozujete, například Tailscale Serve nebo tunel, přesměrovaná na http://127.0.0.1:${port}.`,
        multiAccount: providers =>
          `Přihlášení přes ${providers} může pustit dovnitř víc účtů. Každý, kdo se přihlásí, jedná jako vy, se stejnými chaty, pamětí, agentem a terminálem. Dejte každému vlastní profil nebo instanci Hermes.`,
        multiAccountDocs: 'Jeden vlastník na Hermes',
        lanMoved: origin =>
          `Přihlášení je stále zaregistrované pro adresu ${origin}, kterou už tento počítač nemá. Z jiných zařízení se proto nelze přihlásit. Novou adresu zaregistrujete volbou „Zastavit“ a poté „Spustit“.`,
        lanMovedTitle: 'Adresa se změnila'
      },
      userDevice: {
        section: 'Tento počítač',
        title: 'Vzdálené spouštění',
        description:
          'Nechte vzdálené agenty a agenty Cloud spouštět příkazy, upravovat soubory a používat aplikace na tomto počítači, se stejným schvalováním příkazů jako jinde.',
        overviewDescription: 'Spouštět příkazy, upravovat soubory a používat aplikace na tomto počítači',
        status: (os, shell) => `${os} · ${shell}`,
        noGitBash:
          'Ke spouštění příkazů zde je potřeba Git for Windows. Nainstalujte jej z git-scm.com a poté restartujte Hermes.',
        computerUseOn: 'Ovládání počítače je dostupné',
        computerUseOff: 'Ovládání počítače není dostupné',
        failed: 'Nastavení se nepodařilo změnit',
        notAsked: 'Zatím nezeptáno: Hermes se zeptá, až tento agent poprvé sáhne na tento počítač.'
      },
      title: 'Připojení k bráně',
      envOverride: 'řízeno proměnnými prostředí',
      intro:
        'Výchozí je místní připojení. Vzdálené připojení použijte, pokud má tato aplikace ovládat backend Hermes na jiném zařízení. Připojení k branám platí pro celý počítač; profily se načítají z připojených bran.',
      envOverrideTitle: 'Toto připojení určil způsob spuštění Hermesu.',
      envOverrideDesc:
        'Toto připojení zvolilo nastavení při spuštění mimo aplikaci, proto jsou níže uvedené možnosti jen pro čtení. Chcete-li je zde změnit, restartujte Hermes bez tohoto nastavení nebo požádejte správce konfigurace.',
      modeTitle: 'Režim připojení',
      localTitle: 'Místní brána',
      localDesc: 'Spustí soukromý backend Hermes na tomto počítači. Jde o výchozí režim, který funguje i offline.',
      remoteTitle: 'Vzdálená brána',
      remoteDesc: 'Připojí tuto desktopovou aplikaci ke vzdálenému backendu Hermes.',
      remoteAuthHint:
        'Hostované brány používají OAuth nebo uživatelské jméno a heslo; vlastní servery mohou používat token relace.',
      cloudTitle: 'Hermes Cloud',
      cloudDesc: 'Přihlaste se k Hermes Cloud a vyberte agenta ze svého účtu — není třeba vkládat URL.',
      cloudBrowserPendingTitle: 'Dokončete přihlášení v prohlížeči',
      cloudBrowserPendingDesc: 'Výchozí prohlížeč má otevřenou přihlašovací stránku Hermes Cloud.',
      cloudCopySignInLink: 'Kopírovat přihlašovací odkaz',
      cloudCancelSignIn: 'Zrušit přihlášení',
      cloudSignInLinkCopied: 'Přihlašovací odkaz zkopírován',
      cloudSignInLinkCopiedMessage: 'Vložte jej do prohlížeče a pokračujte v přihlášení.',
      cloudConnectFailed: 'K tomuto agentovi se nepodařilo připojit',
      cloudSignInFailed: 'Přihlášení k Hermes Cloud se nezdařilo',
      remoteUrlTitle: 'Vzdálená URL',
      remoteUrlDesc: 'Základní URL vzdáleného backendu. Jsou podporovány i předpony cest, například /hermes.',
      probing: 'Zjišťování způsobu ověřování brány…',
      probeError:
        'Hermes se k této adrese nemůže připojit. Zkontrolujte URL a zda je na druhém počítači spuštěný Hermes — možnosti přihlášení se zobrazí, jakmile odpoví.',
      signedIn: 'Přihlášeno',
      signIn: 'Přihlásit se',
      signOut: 'Odhlásit se',
      signInWith: provider => `Přihlásit se pomocí ${provider}`,
      authTitle: 'Ověření',
      authSignedInPassword:
        'Tato brána používá uživatelské jméno a heslo. Jste přihlášeni a relace se automaticky obnovuje.',
      authSignedInOauth: 'Tato brána používá OAuth. Jste přihlášeni a relace se automaticky obnovuje.',
      authNeedsPassword: 'Tato brána používá uživatelské jméno a heslo. Přihlaste se a autorizujte aplikaci.',
      authNeedsOauth: provider => `Tato brána používá OAuth. Přihlaste se pomocí ${provider} a autorizujte aplikaci.`,
      tokenTitle: 'Token relace',
      tokenDesc: 'Token relace používaný pro přístup přes REST a WebSocket. Prázdné pole zachová uložený token.',
      existingToken: value => `Existující token ${value}`,
      savedToken: 'uloženo',
      pasteSessionToken: 'Vložte token relace',
      plainTextConfirmTitle: 'Uložit token brány jako prostý text?',
      plainTextConfirmDesc:
        'V tomto počítači nebyla nalezena systémová klíčenka, takže by se token uložil nešifrovaně do souboru nastavení připojení a mohl by jej přečíst každý proces tohoto uživatele. Pro šifrované uložení nainstalujte nebo zapněte systémovou klíčenku (v Linuxu GNOME Keyring nebo KWallet).',
      plainTextConfirmAction: 'Uložit jako prostý text',
      plainTextStoredTitle: 'Token byl uložen jako prostý text',
      plainTextStoredDesc:
        'Zabezpečené úložiště není dostupné, proto je token v tomto počítači uložen nešifrovaně v souboru nastavení připojení. Pro šifrování nainstalujte nebo zapněte systémovou klíčenku (v Linuxu GNOME Keyring nebo KWallet).',
      keychainEncryptionTitle: 'Šifrovat uložené přihlašovací údaje systémovou klíčenkou',
      keychainEncryptionDesc:
        'Ve výchozím nastavení je vypnuto. Po zapnutí jsou tokeny bran a přihlašovací údaje šifrovány systémovou klíčenkou (Keychain Access, GNOME Keyring nebo Windows DPAPI). Systém může vyžádat oprávnění nebo heslo. Při vypnutí jsou údaje uloženy jako běžné soubory čitelné pouze vaším uživatelským účtem.',
      keychainEncryptionFailed: 'Nastavení šifrování se nepodařilo změnit',
      testRemote: 'Otestovat vzdálené připojení',
      saveForRestart: 'Uložit pro příští restart',
      saveAndReconnect: 'Uložit a znovu připojit',
      diagnostics: 'Diagnostika',
      diagnosticsDesc: 'Zobrazí soubor desktop.log ve správci souborů; hodí se při potížích se spuštěním brány.',
      openLogs: 'Otevřít protokoly',
      incompleteTitle: 'Neúplné nastavení vzdálené brány',
      incompleteSignIn: 'Před přepnutím zadejte vzdálenou URL a přihlaste se.',
      incompleteToken: 'Před přepnutím zadejte vzdálenou URL a token relace.',
      incompleteSignInTest: 'Před testováním zadejte vzdálenou URL a přihlaste se.',
      incompleteTokenTest: 'Před testováním zadejte vzdálenou URL a token relace.',
      enterUrlFirst: 'Nejprve zadejte vzdálenou URL.',
      restartingTitle: 'Připojení k bráně se restartuje',
      savedTitle: 'Nastavení brány bylo uloženo',
      restartingMessage: 'Hermes Desktop se připojí pomocí uloženého nastavení; okno aplikace zůstane otevřené.',
      savedMessage: 'Uloženo pro příští restart.',
      connectedTo: (baseUrl, version) => `Připojeno k ${baseUrl}${version ? ` · Hermes ${version}` : ''}`,
      reachableTitle: 'Vzdálená brána je dostupná',
      signedOutTitle: 'Odhlášeno',
      signOutUnconfirmed: 'Odhlášeno místně. Vzdálené odhlášení nebylo potvrzeno.',
      signedOutMessage: 'Relace vzdálené brány byla odstraněna.',
      failedLoad: 'Nastavení brány se nepodařilo načíst',
      signInFailed: 'Přihlášení se nezdařilo',
      signOutFailed: 'Odhlášení se nezdařilo',
      testFailed: 'Test vzdálené brány se nezdařil',
      applyFailed: 'Nastavení brány se nepodařilo použít',
      saveFailed: 'Nastavení brány se nepodařilo uložit',
      sshTitle: 'Připojení přes SSH',
      sshDesc:
        'Hermes se spustí na vzdáleném zařízení přes SSH a připojení se přesměruje do této aplikace. Na vzdáleném zařízení nemusíte nic ručně spouštět ani zpřístupňovat. Je vyžadován funkční přístup pomocí SSH klíče.',
      sshTrustHint:
        'První předložený klíč hostitele bude označen jako důvěryhodný a uložen; jeho pozdější změna připojení zablokuje.',
      sshHostTitle: 'Hostitel',
      sshHostDesc: 'Údaj ve tvaru uživatel@hostitel nebo alias Host ze souboru ~/.ssh/config.',
      sshHostPick: 'Vyberte hostitele…',
      sshHostPickTitle: 'Hostitel',
      sshHostPickDesc: 'Alias Host ze souboru ~/.ssh/config, případně možnost Vlastní pro ruční zadání.',
      sshHostCustom: 'Vlastní (zadat ručně)…',
      sshUserTitle: 'Uživatel',
      sshUserDesc: 'Prázdné pole použije ~/.ssh/config nebo aktuálního uživatele.',
      sshUserPlaceholder: 'ze souboru ~/.ssh/config',
      sshPortTitle: 'Port',
      sshPortDesc: 'Prázdné pole použije port 22 nebo port ze souboru ~/.ssh/config.',
      sshKeyTitle: 'Soubor identity',
      sshKeyDesc: 'Cesta k soukromému klíči. Prázdné pole použije ssh-agent nebo ~/.ssh/config.',
      sshHermesPathTitle: 'Cesta k Hermes (volitelné)',
      sshHermesPathDesc: 'Úplná cesta ke vzdálenému programu hermes. Prázdné pole použije automatické rozpoznání.',
      sshHermesPathPlaceholder: 'rozpoznat automaticky',
      sshTestConnection: 'Otestovat SSH',
      sshConnect: 'Připojit',
      sshButtonsHint: 'Uložení se použije při příštím spuštění. Připojení se obnoví okamžitě.',
      sshReachable: (host, platform) => `Dostupné: ${host} (${platform}) — Hermes nalezen`,
      sshIncompleteHost: 'Před připojením zadejte hostitele SSH.',
      sshErrUnreachable: 'Hostitel není přes SSH dostupný. Zkontrolujte hostitele, port a síťové připojení.',
      sshErrAuth:
        'Ověření SSH se nezdařilo. Načtěte klíč do ssh-agent (ssh-add) nebo nastavte IdentityFile v ~/.ssh/config; Hermes používá SSH bez interaktivních dotazů.',
      sshErrHostKey:
        'Klíč hostitele se od posledního připojení ZMĚNIL. Ověřte, že je to očekávané, potom spusťte ssh-keygen -R <host> a připojte se znovu.',
      sshErrNotInstalled:
        'Hermes není na vzdáleném hostiteli nainstalovaný. Nainstalujte jej příkazem curl -fsSL https://hermes-agent.nousresearch.com/install.sh | sh nebo nastavte cestu k Hermes.',
      sshErrPlatform:
        'Nepodporovaná vzdálená platforma. Režim SSH v Hermes Desktop podporuje vzdálené systémy Linux, macOS a Windows.',
      sshRetryPaused: seconds => `Opakování pozastaveno na ${seconds} s.`,
      sshErrTimeout: 'Časový limit připojení SSH vypršel. Hostitel může být nedostupný nebo uspaný.',
      sshErrUpdateRequired: 'Před připojením aktualizujte Hermes na vzdáleném hostiteli.',
      sshErrInteractiveAuth:
        'Tailscale SSH vyžaduje interaktivní ověření v prohlížeči. V Terminálu spusťte `ssh <host> true`, ověření dokončete a zkuste to znovu — Hermes spouští SSH neinteraktivně.',
      sshErrUnknown: 'Připojení SSH se nezdařilo.'
    },
    keys: {
      loading: 'Načítání API klíčů a přihlašovacích údajů…',
      failedLoad: 'API klíče se nepodařilo načíst',
      empty: 'V této kategorii zatím nic nenakonfigurováno.',
      customTitle: 'Vlastní klíče',
      customHint:
        'Proměnné prostředí v .env, které Hermes sám nedefinuje. Použijte je pro dovednosti, skripty, servery MCP nebo vlastní nástroje.',
      addCustomKey: 'Přidat vlastní klíč',
      customKeyName: 'Název proměnné',
      customKeyNamePlaceholder: 'např. MY_SERVICE_API_KEY',
      customKeyExists: 'Proměnná s tímto názvem už existuje.',
      invalidKeyName: 'Používejte jen písmena, číslice a podtržítka (musí začínat písmenem nebo podtržítkem).',
      add: 'Přidat'
    },
    search: {
      placeholder: 'Vyhledávání všech nastavení...',
      pill: 'Hledat',
      menuPlaceholder: 'Hledat v nastavení…',
      menuLabel: 'Hledat v nastavení',
      appearancePlaceholder: 'Hledat v nastavení vzhledu…',
      advancedPlaceholder: 'Hledat v pokročilém…',
      noResults: query => `Žádné nastavení neodpovídá „${query}“`,
      searchAll: 'Prohledat všechna nastavení',
      agentPrefix: 'Agent'
    },
    profileScope: {
      appliesTo: 'Platí pro',
      editsProfile: profile => `Změny na této stránce platí pro profil „${profile}“.`
    },
    mcp: {
      loading: 'Načítání MCP serverů…',
      invalidJson: 'Neplatný MCP JSON',
      saveFailed: 'Uložení se nezdařilo',
      removeFailed: 'Odstranění se nezdařilo',
      reloadFailed: 'Opětovné načtení MCP se nezdařilo',
      savedTitle: 'Server MCP byl uložen',
      savedMessage: name => `${name} bude platit po opětovném načtení MCP.`,
      disabled: 'vypnuto',
      name: 'Název',
      serverJson: 'JSON serveru',
      remove: 'Odebrat',
      test: 'Otestovat připojení',
      capabilitySummary: (tools, prompts, resources) =>
        `${[`${tools} ${tools === 1 ? 'nástroj' : tools >= 2 && tools <= 4 ? 'nástroje' : 'nástrojů'}`, ...(prompts ? [`${prompts} ${prompts === 1 ? 'prompt' : prompts >= 2 && prompts <= 4 ? 'prompty' : 'promptů'}`] : []), ...(resources ? [`${resources} ${resources === 1 ? 'zdroj' : resources >= 2 && resources <= 4 ? 'zdroje' : 'zdrojů'}`] : [])].join(', ')} povoleno`,
      costTokens: tokens => `přibližně ${tokens} tokenů na volání`,
      usage30d: uses => `Použití za 30 dní: ${uses}`,
      statusConnecting: 'Připojování…',
      statusNeedsAuth: 'Potřebuje ověření',
      statusError: 'Chyba',
      statusOff: 'Vypnuto',
      allServers: 'Všechny servery',
      authenticatedTitle: 'Ověřeno',
      authenticatedMessage: (server, count) =>
        `${server}: ${count} ${count === 1 ? 'nástroj' : count >= 2 && count <= 4 ? 'nástroje' : 'nástrojů'}`,
      authenticate: 'Ověřit',
      noOutput: 'Zatím žádný výstup.',
      deepLinkTitle: 'Přidat MCP server?',
      deepLinkDescription:
        'Odkaz požaduje přidání tohoto serveru MCP do Hermesu. Zkontrolujte přesnou konfiguraci níže — pochází z odkazu, nikoli od Hermesu.',
      deepLinkStdioWarning:
        'Tento server spustí na vašem počítači lokální proces s příkazem uvedeným níže. Pokračujte pouze v případě, že důvěřujete jeho zdroji.',
      deepLinkConfirm: 'Přidat server',
      deepLinkNameInvalid: 'Jména používají 1-64 písmen, číslic, teček, pomlček nebo podtržek.',
      deepLinkNameConflict: name => `Server s názvem ${name} již existuje. Zvolte jiný název nebo akci zrušte.`,
      deepLinkErrorTitle: 'Odkaz pro instalaci MCP byl odmítnut',
      deepLinkErrorName: 'Název serveru v odkazu chybí nebo je neplatný.',
      deepLinkErrorConfig: 'Konfigurace v odkazu není platný JSON kódovaný v base64.',
      deepLinkErrorShape: 'Konfigurace musí být objekt JSON s textovým polem `url` nebo `command`.',
      deepLinkErrorUrl: 'Povoleny jsou pouze URL serverů http:// a https://.',
      deepLinkErrorTooLarge: 'Konfigurační zatížení přesahuje limit 32KB.',
      keepSignIn: 'Zachovat přihlášení',
      signInKept: server => `Hermes dál používá vaše předchozí přihlášení k serveru ${server}.`,
      signedOut: server => `Odhlášení ze serveru ${server} proběhlo úspěšně.`
    },
    model: {
      setupProviderFallback: 'poskytovatel',
      setUpProvider: name => `Nastavit ${name}`,
      staleAuxBefore: (count, names) =>
        count === 1
          ? `${count} pomocná úloha (${names}) stále běží na `
          : `Pomocné úlohy (${count}; ${names}) stále běží na `,
      staleAuxAfter: ', nikoli na hlavním modelu.',
      staleAuxOtherProviders: 'jiní poskytovatelé',
      moaEnabled: 'Povoleno',
      moaSetDefault: 'Nastavit jako výchozí',
      moaNewPresetPlaceholder: 'nová předvolba',
      moaAddPreset: 'Přidat předvolbu',
      customModel: 'Vlastní model…',
      customModelPlaceholder: 'ID modelu',
      chooseFromList: 'Vybrat ze seznamu',
      moaDefault: 'Výchozí:',
      moaReferenceToggle: (enabled, index) => `${enabled ? 'Vypnout' : 'Zapnout'} referenci ${index}`,
      moaReferenceTitle: index => `Reference ${index}`,
      moaAddReference: 'Přidat referenční model',
      loading: 'Načítání konfigurace modelu…',
      appliesDesc: 'Platí pro nové relace. Aktivní chat můžete přepnout pomocí výběru modelu v editoru zprávy.',
      provider: 'Poskytovatel',
      model: 'Model',
      applying: 'Používání…',
      mainAppliedTitle: 'Hlavní model aktualizován',
      mainAppliedMessage: model => `Nové relace budou používat ${model}.`,
      defaultsLabel: 'Výchozí',
      reasoning: 'Uvažování',
      reasoningOff: 'Vypnuto',
      speed: 'Rychlost',
      speedStandard: 'Standardní',
      defaultsFailed: 'Selhalo uložení výchozích hodnot modelu',
      loadFailed: 'Nelze načíst modely',
      restartRequired: 'Tento backend po aktualizaci běží starý kód. Restartujte jej pro načtení nového kódu.',
      restartBackend: 'Restartovat backend',
      restartingBackend: 'Restartování backendu…',
      restartFailed: 'Nelze restartovat backend',
      auxiliaryTitle: 'Pomocné modely',
      resetAllToMain: 'Obnovit vše na hlavní',
      staleAuxDismiss: 'Znovu nezobrazovat',
      auxiliaryDesc:
        'Pomocné úlohy ve výchozím nastavení používají hlavní model. Jednotlivým úlohám můžete přiřadit vlastní model.',
      setToMain: 'Nastavit na hlavní',
      change: 'Změnit',
      autoUseMain: 'auto · použití hlavního modelu',
      inheritMainEffort: 'zdědit · úsilí hlavního modelu',
      inheritsFrom: task => `dědí z ${task}`,
      followTask: task => `Převzít z ${task}`,
      providerDefault: '(výchozí nastavení poskytovatele)',
      fallbackAdd: 'Přidat zálohu',
      fallbackEmpty: 'Nejsou nastavené žádné záložní modely — výchozí model se používá, dokud neselže.',
      notInCatalog: 'Model není uveden v katalogu tohoto poskytovatele. Požadavky mohou přejít na záložní model.',
      moaTitle: 'Směs agentů',
      moaPreset: 'Předvolba',
      moaDescription:
        'Nastavte pojmenované předvolby zobrazované jako modely poskytovatele Směs agentů. Agregátor je výkonný model — provádí každý krok smyčky nástrojů a jeho poskytovateli se účtuje téměř celá cena běhu. Referenční modely ve výchozím nastavení radí jednou za tah uživatele.',
      moaAggregator: 'Agregátor',
      moaAggregatorBilled: 'model provádějící běh · účtuje se za běh',
      moaReferenceHint: 've výchozím nastavení radí jednou za tah',
      moaNotConnected: 'Nepřipojeno',
      moaOpenProviders: 'Otevřít poskytovatele',
      tasks: {
        vision: { label: 'Vize', hint: 'Analýza obrazu' },
        compression: { label: 'Komprese', hint: 'Zhuštění kontextu' },
        approval: {
          label: 'Schválení',
          hint: 'Chytré automatické schvalování'
        },
        mcp: { label: 'MCP', hint: 'Směrování nástrojů MCP' },
        title_generation: { label: 'Generování názvů', hint: 'Názvy relací' },
        review: { label: 'Kontrola', hint: 'Subagent pro kontrolu /review' },
        voice_chat: {
          label: 'Hlasový chat',
          hint: 'Odpovědi namluvené v hlasovém režimu'
        },
        triage_specifier: {
          label: 'Upřesňovač třídění',
          hint: 'Rozpracování specifikace Kanbanu'
        },
        kanban_decomposer: {
          label: 'Rozklad úloh v Kanbanu',
          hint: 'Rozklad úloh'
        },
        profile_describer: {
          label: 'Popisovač profilu',
          hint: 'Automatické popisy profilů'
        },
        curator: { label: 'Kurátor', hint: 'Přezkum využití dovedností' }
      },
      subagents: {
        inherit: 'Zdědit z hlavního agenta',
        modelOnly: 'Vlastní model (použít přihlašovací údaje rodiče)',
        providerLabel: 'Poskytovatel subagentů',
        modelLabel: 'Model subagentů',
        direct: 'Přímý koncový bod (přepsat)',
        customProvider: 'Vlastní poskytovatel…',
        customProviderLabel: 'Vlastní poskytovatel subagentů',
        parentModel: 'Použít model rodiče',
        parentModelWarning:
          'Zvolený poskytovatel musí model rodiče podporovat. Trasa pouze přes poskytovatele může selhat, pokud je model nekompatibilní. Pokud si tento poskytovatel nastavuje vlastní výchozí model, subagenti použijí ten.',
        directActive:
          'Je aktivní přímý koncový bod a má přednost před uloženým poskytovatelem. Dokud je tento režim zvolený, jeho koncový bod i přihlašovací údaje se zachovají.',
        directClear:
          'Použitím této trasy se vymaže přímý koncový bod i jeho uložený klíč. Ostatní nastavení požadavků zůstávají.',
        catalogFailed: 'Katalog modelů není dostupný. Zadejte poskytovatele a model ručně, nebo to zkuste znovu.',
        draftHint: 'Změny zůstanou místní, dokud se nepoužijí.',
        routing: {
          title: 'Směrování',
          settingsTitle: 'Výchozí hodnoty pro subagenty',
          intro: 'Jak každý subagent získá svůj model.',
          modes: {
            default: {
              label: 'Výchozí',
              description: 'Každý subagent běží na modelu pro subagenty níže.'
            },
            model_map: {
              label: 'Trasy modelů',
              description: 'Pojmenujte několik modelů. Agent pro každého subagenta jeden vybere.'
            },
            profile_routes: {
              label: 'Trasy profilů',
              description: 'Subagenti běží jako některý z vašich profilů, s vlastním modelem, dovednostmi a klíči.'
            }
          },
          inUse: 'Používá se',
          plugin: 'Plugin',
          pluginMissing: 'Trasy modelů a Trasy profilů pocházejí z pluginu Rozšířená delegace.',
          pluginDisabled: 'Rozšířená delegace je nainstalovaná, ale pro tento profil je vypnutá.',
          pluginNotLoaded: 'Rozšířená delegace je zapnutá, ale Hermes ji ještě nenačetl. Restartujte Hermes.',
          installPlugin: 'Nainstalovat plugin',
          installUnavailable:
            'Rozšířená delegace zatím není v katalogu pluginů. Nainstalujte ji přes Možnosti › Pluginy.',
          enablePlugin: 'Zapnout',
          enableFailed: 'Rozšířenou delegaci se nepodařilo zapnout',
          modeFailed: 'Trasy subagentů se nepodařilo změnit',
          loadFailed: 'Trasy subagentů se nepodařilo načíst',
          blockedPill: 'Neběží',
          blockedDetail:
            'Tento režim je uložený, takže Hermes odmítne všechny subagenty, místo aby potichu použil Výchozí.',
          blockedMissing: 'Subagenti se nespustí, dokud nebude nainstalovaná Rozšířená delegace.',
          blockedDisabled: 'Subagenti se nespustí, dokud pro tento profil nezapnete Rozšířenou delegaci.',
          blockedNotLoaded: 'Subagenti se nespustí, dokud Hermes nenačte Rozšířenou delegaci. Restartujte Hermes.',
          blockedUnavailable: label =>
            `Subagenti se nespustí, dokud tady ${label} nepoběží. Jeho plugin hlásí, že nemůže.`,
          blockedUnregistered: name =>
            `Subagenti se nespustí, dokud nebude nainstalovaný a zapnutý plugin, který poskytuje „${name}“.`,
          thirdPartyDescription: 'Z pluginu. Jeho nastavení najdete u daného pluginu.',
          modelRoutesTitle: 'Trasy modelů',
          modelRoutesEmpty: 'Zatím žádné trasy. Dokud nějakou nepřidáte, subagenti používají model hlavního agenta.',
          addRoute: 'Přidat trasu',
          editRoute: 'Upravit',
          makeDefault: 'Nastavit jako výchozí',
          deleteRoute: 'Smazat',
          defaultBadge: 'Výchozí',
          routeActions: name => `Akce pro ${name}`,
          deleteConfirmTitle: name => `Smazat trasu „${name}“?`,
          deleteConfirmBody: 'Subagenti už ji nebudou moci zvolit.',
          deleteConfirmNextDefault: name => `Je to výchozí trasa, takže se výchozí stane „${name}“.`,
          deleteConfirmAction: 'Smazat trasu',
          saveFailed: 'Trasy se nepodařilo uložit',
          baseUrlRoute: url => `koncový bod ${url}`,
          dialogNew: 'Nová trasa modelu',
          dialogEdit: 'Upravit trasu modelu',
          dialogDesc: 'Agent čte název a popis a podle nich rozhodne, kterou trasu subagent použije.',
          nameLabel: 'Název',
          namePlaceholder: 'např. rychly',
          nameHint: 'Krátký, bez mezer. Agent volí trasy podle tohoto názvu.',
          descriptionLabel: 'Kdy ji použít',
          descriptionPlaceholder: 'např. Levné a rychlé: vyhledávání, shrnutí, jednoduché úpravy.',
          descriptionHint: 'Jeden řádek, který agent přečte před volbou.',
          providerLabel: 'Poskytovatel',
          providerPlaceholder: 'Zvolte poskytovatele',
          modelLabel: 'Model',
          effortLabel: 'Úsilí uvažování',
          effortInherit: 'Výchozí pro subagenty',
          tierLabel: 'Rychlost',
          tierNormal: 'Normální',
          tierFast: 'Rychlý',
          tierUltrafast: 'Velmi rychlý',
          tierHint: 'Jen u modelů, které to nabízejí.',
          daybreakLabel: 'Daybreak',
          daybreakOff: 'Vypnuto',
          daybreakOn: 'Zapnuto',
          daybreakHint: 'Důvěryhodný přístup OpenAI se sníženými pojistkami, pouze pro tuto trasu.',
          daybreakUnlisted:
            'Tento model není pro Daybreak na vašem účtu v nabídce. Vypněte ho, nebo zvolte jiný model.',
          daybreakNeedsPlugin:
            'Váš plugin Rozšířená delegace zatím trasy Daybreak neumí. Aktualizujte ho, nebo to vypněte.',
          contextLabel: 'Kontext',
          contextStandard: 'Standardní',
          contextExtended: size => `Rozšířený (${size})`,
          contextHint: 'Větší kontextové okno jen pro tuto trasu; spotřebuje více z vašeho tarifu na tah.',
          optional: 'nepovinné',
          errors: {
            required: 'Povinné',
            spaces: 'Bez mezer',
            duplicate: 'Jiná trasa už tento název používá'
          },
          saveRoute: 'Uložit trasu',
          createRoute: 'Přidat trasu',
          profileRoutesTitle: 'Profily, jako které mohou subagenti běžet',
          profileRoutesHint: 'Každý zaškrtnutý profil přináší vlastní model, dovednosti, personu a klíče.',
          profileDescriptionPlaceholder: 'Kdy ji použít (nepovinné)',
          profileDefault: 'Výchozí',
          profileEmpty: 'Zatím žádné další profily. Vytvořte je v liště profilů.',
          profileMissing: name => `${name} (profil už neexistuje)`,
          inactiveTitle: 'V tomto režimu se nepoužívá',
          inactiveModelMap: route =>
            `Trasy modelů určují model každého subagenta. Subagenti bez trasy použijí „${route}“.`,
          inactiveProfiles: profile =>
            `Trasy profilů určují profil každého subagenta. Subagenti bez profilu běží jako „${profile}“.`,
          inactiveModelMapNoDefault:
            'Trasy modelů určují model každého subagenta. Subagenti bez trasy použijí model hlavního agenta.',
          inactiveProfilesNoDefault:
            'Trasy profilů určují profil každého subagenta. Subagenti bez profilu použijí model hlavního agenta.',
          inactivePlugin: label => `Model každého subagenta určuje ${label}, takže toto nastavení se neuplatní.`,
          useDefault: 'Přepnout na Výchozí'
        }
      }
    },
    localModels: {
      connectionChanged: 'Připojení místních modelů se změnilo',
      title: 'Místní modely',
      runtimeTitle: 'Místní runtime',
      runtimeReady: backend => `Připraveno · ${backend}`,
      serverRunning: 'Spuštěno',
      runtimeInstalled: 'Nainstalovaný runtime llama.cpp',
      runtimeInstalledDetail: (tag, backend) =>
        `Sestavení ${tag}, backend ${backend}. Hermes server spouští a spravuje za vás.`,
      installTitle: 'Nainstalovat lokální runtime',
      installDetail:
        'Stáhne inferenční engine llama.cpp o velikosti několika stovek MB. Stažené modely běží výhradně na tomto počítači; nevyžadují účet a žádná data jej neopustí.',
      installAction: 'Nainstalovat runtime',
      installing: 'Instalace runtime...',
      installFailed: 'Instalace runtime selhala',
      hardwareTitle: 'Tento stroj',
      hardwareTitleOn: machine => `Hardware počítače ${machine}`,
      installDetailOn: machine =>
        `Do počítače ${machine} se stáhne inferenční engine llama.cpp (několik stovek MB). Stažené modely poběží výhradně na počítači ${machine} a nebudou vyžadovat účet.`,
      quickstartDetailOn: (model, size, machine) =>
        `Jediným kliknutím na počítači ${machine} nainstalujete místní engine, stáhnete model ${model} (${size}) a nastavíte ho jako výchozí pro nové chaty.`,
      quickstartDetailReadyOn: (model, machine) =>
        `Jediným kliknutím nastavíte ${model} jako výchozí model pro nové chaty. Vše běží na počítači ${machine}.`,
      hardwareLoading: 'Kontrola hardwaru…',
      vram: label => `${label} — paměť GPU`,
      ram: label => `${label} — RAM`,
      unifiedMemory: 'Jednotná paměť',
      modelsTitle: 'Modely',
      recommended: 'Doporučené',
      recommendedReason: {
        'product-default': 'Výchozí model pro tento stroj, zvolený jeho výrobcem.',
        'best-quality-resident':
          'Nejkvalitnější model, který běží plnou rychlostí pouze na vaší grafické kartě. Doporučení vyvažuje kvalitu a předpokládanou rychlost na tomto hardwaru.',
        'speed-gated-quality':
          'Kvalitnější model se do tohoto počítače vejde, ale kvůli propustnosti paměti by odpovídal příliš pomalu — toto je nejlepší model, který zůstává rychlý.'
      },
      noRecommendationTitle: 'Pro tento počítač není dostupné automatické doporučení',
      noRecommendationDetail:
        'Automatické nastavení vyžaduje pečlivě vybraný model, který se celý vejde do paměti GPU nebo do sdílené paměti. Stále můžete vybrat model níže nebo procházet další modely.',
      noRecommendationAction: 'Procházet modely',
      downloaded: 'Staženo',
      downloadAction: size => `Stáhnout · ${size}`,
      downloadProgress: (done, total) => `${done} z ${total}`,
      downloadStatusRunning: 'Stahování',
      downloadSpeed: rate => `${rate}`,
      downloadEta: time => `zbývá ~${time}`,
      downloadEtaSeconds: count => `${count} s`,
      downloadEtaMinutes: count => `${count} min`,
      downloadEtaHours: (hours, minutes) => (minutes ? `${hours} h ${minutes} min` : `${hours} h`),
      downloadPausedLabel: 'Pozastaveno',
      downloadPauseAction: 'Pozastavit',
      downloadResumeAction: 'Pokračovat',
      downloadDoneToast: model => `${model} je připraven.`,
      installDoneToast: 'Místní runtime nainstalován a připraven.',
      quickstartTitle: 'Spusťte model na tomto stroji',
      quickstartDetail: (model, size) =>
        `Jedno kliknutí nastaví vše: místní motor, ${model} (${size} ke stažení), a výchozí pro nové rozhovory. Nic neopustí tento počítač.`,
      quickstartDetailReady: model =>
        `Jediným kliknutím nastavíte ${model} jako výchozí model pro nové chaty. Vše běží na tomto počítači.`,
      quickstartAction: 'Nastavit',
      quickstartConfigure: 'Chci vybrat sám',
      quickstartDoneToast: model => `${model} je nastaven. Nové chaty nyní používají tento počítač.`,
      quickstartFailed: 'Nastavení lokálního modelu selhalo',
      quickstartStageEngine: 'Motor',
      quickstartStageModel: 'Model',
      quickstartStageFinish: 'Dokončit',
      useAction: 'Použít',
      activePill: 'Výchozí',
      updateTitle: 'Dostupná aktualizace motoru',
      updateDetail: (next, current) =>
        `Nejnovější sestavení llama.cpp (${next}) je připraveno k instalaci; používáte ${current}. Modely lze používat i během stahování.`,
      updateSameBuildDetail: tag =>
        `Hermes teď přibalí llama.cpp ${tag} včetně souborů, které potřebuje ke spuštění. Aktualizace stáhne motor znovu; modely fungují i během stahování.`,
      updateAction: 'Aktualizovat motor',
      updating: 'Aktualizace motoru…',
      upToDateTitle: 'Motor je aktuální',
      upToDateDetail: (tag, backend) => `Používáte llama.cpp ${tag} (${backend}).`,
      activeDetail: 'Nové chaty používají tento model. Načte se po odeslání první zprávy.',
      activeNotLoaded: 'Načte se na první zprávu',
      loadedPill: 'V paměti',
      placementResident: 'Vše na GPU',
      placementSpilled: 'částečně ve RAM',
      placementResidentTip: 'Při tomto kontextovém okně běží celý model v paměti GPU — plnou rychlostí.',
      placementSpilledTip:
        'Část tohoto modelu běží ze systémové paměti RAM. Funguje to, ale pomaleji. Kompaktnější sestavení nebo menší kontextové okno by se vešly celé.',
      loadingPill: 'Načítání…',
      ejectTip: 'Uvolnit paměť GPU (model se znovu načte při další zprávě)',
      ejected: 'Model byl uvolněn z paměti GPU.',
      ejectFailed: 'Nelze vyložit model',
      stopServer: 'Zastavit server',
      startServer: 'Spustit server',
      runtimeRunningDetail:
        'Místní server běží. Jeho vypnutím se uvolní veškerá paměť GPU a nové chaty nebudou moci používat místní modely, dokud jej znovu nezapnete.',
      serverStopped: 'Místní server byl zastaven a paměť GPU uvolněna.',
      serverStarted: 'Místní server běží.',
      serverStopFailed: 'Nelze zastavit lokální server',
      serverStartFailed: 'Nelze spustit lokální server',
      activating: 'Aktivace…',
      activateFailed: model => `Nelze přepnout na ${model}`,
      activateDoneToast: model => `Pro nové chaty je nyní aktivní ${model}.`,
      downloadFailed: model => `Stažení modelu ${model} se nezdařilo`,
      downloadPauseFailed: model => `Stahování modelu ${model} se nepodařilo pozastavit`,
      downloadResumeFailed: model => `Ve stahování modelu ${model} se nepodařilo pokračovat`,
      pillFitsGpu: 'Sedí na GPU',
      pillUsesRam: 'Používá systémovou paměť RAM',
      pillTooBig: 'Příliš velký pro tento stroj',
      browseTitle: 'Najít další modely',
      browseHint:
        'Prohledá všechny modely na Hugging Face. Stažené modely se automaticky přizpůsobí tomuto počítači, ale nebyly námi otestovány.',
      browsePlaceholder: 'Vyhledávání modelů podle jména nebo autora...',
      browseSearching: 'Hledání na Hugging Face',
      browseListing: 'Načítání souborů modelu',
      browseShowFiles: 'Zobrazit soubory',
      browseRefresh: 'Obnovit',
      browseDownloads: 'stažení',
      browseLikes: 'lajků',
      browseGated: 'vyžaduje přihlášení k Hugging Face',
      browseNoGguf: 'Nebyly nalezeny žádné kompatibilní soubory modelů.',
      browseFitUnknown: 'Neznámé',
      browseAlreadyDownloaded: 'Již staženo',
      addedByYou: 'Přidali jste',
      browseDownloadStarted: 'Stahování {name}',
      browseDownloadAria: 'Stáhnout {name}',
      sideloadButton: 'Přidat modelový soubor',
      sideloadTitle: 'Vyberte soubor modelu GGUF',
      sideloadDone: 'Přidán model {name}.',
      sideloadAlreadyPresent: 'Už je ve vaší knihovně.',
      pillFullContext: max => `Plný kontext ${max}`,
      pillFullContextTip: 'Spouští se na kompletním kontextovém okně modelu od začátku',
      pillUpTo: max => `Až ${max} kontextu`,
      pillGrowsTip: 'Automaticky se zvětšuje podle potřeby konverzace',
      pillVision: 'Podpora obrázků',
      deleteAction: 'Smazat model',
      deleteConfirm: model => `Smazat ${model} z disku?`,
      deleted: model => `${model} vymazáno.`,
      deleteFailed: 'Model se nepodařilo smazat.'
    },
    billing: {
      perMonth: amount => `${amount}/měsíc`,
      creditsPerMonth: amount => `${amount} kreditů/měsíc`,
      usageLabel: label => `Využití: ${label}`,
      freeTier: {
        signIn: 'Přihlásit se',
        title: 'Používáte bezplatnou úroveň Nous',
        message: 'Přihlaste se účtem Nous a odemkněte další modely a nástroje.',
        caption:
          'Běží na nous/welcome včetně konektorů. Přihlášením si konektory ponecháte a získáte nástroje vyžadující účet i všechny ostatní modely.',
        name: 'Nous · bezplatná úroveň',
        footnote:
          'Bezplatná úroveň nemá zůstatek ani žádné platby. Platby a využití se zobrazí po přihlášení účtem Nous.',
        plan: 'Bezplatná úroveň',
        model: 'Model',
        connectors: 'Konektory',
        included: 'Zahrnuto'
      },
      amountValidation: {
        reloadTo: 'Doplnit na',
        greaterThanThreshold: 'Cílová částka doplnění musí být vyšší než prahová hodnota.',
        decimal: label => `${label}: zadejte částku v dolarech s nejvýše 2 desetinnými místy.`,
        positive: label => `${label}: částka musí být vyšší než 0 $.`,
        minimum: (label, amount) => `${label}: minimum je ${amount}.`,
        maximum: (label, amount) => `${label}: maximum je ${amount}.`
      },
      stepUp: {
        openVerification: 'Otevřít ověřovací stránku',
        dismiss: 'Zavřít',
        waiting: 'Čeká se na ověřovací odkaz…',
        verify: 'Pokračujte ověřením',
        deniedTitle: 'Ověření nebylo schváleno',
        deniedBody: 'Ověření skončilo bez povolení vzdálených plateb pro tento terminál.',
        successTitle: 'Ověření dokončeno',
        successBody: 'Vzdálené platby jsou pro tento terminál povoleny.'
      },
      charge: {
        added: amount => (amount ? `Přidáno $${amount}.` : 'Kredity přidány.'),
        failedTitle: 'Platba se nezdařila',
        unconfirmedTitle: 'Výsledek platby není potvrzen',
        unconfirmedBody: message =>
          `${message} Výsledek poslední platby není potvrzen — před dalším pokusem zkontrolujte zůstatek a historii.`,
        checkTitle: 'Platbu se nepodařilo zkontrolovat',
        checkBody: 'Platbu se nepodařilo zkontrolovat.',
        untrackedTitle: 'Platbu nelze sledovat',
        untrackedBody: 'Fakturační služba požadavek přijala, ale nevrátila ID platby.',
        timeoutTitle: 'Zpracování pokračuje i po 5 minutách',
        timeoutBody: 'Platba může být stále dokončena. Před opakováním zkontrolujte portál.',
        authenticationRequired: 'Vaše banka vyžaduje ověření (3DS). Dokončete je na portálu.',
        expired: 'Platnost karty vypršela. Aktualizujte ji na portálu.',
        declined: 'Karta byla zamítnuta. Zkuste na portálu jinou kartu.',
        failedBody: reason => `Platba neproběhla (${reason}).`
      },
      title: 'Fakturace',
      preview: 'náhled',
      summary: {
        balance: 'Zůstatek',
        plan: 'Tarif',
        autoRefill: 'Automatické doplňování'
      },
      sections: {
        invoices: 'Faktury',
        plan: 'Tarif',
        paymentAndCredits: 'Platby a kredity',
        usage: 'Použití'
      },
      usage: { title: 'Použití' },
      buyCredits: {
        customAmount: 'Vlastní množství kreditů',
        title: 'Koupit kredity',
        buyButton: 'Koupit',
        portalAction: 'Dobít kredity',
        processing: 'Zpracovává se… kontroluje se vypořádání',
        added: amount => `Přidáno ${amount}. Zůstatek se aktualizuje.`,
        retry: 'Zkusit znovu',
        openPortal: 'Otevřít portál'
      },
      plan: {
        title: 'Tarify',
        changePlan: 'Změnit tarif',
        viewPlans: 'Zobrazit tarify',
        backAria: 'Zpět k fakturaci',
        current: 'Aktuální tarif',
        scheduled: 'Naplánováno',
        empty: 'Momentálně nejsou dostupné žádné tarify, na které lze přejít.',
        undo: 'Vrátit zpět',
        undoing: 'Vrací se zpět…',
        downgrade: 'Přejít na nižší tarif',
        confirmDowngrade: 'Potvrdit přechod na nižší tarif',
        tryAgain: 'Zkusit znovu',
        checkingChange: 'Kontrola změny…',
        cannotChange: 'Tuto změnu zde nelze provést.',
        alreadyOn: name => `Tarif ${name} už používáte — není co měnit.`,
        notScheduleable: 'Tuto změnu zde nelze naplánovat.',
        scheduling: 'Plánování…',
        cancel: 'Zrušit',
        effectScheduled: (targetName, effectiveAt, creditsDelta) =>
          `Změna na ${targetName} — platí od ${effectiveAt}. Nyní se nic neúčtuje; až do té doby vám zůstává aktuální tarif.${creditsDelta ? ` Měsíční kredity se změní: ${creditsDelta}.` : ''}`
      },
      keepGoingOnCredits: {
        title: 'Pokračovat z kreditů',
        description: 'Po vyčerpání zahrnutého využití čerpat vaše kredity. Vypnuto: Hermes počká na obnovení limitu.',
        approveInBrowser: 'Změnu potvrdíte schválením Remote Spending v prohlížeči. Projeví se hned po schválení.',
        openAgain: 'Otevřít znovu',
        cancel: 'Zrušit',
        approvedRetry: 'Remote Spending je schváleno, ale změna se neuložila.',
        tryAgain: 'Zkusit znovu'
      },
      autoReload: {
        threshold: 'Prahová hodnota',
        thresholdAria: 'Práh automatického doplnění',
        reloadTo: 'Doplnit na',
        reloadToAria: 'Cílová částka automatického doplnění',
        turnOffConfirm: 'Vypnout automatické doplňování?',
        turnOff: 'Vypnout',
        disable: 'Zakázat',
        updated: 'Automatické doplňování bylo aktualizováno.',
        turnedOff: 'Automatické doplňování bylo vypnuto.',
        manage: 'Spravovat',
        save: 'Uložit',
        saving: 'Ukládání…',
        cancel: 'Zrušit'
      },
      state: {
        notice: {
          loggedOut: {
            title: 'Připojte účet Nous',
            message: 'Přihlaste se účtem Nous a uvidíte zde svůj zůstatek, tarif a využití.',
            action: 'Přihlásit se'
          },
          openPortal: 'Otevřít portál ↗',
          noCard: {
            title: 'Není uložena platební metoda',
            message:
              'Dokud nepřidáte kartu, nákup kreditů a automatické doplňování zůstanou vypnuté. Kartu přidejte na portálu.',
            action: 'Přidat kartu ↗'
          }
        },
        paymentMethod: {
          title: 'Platební metoda',
          description: 'Správa karty používané pro doplňování a obnovení předplatného.',
          addAction: 'Přidat platební metodu',
          updateAction: 'Aktualizovat',
          manageAction: 'Spravovat',
          managePaymentMethodAction: 'Spravovat platební metodu',
          provenance: {
            autoRefill: 'karta pro automatické doplňování',
            customerDefault: 'výchozí karta zákazníka',
            subPin: 'karta předplatného',
            suffix: label => ` – ${label}`
          }
        },
        buyCredits: {
          description: 'Jednorázová platba kartou, která se dnes přičte k zůstatku.'
        },
        autoRefill: {
          title: 'Doplnit při nízkém zůstatku',
          genericDescription: 'Automaticky doplňuje zůstatek, když klesne pod nastavenou hranici.',
          offPill: 'Vypnuto',
          enabledPill: 'Povoleno',
          notAvailablePill: '—',
          manageCaption: 'Automatické doplňování spravujte na portálu.',
          turnOnCaption: 'Zapněte automatické doplňování na portálu',
          chargesDescription: (reloadTo, threshold) =>
            `Při poklesu zůstatku pod ${threshold} se automaticky strhne částka pro doplnění na ${reloadTo}.`,
          distinctCardCaption: cardLabel =>
            `Automatické doplňování účtuje kartu ${cardLabel} — zkontrolujte na portálu`,
          distinctCardFallback: 'jiná karta',
          reconcileAction: 'Porovnat ↗'
        },
        usage: {
          subscriptionCredits: {
            title: 'Kredity předplatného',
            barLabel: 'Zbývající kredity předplatného',
            captionResets: date => `Obnoví se ${date}`,
            valueOf: (remaining, monthly) => `Zbývá ${remaining} z ${monthly}`,
            valueOver: (remaining, monthly, over) => `Zbývá ${remaining} z ${monthly} · překročeno o ${over}`
          },
          topupCredits: {
            title: 'Dobité kredity',
            caption: 'Bez omezení platnosti'
          },
          monthlyCap: {
            title: 'Měsíční limit výdajů',
            barLabel: 'Využití měsíčního limitu výdajů',
            captionDefault: 'Výchozí strop',
            captionSpending: 'Měsíční vzdálené výdaje',
            valueUsed: (spent, limit) => `Využito ${spent} z ${limit}`
          },
          window: {
            today: 'Dnes',
            week: 'Tento týden',
            month: 'Tento měsíc',
            topTier: 'Velké modely (měsíčně)',
            barLabel: title => `${title} — využité zahrnuté využití`,
            captionPaused: 'Pozastaveno: platba předplatného selhala',
            captionPausedOther: 'Pozastaveno: viz Fakturace na portálu',
            captionTopTierUsedUp: 'Měsíční příděl vyčerpán, zbytek hradí kredity',
            captionTopTierUsedUpKeepGoingOff: 'Měsíční příděl vyčerpán, ostatní zahrnuté modely dál fungují',
            captionResetsIn: duration => `Obnoví se za ${duration}`,
            captionIncluded: 'Zahrnuté využití',
            valueUsed: percent => `vyčerpáno ${percent}`
          }
        },
        planCard: {
          freeTier: 'Zdarma',
          chooseAction: 'Vybrat ↗',
          adjustPlanAction: 'Upravit tarif ↗',
          unavailableCaption: 'Podrobnosti předplatného nejsou dostupné; portál lze přesto otevřít.',
          downgradeCaption: (tierName, when) => `Přechod na ${tierName} proběhne ${when}.`,
          cancellationCaption: when => `Bude zrušeno ${when}.`,
          renewsCaption: date => `Obnoví se ${date}`,
          noSubscriptionCaption: 'Žádné aktivní předplatné — placené modely čerpají dobité kredity.'
        }
      },
      errors: {
        consentRequired: {
          title: 'Je vyžadováno potvrzení karty',
          message: 'Potvrďte na portálu tuto kartu pro platby z terminálu'
        },
        insufficientScope: {
          title: 'Vzdálené platby vyžadují schválení',
          message: 'Je nutné povolit vzdálené platby. Zahajte dobití, povolte je a akci zopakujte.'
        },
        remoteSpendingRevoked: {
          title: 'Vzdálené platby byly zastaveny',
          messageByAdmin: 'Správce zastavil vzdálené platby pro tento terminál.',
          messageBySelf: 'Zastavili jste vzdálené platby pro tento terminál.'
        },
        remoteSpendingReconnect: who =>
          `${who} Chcete-li zařízení znovu autorizovat, připojte je znovu v Nastavení → Brána.`,
        sessionRevoked: {
          title: 'Relace byla odhlášena',
          message: 'Vaše relace byla odhlášena. Přihlaste se znovu v Nastavení → Brána.'
        },
        cliBillingDisabled: {
          title: 'Vzdálené platby jsou vypnuté',
          message:
            'Vzdálené platby jsou pro tento účet vypnuté — správce fakturace je může zapnout na stránce Hermes Agent v portálu.'
        },
        roleRequired: {
          title: 'Je vyžadována role správce',
          message:
            'Přidání prostředků vyžaduje správce nebo vlastníka organizace. Požádejte správce nebo použijte portál.'
        },
        idempotencyConflict: {
          title: 'Zahajte nové dobití',
          message: '🔴 Tento klíč platby už byl použit pro jinou částku. Zahajte nové dobití.'
        },
        noPaymentMethod: {
          title: 'Není uložena žádná karta',
          message:
            '💳 Pro platby z terminálu zatím není uložena karta. Nastavte ji na portálu (jednorázový nákup kreditů neukládá opakovaně použitelnou kartu).'
        },
        orgAccessDenied: {
          title: 'Přístup k organizaci byl zamítnut',
          message: 'Tento token není svázán s organizací, kterou můžete spravovat'
        },
        monthlyCapExceeded: {
          title: 'Byl dosažen měsíční limit výdajů',
          messageReached: '🔴 Byl dosažen měsíční limit výdajů.',
          messageHeadroom: remaining => `🔴 Byl dosažen měsíční limit výdajů — zbývající prostor: ${remaining} $.`
        },
        rateLimited: {
          title: 'Momentálně probíhá příliš mnoho plateb',
          message: mins =>
            mins > 0
              ? `🟡 Příliš mnoho plateb právě teď (zkuste to znovu za ~${mins} min). Nejedná se o selhání platby.`
              : '🟡 Příliš mnoho plateb právě teď. Nejde o selhání platby.'
        },
        stripeUnavailable: {
          title: 'Stripe má potíže',
          message: mins =>
            mins > 0
              ? `Stripe má potíže — zkuste to znovu za ~${mins} min`
              : 'Stripe má potíže — zkuste to znovu za chvíli'
        },
        upgradeCapExceeded: {
          title: 'Byl dosažen denní limit změn tarifu',
          message: 'Byl dosažen denní limit změn tarifu — zkuste to znovu zítra'
        },
        endpointUnavailable: {
          title: 'Koncový bod fakturace není dostupný',
          message: 'Koncový bod fakturace vrátil odpověď mimo formát JSON (v tomto nasazení nemusí být dostupný).'
        },
        timeout: {
          title: 'Vypršel časový limit požadavku na fakturaci',
          message: 'Vypršel časový limit požadavku na fakturaci.'
        },
        transport: {
          title: 'Připojení k fakturaci se nezdařilo',
          message: 'Požadavek na fakturaci selhal ještě před dosažením brány.'
        },
        default: {
          title: 'Požadavek na fakturaci se nezdařil',
          message: 'Požadavek na fakturaci se nezdařil.'
        }
      }
    },
    providers: {
      connectAccount: 'Připojit účet',
      haveApiKey: 'Máte místo toho API klíč?',
      intro:
        'Přihlaste se pomocí předplatného — nemusíte kopírovat API klíč. Hermes otevře přihlášení v prohlížeči přímo v aplikaci.',
      connected: 'Připojeno',
      collapse: 'Sbalit',
      connectAnother: 'Připojit jiného poskytovatele',
      otherProviders: 'Ostatní poskytovatelé',
      disconnect: 'Odpojit',
      disconnectInTerminal: 'Odpojit (v terminálu spustí příkaz pro odebrání)',
      removeConfirm: provider => `Odstranit ${provider}?`,
      removeExternalGeneric: provider => `${provider} je spravován vlastním CLI — odeberte jej tam.`,
      removeKeyManaged: provider => `${provider} je nastaven pomocí API klíče. Odeberte jej v části Klíče API.`,
      removeTerminalConfirm: (provider, command) =>
        `Odpojit ${provider}? V terminálu se spustí příkaz „${command}“, který vymaže přihlašovací údaje.`,
      removeTerminalRunning: provider => `Odpojování ${provider} v terminálu…`,
      removedTitle: 'Účet odebrán',
      removedMessage: provider => `${provider} byl odebrán.`,
      revokeFailedTitle: 'Místní údaje odebrány – odvolání na vzdáleném serveru selhalo',
      revokeFailedMessage: provider =>
        `Místní přihlášení k ${provider} bylo odebráno, ale odvolání na vzdáleném serveru selhalo.`,
      revokeFailedMessageWithUrl: (provider, url) =>
        `Místní přihlášení k ${provider} bylo odebráno, ale odvolání na vzdáleném serveru selhalo. Přístup odvolejte na ${url}.`,
      manageConnections: 'Spravovat připojené aplikace',
      signOutLocal: 'Odhlásit na tomto zařízení',
      disconnectAccount: 'Odpojit účet',
      signOutConfirm: 'Ostatní zařízení přihlášená k tomuto účtu zůstanou připojená.',
      disconnectConfirm:
        'Tím odeberete Hermesu přístup u poskytovatele a z tohoto zařízení se odstraní přihlašovací údaje.',
      failedRemove: provider => `${provider} se nepodařilo odebrat`,
      noProviderKeys: 'Klíče API nejsou k dispozici.',
      searchKeys: 'Hledat poskytovatele…',
      noKeysMatch: 'Žádní poskytovatelé se neshodují s vaším hledáním.',
      localEndpoint: {
        title: 'Místní / vlastní koncový bod',
        description:
          'Nasměrujte Hermes na libovolný koncový bod kompatibilní s OpenAI (Zyphra, vLLM, llama.cpp, Ollama atd.).'
      },
      loading: 'Načítání poskytovatelů…',
      signInCheckFailed: 'Přihlášení se nepodařilo ověřit'
    },
    sessions: {
      loading: 'Načítám archivované relace...',
      archivedTitle: 'Archivované relace',
      archivedIntro:
        'Archivované chaty jsou skryté v postranním panelu, ale všechny jejich zprávy zůstávají zachovány. Chat archivujete kliknutím v postranním panelu se stisknutými Alt/⌥+Shift.',
      emptyArchivedTitle: 'Nic archivovaného',
      emptyArchivedDesc: 'Archivujte chat, aby se zde skryl.',
      unarchive: 'Zrušit archivaci',
      deletePermanently: 'Smazat trvale',
      messages: count => `${count} ${count === 1 ? 'zpráva' : count >= 2 && count <= 4 ? 'zprávy' : 'zpráv'}`,
      restored: 'Obnoveno',
      deleteConfirm: title => `Trvale smazat „${title}“? Tuto akci nelze vrátit zpět.`,
      autoArchiveTitle: 'Automaticky archivovat neaktivní chaty',
      autoArchiveDesc:
        'Automaticky archivovat chaty, se kterými jste delší dobu nepracovali. Připnuté chaty se nikdy nearchivují a nic se nemaže — archivované chaty se jen přesunou sem.',
      autoArchiveDaysLabel: 'Archivovat po',
      autoArchiveDaysUnit: 'dny nečinnosti',
      autoArchiveFailed: 'Automatickou archivaci se nepodařilo aktualizovat',
      defaultDirTitle: 'Výchozí adresář projektu',
      defaultDirDesc:
        'Nové relace začínají v této složce, pokud si nevyberete jinou. Ponechte ji nenastavenou, chcete-li použít domovský adresář.',
      defaultDirUpdated: shortcut =>
        `Výchozí složka projektu byla aktualizována — aby se změna projevila, začněte nový chat${shortcut ? ` (${shortcut})` : ''}.`,
      defaultsTo: label => `Výchozí ${label}.`,
      change: 'Změnit',
      choose: 'Vybrat',
      clear: 'Vymazat',
      notSet: 'Není nastaveno',
      failedLoad: 'Nelze načíst archivované relace',
      unarchiveFailed: 'Zrušení archivace se nezdařilo',
      deleteFailed: 'Relaci se nepodařilo smazat.',
      updateDirFailed: 'Nelze aktualizovat výchozí adresář',
      clearDirFailed: 'Nelze vymazat výchozí adresář'
    },
    toolsets: {
      loadingConfig: 'Načítání konfigurace',
      savedTitle: 'Přihlašovací údaj uložen',
      savedMessage: key => `${key} aktualizováno.`,
      removedTitle: 'Přihlašovací údaj odebrán',
      removedMessage: key => `${key} odstraněn.`,
      failedSave: key => `Neuložilo se ${key}`,
      failedRemove: key => `Selhalo odstranění ${key}`,
      failedReveal: key => `Nepodařilo se zobrazit ${key}`,
      removeConfirm: key => `Odebrat ${key} ze souboru .env?`,
      set: 'Nastavit',
      notSet: 'Není nastaveno',
      selectedTitle: 'Vybraný poskytovatel',
      selectedMessage: provider => `${provider} je nyní aktivní.`,
      failedSelect: provider => `Nepodařilo se vybrat ${provider}`,
      failedLoad: 'Konfigurace nástroje selhala při načítání',
      noProviderOptions:
        'Tato sada nástrojů nemá možnosti poskytovatele. Po povolení bude fungovat se současným nastavením.',
      noProviders: 'Pro tuto sadu nástrojů nejsou nyní k dispozici žádní poskytovatelé.',
      ready: 'Připraveno',
      needsSignIn: 'Vyžaduje přihlášení',
      needsSetup: 'Vyžaduje nastavení',
      activeBackend: 'Aktivní',
      activeBackendHint: 'Toto je váš aktivní backend',
      useBackend: 'Použijte tento backend',
      nousIncluded: 'Zahrnuto v předplatném Nous — aktivujte přihlášením k účtu Nous.',
      nousAuthNeededTitle: 'Přihlaste se účtem Nous',
      nousAuthNeededMessage: provider => `${provider} je uložen, ale začne fungovat až po přihlášení k účtu Nous.`,
      nousAuthSignIn: 'Přihlaste se',
      nousAuthDoneTitle: 'Účet Nous byl připojen',
      nousAuthDoneMessage: 'Backendy dostupné s vaším předplatným jsou nyní aktivní.',
      nousAuthFailed: 'Přihlášení k Nous nebylo dokončeno',
      nousAuthFailedMessage: 'Zkuste to znovu.',
      nousAuthTryAgain: 'Zkusit znovu',
      oauthAuthDoneTitle: provider => `${provider} je připojen`,
      oauthAuthDoneMessage: 'Přihlášení dokončeno. Tento backend je připraven k použití.',
      oauthAuthFailed: provider => `Přihlášení k ${provider} se nedokončilo`,
      noApiKeyRequired: 'Nevyžaduje se žádný API klíč.',
      postSetupHint: step =>
        `Tento backend vyžaduje jednorázovou instalaci (${step}) na tomto počítači. Může trvat několik minut.`,
      postSetupInstalledHint: 'Nainstalováno. Instalaci spusťte znovu pouze v případě potíží.',
      postSetupRun: 'Spustit nastavení',
      postSetupRerun: 'Spustit nastavení znovu',
      postSetupInstalled: 'Nainstalované',
      postSetupRunning: 'Instalace...',
      postSetupStarting: 'Začínám...',
      postSetupCompleteTitle: 'Nastavení dokončeno',
      postSetupCompleteMessage: step => `${step} nainstalováno.`,
      postSetupErrorTitle: 'Nastavení s chybami',
      postSetupErrorMessage: step =>
        `Nastavení ${step} nebylo dokončeno. Otevřete protokoly, zjistěte příčinu a spusťte nastavení znovu.`,
      postSetupOpenLogs: 'Otevřít protokoly',
      postSetupRunAgain: 'Spustit znovu',
      postSetupFailed: step => `Selhalo spuštění ${step} nastavení`,
      webSearchActive: backend => `Vyhledávání: ${backend}`,
      webExtractActive: backend => `Extrakce: ${backend}`,
      webCapabilityUnset: 'není nastaveno',
      webUseForSearch: 'Použít pro vyhledávání',
      webUseForExtract: 'Použít pro extrakci',
      webUsedForSearch: 'Vyhledávací backend',
      webUsedForExtract: 'Backend pro extrakci',
      webCapabilitySelectedMessage: (provider, capability) =>
        `${provider} nyní zajišťuje funkci ${capability} na webu.`,
      failedSelectCapability: provider => `Selhalo nastavení ${provider}`,
      loadingModels: 'Načítám katalog modelů...',
      modelSectionTitle: 'Model',
      modelCount: count => `${count} ${count === 1 ? 'model' : count >= 2 && count <= 4 ? 'modely' : 'modelů'}`,
      modelInUse: 'V použití',
      modelDefault: 'výchozí',
      modelInactiveHint: 'Nejprve vyberte tento backend, teprve potom můžete změnit jeho model.',
      modelSelectedTitle: 'Vybraný model',
      modelSelectedMessage: model => `${model} platí pro nové relace.`,
      failedSelectModel: model => `Model ${model} se nepodařilo vybrat`,
      terminalBackend: {
        sectionTitle: 'Backend pro spouštění',
        loading: 'Kontrola exekučních backendů...',
        failedLoad: 'Nepodařilo se načíst backendy terminálu',
        ready: 'Připraven',
        needsSetup: 'Potřebuje nastavení',
        unavailable: 'Nedostupné',
        inUse: 'V použití',
        selectedTitle: 'Backend vybrán',
        selectedMessage: backend => `Terminálové příkazy nyní používají ${backend}. Změna platí pro nové relace.`,
        failedSelect: backend => `Nevybralo se ${backend}`,
        needsSetupHint:
          'Tento backend je vybraný bez úplného nastavení — příkazy budou selhávat, dokud nastavení nedokončíte.',
        needsSetupConfirmTitle: backend => `Přesto vybrat ${backend}?`,
        needsSetupConfirmDescription: detail =>
          `${detail} Relace spuštěné po této změně nebudou mít terminálové ani souborové nástroje, dokud nebude nastavení dokončeno.`,
        needsSetupConfirmDescriptionGeneric:
          'Tento backend ještě není nastaven. Relace spuštěné po této změně nebudou mít terminálové ani souborové nástroje, dokud nebude nastavení dokončeno.',
        needsSetupConfirmAction: 'Přesto vybrat',
        unavailableTitle: 'Příkazy terminálu nejsou dostupné',
        unavailableMessage: backend =>
          `Hermes nyní nemůže spouštět příkazy shellu: ${backend} není připraven. Přepněte na Místní nebo dokončete nastavení backendu ${backend} a zkuste to znovu.`,
        openBackendSettings: 'Otevřít nastavení terminálu',
        useLocal: 'Použít místní',
        switchedToLocal: 'Příkazy terminálu se nyní spouštějí místně. Platí pro nové relace.'
      },
      browserRealProfile: {
        unavailable:
          'Není k dispozici: počítač, na kterém Hermes běží, nemá Chrome, Edge, Brave ani Chromium nastavený jako výchozí prohlížeč, takže není žádný profil ke zkopírování. Cloudoví agenti žádný nemají.',
        unavailableNoProfile:
          'Zatím není k dispozici: výchozí prohlížeč na počítači, kde Hermes běží, nebyl nikdy otevřen, takže nemá profil ke zkopírování. Otevřete ho jednou, profil se vytvoří, a pak se vraťte.',
        label: 'Použít můj profil skutečného prohlížeče',
        description:
          'Zkopíruje přihlášení a cookies z vašeho prohlížeče do spravovaného snímku, se kterým agent prochází web, a přihlásí jím i kartu Prohlížeč v aplikaci. Váš živý profil se nikdy neotevře přímo. Platí pro nové relace.',
        enabledTitle: 'Prohlížení se skutečným profilem zapnuto',
        enabledMessage: 'Nové relace budou procházet web se snímkem profilu vašeho prohlížeče.',
        disabledTitle: 'Prohlížení se skutečným profilem vypnuto',
        disabledMessage: 'Snímek profilu bude vymazán; nové relace používají čistý prohlížeč.',
        failedSave: 'Nelze uložit nastavení reálného profilu',
        reimportSignins: 'Znovu načíst přihlášení',
        importingSignins: 'Importuji přihlášení…',
        signinsImportedTitle: 'Přihlášení v prohlížeči aplikace',
        signinsImported: count =>
          `Prohlížeč v aplikaci byl přihlášen pomocí ${count} ${count === 1 ? 'cookie' : 'cookies'} z vašeho profilu prohlížeče.`,
        signinsRemote:
          'Tento backend běží na jiném počítači, takže se jeho profil prohlížeče do prohlížeče aplikace neimportuje.',
        signinsFailed: 'Přihlášení se nepodařilo importovat do prohlížeče aplikace',
        picker: {
          browserLabel: 'Prohlížeč',
          browserDescription: 'Ze kterého nainstalovaného prohlížeče agent přebírá přihlášení.',
          profileLabel: 'Profil prohlížeče',
          profileDescription: 'Který profil v daném prohlížeči. Jeho cookies rozhodují, za koho je agent přihlášen.',
          systemDefault: 'Výchozí v systému',
          systemDefaultNamed: browser => `Výchozí v systému (${browser})`,
          lastUsed: 'Naposledy použito',
          lastUsedNamed: profile => `Naposledy použito (${profile})`,
          notInstalled: 'Není nainstalován',
          noProfile: 'Nikdy nespouštěno',
          noAccess: 'Bez přístupu',
          noAccessHelp: browser =>
            `Hermes nemůže číst soubory prohlížeče ${browser}. Opravte jejich oprávnění, nebo vyberte jiný prohlížeč.`,
          failedLoad: 'Nepodařilo se vypsat nainstalované prohlížeče',
          browsingAs: target => `Procházení jako ${target}`
        },
        prompt: {
          title: 'Zůstaňte přihlášeni na svých stránkách',
          body: 'Umožněte Hermesu procházet web se snímkem profilu vašeho prohlížeče, aby se weby otevíraly už přihlášené — pro agenta i na kartě Prohlížeč v aplikaci.',
          bulletSnapshot: 'Cookies a přihlášení jsou kopírovány do spravovaného snímku.',
          bulletLiveProfile: 'Aktivní profil prohlížeče se nikdy neotevírá přímo.',
          bulletLocal: 'Nic neopustí tento počítač.',
          bulletTarget: target => `Používá ${target}. Kdykoli to můžete změnit v Nastavení.`,
          dontShowAgain: 'Už nezobrazovat',
          notNow: 'Teď ne.',
          enable: 'Použijte můj profil.'
        }
      }
    }
  },
  skillDeepLink: {
    installTitle: name => `Nainstalovat „${name}“?`,
    installDescription: 'Tato dovednost bude dostupná v nových relacích. Instalujte jen zdroje, kterým důvěřujete.',
    installTo: 'Kam nainstalovat',
    thisComputer: 'Tento počítač',
    installing: 'Instaluje se…',
    installComplete: name => `„${name}“ nainstalováno`,
    destinationChanged: 'Cíl se změnil. Zavřete toto okno a otevřete odkaz pro instalaci znovu.',
    installed: 'Nainstalováno',
    source: 'Zdroj'
  },
  skills: {
    inventoryScopeHint:
      'Instalace se vztahují k vybranému agentovi a počítači. Povolení nástrojů a přepisy specifické pro agenta najdete v Nastavení agenta. Hostované účty konektorů sdílejí agenti používající stejný účet Nous.',
    agentScopeHint: 'Změny platí jen pro tohoto agenta. Stávající konverzace si ponechají aktuální nástroje.',
    toolSecretsHint:
      'API klíče, endpointy a poskytovatelé, které tento agent používá. Přihlášení k poskytovatelům lze sdílet mezi agenty; hostované účty konektorů sdílejí agenti se stejným účtem Nous.',
    openAgentSettings: 'Nastavení profilu',
    openToolLibrary: 'Procházet knihovnu nástrojů',
    remotePluginHint:
      'Chcete-li spravovat pluginy tohoto profilu, otevřete jej na jeho gatewayi. Instalace pluginů probíhá přes připojený gateway.',
    showAllToolsets: count => `Zobrazit vše (${count})`,
    tabSkills: 'Dovednosti',
    tabToolsets: 'Nástroje',
    configuringProfile: 'Konfigurace:',
    all: 'Všechny',
    searchSkills: 'Hledat dovednosti…',
    searchToolsets: 'Hledat sady nástrojů…',
    refresh: 'Obnovit dovednosti',
    refreshing: 'Obnovování dovedností…',
    loading: 'Načítání dovedností…',
    noSkillsTitle: 'Žádné dovednosti nenalezeny',
    noSkillsDesc: 'Zkuste širší vyhledávání nebo jinou kategorii.',
    noToolsetsTitle: 'Nebyly nalezeny žádné sady nástrojů.',
    noToolsetsDesc: 'Zkuste širší dotaz.',
    noDescription: 'Bez popisu.',
    configured: 'Nakonfigurováno',
    needsKeys: 'Vyžaduje klíče',
    visionModelHint:
      'Vision se řídí konfigurací pomocného modelu — model s podporou obrazu se vybírá tam, ne tady pro každého poskytovatele zvlášť.',
    visionModelLink: 'Vybrat model pro vidění v Nastavení → Modely',
    toolsetsEnabled: (enabled, total) => `Zapnuté sady nástrojů: ${enabled} z ${total}`,
    configureToolset: label => `Nastavit ${label}`,
    toggleToolset: (label, enabled) => `${enabled ? 'Zapnout' : 'Vypnout'} sadu nástrojů ${label}`,
    skillsLoadFailed: 'Dovednosti se nepodařilo načíst',
    toolsetsRefreshFailed: 'Sady nástrojů se nepodařilo obnovit',
    skillEnabled: 'Dovednost povolena',
    skillDisabled: 'Dovednost zakázána',
    toolsetEnabled: 'Sada nástrojů povolena',
    toolsetDisabled: 'Sada nástrojů zakázána',
    appliesToNewSessions: name => `${name} platí pro nové relace.`,
    failedToUpdate: name => `Nepodařilo se aktualizovat ${name}`,
    sortMostUsed: 'Nejpoužívanější',
    sortAlpha: 'A-Z',
    sortMostUsedDesc: '↓ Nejpoužívanější',
    sortLeastUsedAsc: '↑ Nejméně používané',
    enableAll: 'Povolit vše',
    disableAll: 'Zakázat vše',
    disableUnused: 'Zakázat nepoužité',
    bulkUpdated: count =>
      `Pro nové relace ${count === 1 ? 'byla aktualizována' : count >= 2 && count <= 4 ? 'byly aktualizovány' : 'bylo aktualizováno'} ${count} ${count === 1 ? 'položka' : count >= 2 && count <= 4 ? 'položky' : 'položek'}.`,
    bulkNoChange: 'Nic se nezmění.',
    usageCount: count => `použito ${count}×`,
    provenance: { agent: 'Naučeno', bundled: 'Vestavěné', hub: 'Hub' },
    emptyNoneFound: noun =>
      `Nebyly nalezeny žádné ${noun === 'tools' ? 'nástroje' : noun === 'skills' ? 'dovednosti' : noun}`,
    emptyNothingMatches: query => `Nic neodpovídá hledání „${query}“.`,
    emptyNoneAvailable: noun =>
      `Zatím nejsou k dispozici žádné ${noun === 'tools' ? 'nástroje' : noun === 'skills' ? 'dovednosti' : noun}.`,
    changesApplyNewSessions: 'Změny platí pro nové relace.',
    skillUpdated: 'Dovednost aktualizována',
    edit: 'Upravit',
    archive: 'Archivovat',
    skillArchivedTitle: 'Dovednost archivována',
    lock: 'Uzamknout',
    locked: 'Uzamčeno',
    lockHint: 'Agent nemůže tuto dovednost měnit, dokud je uzamčená. Sami ji upravovat můžete.',
    unlockedHint: 'Uzamkněte ji, aby ji agent nemohl měnit. Sami ji upravovat můžete.',
    skillArchivedMessage: 'Obnovíte ji pomocí kurátora Hermes.',
    tabPlugins: 'Pluginy',
    plugins: {
      agentTitle: 'Pluginy agenta',
      agentBlurb:
        'Rozšiřuje agenta ve vybraném profilu — nástroje, hooky a poskytovatele. Projeví se po restartu brány.',
      pageBlurb: 'Plugin může rozšířit aplikaci, agenta nebo obojí — každá část má vlastní přepínač.',
      halfDesktop: 'Desktop',
      halfDesktopHint: 'tato aplikace, stejné pro všechny profily',
      halfAgent: 'Agent',
      halfAgentIn: profile => `Agent v profilu ${profile}`,
      defaultProfile: 'Hermes (výchozí)',
      pluginOptions: 'Možnosti pluginu',
      updatesSection: 'Aktualizace',
      autoUpdateHint: 'Aktualizuje se automaticky při spuštění',
      localFilesSection: 'Místní soubory',
      reloadLocalPlugins: 'Znovu načíst místní pluginy',
      reloadLocalPluginsHint: 'Znovu načíst ruční úpravy z disku',
      kindAgent: 'Agent',
      kindDesktop: 'Desktop',
      kindBoth: 'Agent + Desktop',
      installAgentHere: 'Nainstalovat sem',
      installAgentHereTip: profile =>
        `Desktopová část je v aplikaci načtená, ale část pro agenta není nainstalovaná v profilu ${profile}. Nainstalujte ji tam.`,
      installAgentHereNoOrigin:
        'Část pro agenta není v tomto profilu nainstalovaná a balíček byl zkopírován ručně (bez položky katalogu či vzdáleného repozitáře Git), proto jej odtud nelze instalovat. Zkopírujte jeho složku do profilu nebo jej přeinstalujte z Gitu.',
      desktopHalfPending: 'kopírování…',
      desktopHalfPendingTip:
        'Balíček obsahuje desktopovou část, která ještě nebyla zkopírována do aplikace. Použijte Znovu prohledat nebo aplikaci restartujte.',
      desktopHalfRemote: 'nedostupné (vzdálený backend)',
      desktopHalfRemoteTip:
        'Desktopová část balíčku leží na disku vzdáleného backendu, který aplikace nemůže číst. Spusťte Instalovat z Gitu s URL repozitáře a vybraným cílem Desktop; část se naklonuje do tohoto počítače.',
      emptyAll: 'Zatím žádné pluginy.',
      empty: 'V tomto profilu nejsou nainstalované pluginy agenta.',
      emptyHint: 'Projděte katalog níže a nainstalujte prověřený plugin jedním kliknutím.',
      loadFailed: 'Pluginy agenta se nepodařilo načíst',
      toggleFailed: name => `Plugin ${name} se nepodařilo přepnout`,
      restartRequired: 'Vyžadován restart',
      restartRequiredTip: 'Restartujte Hermes, aby se změna projevila.',
      restartRequiredToast: name => `${name} je zapnutý. Restartujte Hermes, aby se projevil.`,
      restartRequiredBanner: (count, names) =>
        count === 1
          ? `${names} vyžaduje restart Hermesu, aby se projevil.`
          : `${count} ${count >= 2 && count <= 4 ? 'pluginy vyžadují' : 'pluginů vyžaduje'} restart Hermesu, aby se projevily: ${names}.`,
      toolsetOn: (name, profile) => `Nástroje agenta ${name} zapnuty pro ${profile}`,
      toolsetOff: (name, profile) => `Nástroje agenta ${name} vypnuty pro ${profile}`,
      toolsetToggleFailed: name =>
        `Nástroje agenta ${name} se nepodařilo přepnout; panel aplikace Desktop zůstal beze změny`,
      legacyBackend:
        'Tento backend je starší než přepínače pluginů podle klíče — aktualizujte Hermes, abyste je zde mohli spravovat.',
      portableBadge: 'přenosný',
      serverStates: {
        connected: 'připojeno',
        app_not_running: 'aplikace neběží',
        hermes_not_connected: 'Chybí připojení MCP',
        endpoint_unavailable: 'koncový bod není dostupný',
        no_interactive_session: 'žádná interaktivní relace',
        version_too_old: 'příliš stará verze',
        missing_app: 'aplikace chybí',
        unsupported_gpu: 'GPU není podporováno',
        unknown: 'neznámý stav'
      },
      alreadyInstalled: name => `${name} už je v tomto profilu nainstalován.`,
      catalogProvenance: sha => `Nainstalováno z katalogu Hermes${sha ? ` z připnutého commitu ${sha}` : ''}.`,
      pinnedProvenance: sha =>
        `Připnuto ke commitu ${sha}. Aktualizace budou odmítnuty, dokud nebude plugin přeinstalován s novým připnutím.`,
      pinnedBadge: sha => `připnuto @ ${sha}`,
      capabilitiesTitle: 'Možnosti hostitele',
      pinInspectionFailed: (pin, reason) => `Commit ${pin} se nepodařilo prozkoumat: ${reason}`,
      pinInspectionMismatch: pin => `Commit ${pin} nebyl prozkoumán. Před instalací zopakujte kontrolu.`,
      folderAccess: {
        title: 'Přístup ke složkám',
        hint: name => `${name} může číst a měnit soubory v těchto složkách. Odebrání platí okamžitě.`,
        revoke: 'Odebrat',
        revokeLabel: path => `Odebrat přístup k ${path}`,
        revoked: (name, path) => `${name} už nemůže používat ${path}.`,
        revokeFailed: name => `Přístup ke složce pro ${name} se nepodařilo odebrat`,
        pickerTitle: name => `Zvolte složku pro ${name}`,
        pickerButton: 'Povolit přístup',
        refusedProtected: name =>
          `${name} nemůže tuto složku použít: obsahuje nastavení Hermesu, klíče nebo data pluginů. Zvolte složku, která je neobsahuje.`,
        loadFailed: name => `Složky sdílené s ${name} se nepodařilo načíst.`
      },
      updateToPin: sha => `Aktualizovat na ${sha}`,
      updateFailed: name => `${name} se nepodařilo aktualizovat`,
      updateDesktopHalfFailed: (name, reason) =>
        `Hermes aktualizoval plugin ${name}, ale jeho stránku v této aplikaci se aktualizovat nepodařilo: ${reason}`,
      updated: name => `${name} byl aktualizován na aktuální připnutí katalogu. Použijte restart brány.`,
      updateConsentTitle: name => `${name} žádá o další oprávnění`,
      updateConsentBody: (name, sha) =>
        `Nové připnutí katalogu pro ${name} (${sha}) přidává rozhraní, která nainstalovaná verze nemá. Použijte je pouze tehdy, pokud jim důvěřujete:`,
      updateConsentConfirm: 'Použít aktualizaci',
      updateScanTitle: name => `Bezpečnostní kontrola označila ${name}`,
      updateScanBody: (name, count) =>
        `Aktualizace ${name} dostala varovný verdikt (${count} ${count === 1 ? 'nález' : count >= 2 && count <= 4 ? 'nálezy' : 'nálezů'}). Každá aktualizace se skenuje. Použijte ji jen tehdy, pokud zdroji důvěřujete:`,
      updateScanMore: count => `+ ${count} dalších`,
      updateScanConfirm: 'Přesto aktualizovat',
      updateScanBlocked: name =>
        `Bezpečnostní kontrola zablokovala aktualizaci ${name} (nebezpečný verdikt). Nelze ji obejít.`,
      updatedGit: name => `${name} aktualizováno na nejnovější commit.`,
      updateAll: 'Aktualizovat vše',
      updatingAll: 'Aktualizuje se…',
      updateAllTip: 'Zkontrolovat všechny nainstalované pluginy a použít aktualizace, které nevyžadují kontrolu',
      updateAllDone: (updated, review, failed) =>
        `Aktualizováno ${updated}` + (review ? `, ${review} ke kontrole` : '') + (failed ? `, ${failed} selhalo` : ''),
      updateAllNone: 'Všechny pluginy jsou aktuální',
      updateAllFailed: 'Pluginy se nepodařilo aktualizovat',
      checkForUpdates: 'Ověřit aktualizace',
      checkingForUpdates: 'Ověřuje se…',
      updatesAvailable: count =>
        `K dispozici: ${count} ${count === 1 ? 'aktualizace' : count >= 2 && count <= 4 ? 'aktualizace' : 'aktualizací'} pluginu`,
      checkFailed: 'Aktualizace se nepodařilo zkontrolovat',
      checkUnsupported: 'Tento backend neumí kontrolovat aktualizace pluginů. Aktualizujte Hermes, abyste to povolili',
      autoUpdate: 'Automatické aktualizace',
      autoUpdateTip: hours =>
        `Aktualizace pluginů se použijí automaticky při kontrole brány (každých ${hours} h). Aktualizovaný kód se načte v nových relacích.`,
      autoUpdateFailed: 'Automatické aktualizace pluginů se nepodařilo změnit',
      desktopHalfMismatch: (agent, agentVersion, appVersion) =>
        `${agent} má ${agentVersion} · aplikace používá ${appVersion}`,
      useDesktopHalfInApp: version => `Použít ${version} v aplikaci`,
      desktopHalfInApp: (name, version) => `Aplikace nyní používá ${name} ${version}`,
      desktopHalfAdoptFailed: name => `Nepodařilo se přepnout kopii ${name} v aplikaci`,
      desktopHalfRefused: (name, reason) =>
        `Aplikace si ponechala svou kopii ${name}: nová desktopová část balíčku byla odmítnuta (${reason})`,
      previewScriptPromptTitle: plugin => `Povolit pluginu ${plugin} spouštět skripty na této stránce?`,
      previewScriptPromptBody: (plugin, origin) =>
        `${plugin} chce spouštět JavaScript v náhledovém prohlížeči na ${origin}.`,
      previewScriptPromptRisk:
        'Skripty mohou číst a měnit vše na daném webu, včetně stránek z účtů, do kterých jste tam přihlášeni.',
      previewScriptPromptRevokeHint: 'Platí jen pro tento web. Odebrat to můžete v Možnosti ▸ Pluginy.',
      previewScriptAllow: 'Povolit na tomto webu',
      previewScriptDeny: 'Nepovolit',
      previewScriptAccessLabel: 'Skripty stránky',
      previewScriptAccessNone: 'Ptá se před spuštěním skriptů na stránce',
      previewScriptRevoke: origin => `Odebrat přístup k ${origin}`,
      previewScriptRevoked: (plugin, origin) => `${plugin} už nemůže spouštět skripty na ${origin}.`,
      previewScriptRevokeUnsaved: (plugin, origin) =>
        `Změnu se nepodařilo uložit, takže platí jen do restartu Hermesu. ${plugin} je zatím na ${origin} blokován.`,
      uninstall: 'Odinstalovat',
      uninstallTip: (name, profile) => `Odinstalovat ${name} z profilu ${profile}`,
      uninstallConfirmTitle: name => `Odinstalovat ${name}?`,
      uninstallConfirmBody: (name, profile) =>
        `Soubory pluginu budou smazány z profilu ${profile}. Odstraní se také případná desktopová část. Kdykoli jej můžete znovu nainstalovat z katalogu nebo Gitu.`,
      uninstallFailed: name => `${name} se nepodařilo odinstalovat`,
      uninstalled: name => `${name} byl odinstalován. Uvolní se po restartu brány.`,
      uninstallDesktopTip: name => `Odinstalovat ${name} z této aplikace`,
      uninstallDesktopConfirmBody: name =>
        `${name} bude smazán ze složky desktop-plugins v tomto počítači a okamžitě uvolněn. Kdykoli jej můžete přeinstalovat z Gitu nebo složku vrátit.`,
      uninstalledDesktop: name => `${name} byl odinstalován.`,
      deepLinkErrorTitle: 'Odkaz na instalaci pluginu byl odmítnut',
      deepLinkCatalogInvalidName: 'Název katalogu v odkazu chybí nebo je neplatný.',
      deepLinkCatalogUnknown: name => `„${name}“ není v katalogu pluginů Hermes. Nic nebylo nainstalováno.`,
      deepLinkCatalogUnavailable:
        'Katalog pluginů Hermes se nepodařilo načíst. Zkontrolujte připojení a odkaz otevřete znovu.',
      settingsToggle: name => `Nastavení: ${name}`,
      settingsForm: {
        save: 'Uložit nastavení',
        saved: name => `Nastavení ${name} bylo uloženo.`,
        saveFailed: name => `Nastavení ${name} se nepodařilo uložit`,
        required: 'Povinné',
        optional: '(volitelné)',
        secretSet: '•••••••• (nastaveno)',
        secretStoredAs: env =>
          `Uloženo do .env profilu jako ${env}, nikdy do config.yaml; ponechte prázdné pro zachování současné hodnoty.`
      },
      leftoverAccess: {
        clear: 'Odebrat přístup',
        clearFailed: 'Uložené oprávnění k přístupu se nepodařilo odebrat',
        cleared: 'Uložené oprávnění k přístupu bylo odebráno.',
        message: (name, ids) =>
          `Plugin ${name} byl odstraněn, ale oprávnění k přístupu ke složce nebo stránce zůstalo uložené pro: ${ids}. Podle dostupných informací ho žádný nainstalovaný plugin nepoužívá.`,
        title: 'Oprávnění k přístupu zůstalo uložené',
        uncertain: 'Může patřit jinému pluginu.'
      }
    },
    officialCatalog: 'Dostupné pro instalaci',
    officialPill: 'Oficiální',
    hub: {
      searchPlaceholder: 'Prohledejte centrum dovedností',
      search: 'Hledat',
      searching: 'Hledám...',
      connectingHubs: 'Připojování k hubům…',
      connectedHubs: 'Připojené huby:',
      featured: 'Doporučené dovednosti',
      landingHint:
        'Procházejte hub a vyhledejte dovednosti k instalaci z oficiálního indexu, GitHubu a komunitních zdrojů.',
      noResults: 'Žádné odpovídající dovednosti nalezené v centru.',
      resultCount: (count, ms) =>
        `${count} ${count === 1 ? 'výsledek' : count >= 2 && count <= 4 ? 'výsledky' : 'výsledků'}${ms !== null ? ` za ${ms} ms` : ''}`,
      timedOut: sources => `Čas vypršel: ${sources}`,
      installed: 'Nainstalované',
      install: 'Nainstalovat',
      installing: 'Instalace...',
      uninstall: 'Odinstalovat',
      uninstalling: 'Odinstalování…',
      updateAll: 'Aktualizovat vše nainstalované',
      updating: 'Aktualizace...',
      preview: 'Náhled',
      scan: 'Prohledat',
      scanning: 'Prohledávání…',
      close: 'Zavřít',
      files: 'Soubory',
      noReadme: 'Tato dovednost nemá žádný náhled SKILL.md.',
      trust: {
        builtin: 'vestavěný',
        trusted: 'důvěryhodný',
        community: 'komunita'
      },
      verdictSafe: 'Bezpečné',
      verdictCaution: 'Upozornění',
      verdictDangerous: 'Nebezpečné',
      policyAllow: 'Instalace povolena',
      policyAsk: 'Přezkum před instalací',
      policyBlock: 'Instalace blokována zásadami',
      findings: count => `${count} ${count === 1 ? 'nález' : count >= 2 && count <= 4 ? 'nálezy' : 'nálezů'}`,
      noFindings: 'Žádné bezpečnostní nálezy.',
      installStarted: name => `Instalace ${name}…`,
      uninstallStarted: name => `Odinstalace ${name}…`,
      updateStarted: 'Aktualizace nainstalovaných dovedností...',
      actionFailed: 'Akce se nezdařila',
      installBlockedTitle: name => `${name} se nepodařilo nainstalovat`,
      installBlockedMessage: (findings, unverified) =>
        `Bezpečnostní kontrola označila ${findings > 0 ? `${findings} ${findings === 1 ? 'položku' : findings >= 2 && findings <= 4 ? 'položky' : 'položek'}` : 'rizikové vzory'} ke kontrole${unverified ? ' a dovednost pochází z neověřeného zdroje' : ''}. Než autorovi začnete důvěřovat, přečtěte si výsledek kontroly.`,
      viewScan: 'Zobrazit kontrolu',
      openLog: 'Otevřít protokol',
      actionLog: 'Záznam akcí',
      alreadyInstalled: name => `"${name}" je již nainstalována`,
      loadFailed: 'Nepodařilo se načíst hub',
      previewFailed: 'Náhled dovednosti se nezdařil',
      scanFailed: 'Bezpečnostní kontrola se nezdařila',
      searchFailed: 'Vyhledávání v hubu se nezdařilo'
    }
  },
  starmap: {
    title: 'Mapa paměti',
    subtitle: (nodes, clusters) => `${nodes} dovedností v ${clusters} kategoriích`,
    close: 'Zavřít paměťový graf',
    refresh: 'Obnovit',
    memory: 'Paměť',
    filterAll: 'Všechny',
    filterUsed: 'Použité',
    filterLearned: 'Naučeno',
    viewGraph: 'Graf',
    loadFailed: 'Nelze načíst paměťový graf',
    loading: 'Načítání…',
    emptyTitle: 'Zatím se nic nenaučilo',
    emptyDesc: 'Jak Hermes vytváří dovednosti a vzpomínky pro vaši práci, objeví se zde.',
    share: 'Sdílet mapu',
    shareHint:
      'Zkopírujte kód pro sdílení této mapy, nebo vložte jednu k načtení. Obsahuje pouze rozložení, ne vaši paměť nebo dovednostní text.',
    shareTitle: 'Importovat / exportovat mapu',
    sharePlaceholder: 'Vložit kód mapy...',
    copy: 'Kopírovat kód mapy',
    copied: 'Zkopírováno!',
    importMap: 'Importovat mapu',
    importBtn: 'Načíst',
    importEmpty: 'Vložte kód mapy, který chcete načíst.',
    importSuccess: nodes => `Načtena mapa s ${nodes} ${nodes === 1 ? 'uzlem' : 'uzly'}.`,
    importedBadge: 'importovaná mapa',
    resetToMine: 'Vrátit se k mé mapě'
  },
  gatewayGroupOpen: {
    opening: 'Otevírání skupiny brány…',
    lookupFailed: 'Skupinu se na bráně nepodařilo dohledat. Zkuste to znovu.',
    missing: 'Tato skupina brány už neexistuje.'
  },
  agents: {
    extendedTranscript: 'Rozšířený přepis',
    transcriptTruncated: 'Zobrazuje se posledních 16 KiB',
    transcriptUnavailable: 'Živý přepis není dostupný',
    close: 'Zavřít agenty',
    title: 'Strom delegovaných agentů',
    subtitle: 'Aktivita subagentů v reálném čase během aktuálního tahu.',
    emptyTitle: 'Žádní živí agenti',
    emptyDesc: 'Když se během tahu deleguje práce, subagenti zde průběžně zobrazují svůj postup.',
    running: 'Probíhá',
    failed: 'Selhalo',
    done: 'Hotovo.',
    streaming: 'Streamování',
    files: 'Soubory',
    moreFiles: count => `Další soubory (+${count})`,
    moreAgents: count => `Další agenti (+${count})`,
    queued: 'Ve frontě',
    waitingActivity: 'Čeká se na aktivitu',
    steer: 'Nasměrovat',
    steerPlaceholder: 'Pokyny pro tohoto dílčího agenta',
    steerQueued: 'Zařazeno pro příští kontrolní bod',
    stopRequested: 'Vyžádáno zastavení',
    requestRejected: 'Dílčí agent požadavek nepřijal',
    delegation: index => `Delegace ${index}`,
    workers: count => `Počet pracovníků: ${count}`,
    workersActive: count => `Aktivních pracovníků: ${count}`,
    agentsCount: count => `${count} ${count === 1 ? 'agent' : count >= 2 && count <= 4 ? 'agenti' : 'agentů'}`,
    activeCount: count => `Aktivních: ${count}`,
    failedCount: count => `Počet neúspěšných agentů: ${count}`,
    toolsCount: count => `Počet nástrojů: ${count}`,
    filesCount: count => `Počet souborů: ${count}`,
    updatedAgo: age => `aktualizováno ${age}`,
    ageNow: 'Teď',
    ageSeconds: seconds => `před ${seconds} s`,
    ageMinutes: minutes => `před ${minutes} min`,
    ageHours: hours => `před ${hours} h`,
    ageDays: days => `před ${days} d`,
    durationSeconds: seconds => `${seconds} s`,
    durationMinutes: (minutes, seconds) => `${minutes} min ${seconds} s`,
    tokens: value => `${value} tok`,
    requestUnconfirmed: 'Doručení se nepotvrdilo. Než zprávu pošlete znovu, zkontrolujte, jak subagent postupuje.',
    steerUnavailable:
      'Verze Hermesu, ve které tento chat běží, nepodporuje předávání pokynů běžícím subagentům. Aktualizujte ji na příslušném počítači.',
    stopUnavailable:
      'Tato verze Hermesu neumí zastavit jednoho subagenta. Aktualizujte Hermes tam, kde tento chat běží, nebo zastavte celý tah.'
  },
  commandCenter: {
    close: 'Zavřít příkazové centrum',
    paletteTitle: 'Příkazová paleta',
    back: 'Zpět',
    searchPlaceholder: 'Hledat relace, zobrazení a akce',
    goTo: 'Přejít na',
    goToSession: 'Přejít na relaci',
    branches: 'Větve',
    projects: 'Projekty',
    openFolder: 'Otevřít složku jako projekt...',
    openFolderAt: path => `Otevřít složku jako projekt — ${path}`,
    newSessionInProject: project => `Nová relace v projektu ${project}`,
    commands: 'Příkazy',
    startInBranch: branch => `Nová relace ve větvi ${branch}`,
    commandCenter: 'Příkazové centrum',
    appearance: 'Vzhled',
    settings: 'Nastavení',
    allAgents: 'Všichni agenti',
    agentLabel: 'Agent',
    portalBilling: 'Fakturace a kredity se spravují v Portalu',
    status: 'Stav',
    troubleshooting: 'Řešení problémů',
    logs: 'Logy',
    thisDevice: 'Toto zařízení',
    activeChats: 'Aktivní chaty',
    versionLabel: 'Verze',
    changeTheme: 'Změnit téma',
    changeColorMode: 'Změnit barevný režim...',
    pets: {
      title: 'Domácí zvířata',
      placeholder: 'Hledat zvířata...',
      loading: 'Načítám galerii Petdex...',
      error: 'Nepodařilo se připojit ke galerii Petdex.',
      staleBackend: 'Chcete-li používat mazlíčky, restartujte Hermes. Backend byl spuštěn před přidáním této funkce.',
      empty: 'Žádná odpovídající zvířata.',
      turnOff: 'Vypni to.',
      turnOn: 'Zapnout',
      installed: 'Nainstalované',
      generatedTag: 'Generován',
      adoptFailed: 'Nemohl jsem adoptovat to zvíře.',
      toggleFailed: enabled => `Mazlíčka se nepodařilo ${enabled ? 'zapnout' : 'vypnout'}.`,
      noneAvailable: 'Nejsou dostupní žádní mazlíčci. Níže vyberte mazlíčka k instalaci.'
    },
    generatePet: {
      title: 'Generovat mazlíčka',
      placeholder: 'Popište mazlíčka, kterého chcete vygenerovat…',
      promptHint: 'Napište popis a stisknutím Enter vytvořte čtyři návrhy vzhledu.',
      readyHint: 'Stisknutím Enter vytvořte podle svého popisu čtyři návrhy vzhledu.',
      generate: 'Generovat',
      generating: 'Generuji...',
      retry: 'Znovu se snažte',
      hatch: 'Vytvořit',
      spawning: 'Vytváření…',
      hatching: 'Líhnutí vašeho mazlíčka…',
      hatchingSub: 'Přivést ho k životu...',
      hatched: 'Vylíhlo se to!',
      hatchRow: (_state, done, total) => `Kreslení snímku ${done} z ${total}…`,
      hatchComposing: 'Skládání dohromady…',
      hatchSaving: 'Už to skoro je...',
      namePlaceholder: 'Jméno vašeho mazlíčka',
      staleBackend: 'Aktualizujte Hermes, abyste mohli generovat mazlíčky.',
      backgroundHint: 'Toto okno můžete zavřít. Hermes vás upozorní, až bude hotovo.',
      slowProviderHint: 'To může trvat několik minut.',
      remix: 'Přepracovat',
      remixConfirmTitle: 'Přepracovat tento vzhled?',
      remixConfirmBody:
        'To vytváří novou sadu návrhů, které používají tento jako výchozí bod. Může to trvat několik minut.',
      genericError: 'Generování se nezdařilo. Zkuste to znovu nebo vyberte jiný návrh.',
      referenceImageTooLarge: 'Referenční obrázek je příliš velký. Použijte jeden pod 16 MB.',
      referenceImageInvalid: 'Nelze přečíst tento referenční obrázek. Zkuste PNG, JPG, WebP nebo GIF.',
      adopt: 'Přijmout',
      startOver: 'Začít znovu'
    },
    installTheme: {
      title: 'Nainstalovat motiv…',
      pageTitle: 'Nainstalovat motiv',
      placeholder: 'Prohledat tržiště VS Code…',
      loading: 'Načítám tržiště…',
      error: 'Tržiště se nepodařilo načíst.',
      empty: 'Žádná odpovídající témata.',
      install: 'Nainstalovat',
      installing: 'Instalace...',
      installed: 'Nainstalované',
      installs: count => `Počet instalací: ${count}`
    },
    settingsFields: 'Nastavení polí',
    mcpServers: 'Servery MCP',
    archivedChats: 'Archivované chaty',
    sections: {
      maintenance: 'Údržba',
      sessions: 'Relace',
      system: 'Systém',
      usage: 'Použití'
    },
    nav: {
      newChat: { title: 'Nová relace', detail: 'Zahájit novou relaci' },
      settings: { title: 'Nastavení', detail: 'Konfigurovat Hermes Desktop' },
      capabilities: {
        title: 'Schopnosti',
        detail: 'Dovednosti, nástroje, servery MCP a pluginy'
      },
      messaging: {
        title: 'Posílání zpráv',
        detail: 'Nastavit Telegram, Slack, Discord, a další'
      },
      artifacts: { title: 'Artefakty', detail: 'Procházet generované výstupy' }
    },
    sectionEntries: {
      sessions: {
        title: 'Panel relací',
        detail: 'Hledat, připínat a spravovat relace'
      },
      system: {
        title: 'Systémový panel',
        detail: 'Stav brány, protokoly a diagnostika'
      },
      usage: {
        title: 'Panel použití',
        detail: 'Využití tokenů a dovedností'
      }
    },
    providerNavigate: 'Navigovat',
    providerSessions: 'Relace',
    refresh: 'Obnovit',
    refreshing: 'Osvěžující...',
    noResults: 'Nebyly nalezeny žádné odpovídající výsledky.',
    pinSession: 'Připnout relaci',
    unpinSession: 'Odepnout relaci',
    exportSession: 'Exportovat relaci',
    deleteSession: 'Smazat relaci',
    noSessions: 'Zatím žádná relace.',
    gatewayRunning: 'Brána pro zprávy je spuštěna',
    gatewayStopped: 'Brána pro zprávy je zastavena',
    hermesActiveSessions: (version, count) => `Hermes ${version} · Aktivní relace ${count}`,
    restartGateway: 'Restartovat bránu',
    openBrowser: 'Zobrazit / skrýt prohlížeč',
    toggleBrowser: 'Přepnout prohlížeč',
    gatewayRestartFailed: 'Restart brány selhal.',
    sharedGatewayRestartTitle: 'Restartovat sdílenou bránu?',
    sharedGatewayRestartDescription: bots => `Znovu se připojí všichni boti na tomto zařízení: ${bots}`,
    sharedGatewayRestartConfirm: 'Restartovat vše',
    sharedGatewayRestarted: count =>
      `Sdílená brána byla restartována (${count} ${count === 1 ? 'bot' : count >= 2 && count <= 4 ? 'boti' : 'botů'})`,
    updateHermes: 'Aktualizovat Hermes',
    reloadWindow: 'Znovu načíst okno',
    actionRunning: 'probíhá',
    actionDone: 'Hotovo',
    actionFailed: 'selhal',
    actionStartedWaiting: 'Akce začala, čekáme na status...',
    loadingStatus: 'Načítání stavu…',
    recentLogs: 'Nedávné záznamy',
    noLogs: 'Zatím žádné záznamy.',
    days: count => `${count}d`,
    statSessions: 'Relace',
    statApiCalls: 'Volání API',
    statTokens: 'Vstupní/výstupní tokeny',
    loadingUsage: 'Načítám použití...',
    noUsage: period => `Za poslední ${period}denní období nebylo zaznamenáno žádné použití.`,
    retry: 'Znovu se snažte',
    dailyTokens: 'Denní tokeny',
    input: 'vstup',
    output: 'výstup',
    noDailyActivity: 'Žádná denní aktivita.',
    topModels: 'Top modely',
    noModelUsage: 'Zatím žádné použití modelu.',
    topSkills: 'Nejlepší dovednosti',
    noSkillActivity: 'Zatím žádná aktivita dovedností.',
    actions: count => `Počet akcí: ${count}`,
    logFile: 'Soubor záznamu',
    logLevel: 'Úroveň',
    logSearchPlaceholder: 'Filtrovat řádky záznamů...',
    maintenance: {
      runOps: 'Diagnostika',
      doctor: 'Spustit diagnostiku',
      doctorDesc: 'Zdravotní kontrola instalace, konfigurace a poskytovatelů',
      securityAudit: 'Bezpečnostní audit',
      securityAuditDesc: 'Skenovat konfiguraci a dovednosti pro riskantní nastavení',
      backup: 'Vytvořit zálohu',
      backupDesc: 'Zabalit do ZIPu konfiguraci, vzpomínky, dovednosti a relace',
      debugShare: 'Sdílet diagnostiku',
      debugShareDesc:
        'Odeslat týmu Nous neveřejný diagnostický balíček s úplnými protokoly. Po 14 dnech se automaticky smaže.',
      debugShareConfirm: 'Odeslat diagnostiku soukromě týmu Nous?',
      debugShareConfirmDesc:
        'Diagnostický balíček se odešle do interního úložiště Nous. Nebude veřejně dostupný. Obsahuje údaje o systému (operační systém, verze Pythonu a Hermesu, poskytovatel a informace o tom, které klíče API jsou nastavené, nikdy však samotné klíče) a úplné protokoly agenta, služby Hermes a desktopové aplikace (každý až 512 KB). Pokud jsou k dispozici protokoly aktualizací, přiloží se také. Protokoly pravděpodobně obsahují části konverzací, výstupy nástrojů a cesty k souborům. Před odesláním Hermes skryje tajné údaje. Balíček mohou zobrazit jen pracovníci Nous a pověření moderátoři Discordu. Po 14 dnech se automaticky smaže.',
      debugShareSend: 'Odeslat do Nous',
      debugShareRunning: 'Odesílám diagnostiku týmu Nous…',
      debugShareSent: 'Odesláno soukromě týmu Nous',
      debugShareSentDesc:
        'Tento odkaz mohou otevřít jen pracovníci Nous. Pošlete ho nebo referenční ID do svého vlákna podpory. Balíček se po 14 dnech automaticky smaže.',
      debugShareViewLink: 'Odkaz pro tým podpory',
      debugShareReference: 'Referenční ID',
      debugShareFailed: 'Sdílení diagnostiky selhalo',
      debugShareBackendTooOld:
        'Neodesláno: Hermes, ke kterému je tato aplikace připojena, je pro soukromé sdílení diagnostiky příliš starý. Aktualizujte Hermes tam, kde běží, a zkuste to znovu.',
      copyLink: 'Kopírovat odkaz',
      linkCopied: 'Odkaz kopírován',
      copyId: 'Kopírovat ID',
      idCopied: 'Referenční ID zkopírováno',
      curator: 'Kurátor dovedností',
      curatorDesc: 'Kontrola na pozadí, která archivuje zastaralé dovednosti vytvořené agenty',
      curatorPaused: 'Pozastaveno',
      curatorActive: 'Aktivní',
      curatorDisabled: 'Zakázáno',
      curatorLastRun: when => `Poslední spuštění ${when}`,
      curatorNeverRan: 'Ještě nebylo spuštěno',
      pause: 'Pauza',
      resume: 'Pokračovat',
      runNow: 'Spustit nyní',
      memoryData: 'Údaje o paměti',
      memoryFile: 'Paměť agenta (MEMORY.md)',
      userFile: 'Uživatelský profil (USER.md)',
      bytes: size => size,
      empty: 'prázdný',
      resetMemory: 'Resetovat paměť',
      resetUser: 'Resetovat profil',
      resetAll: 'Resetovat obojí',
      resetConfirm: target => `Smazat ${target}? Tuto akci nelze vrátit zpět.`,
      resetDone: files => `Smazáno ${files}.`,
      resetFailed: 'Reset paměti selhal',
      actionStarted: name => `${name} bylo spuštěno — načítání protokolu…`,
      actionFailed: name => `${name} selhalo spuštění`,
      running: 'Probíhá…',
      viewLog: 'Záznam akcí'
    }
  },
  messaging: {
    sections: { setUp: 'Nastavit', notSetUp: 'Nenastaveno' },
    manage: 'Spravovat',
    setUp: 'Nastavit',
    filter: 'Filtr',
    filterShow: 'Zobrazit',
    clearSearch: 'Vymazat hledání',
    waitingChip: count => `${count} ${count === 1 ? 'čeká' : count >= 2 && count <= 4 ? 'čekají' : 'čeká'}`,
    turnOn: name => `Zapnout ${name}`,
    noChanges: 'Žádné změny k uložení',
    emptyTitle: 'Nenalezeny žádné platformy pro zprávy',
    emptyQuery: query => `Žádná platforma neodpovídá „${query}“.`,
    emptyBody: 'Zkuste jiné hledání nebo filtr.',
    catalog: {
      sectionTitle: 'Připraveno k instalaci',
      badges: { official: 'Oficiální', verified: 'Ověřeno' },
      notInstalled: 'Není nainstalováno',
      intro: name =>
        `${name} je plugin z katalogu Hermes. Instalací se zapne, poté zde můžete zadat jeho přihlašovací údaje.`,
      disclosure: 'Upozornění:',
      install: 'Nainstalovat',
      installing: 'Probíhá instalace…',
      installed: name => `${name} je nainstalováno`,
      installedDetail: 'Zadejte přihlašovací údaje pro připojení.',
      installFailed: name => `Nepodařilo se nainstalovat ${name}`,
      lazyOff:
        'Automatické instalace pluginů jsou vypnuté (security.allow_lazy_installs), takže jej Hermes odsud neinstaluje.',
      runCommand: 'Nainstalujte jej v terminálu:'
    },
    search: 'Hledat platformy pro zprávy…',
    statusFilter: {
      all: 'Vše',
      bad: 'Chyby',
      good: 'Připojeno',
      muted: 'Neaktivní',
      warn: 'Vyžaduje pozornost'
    },
    loading: 'Načítám platformy pro zprávy…',
    loadFailed: 'Platformy pro zprávy se nepodařilo načíst',
    states: {
      connected: 'Připojen',
      connecting: 'Připojování',
      disabled: 'Zakázáno',
      fatal: 'Chyba',
      gateway_stopped: 'Brána pro zprávy je zastavena',
      not_configured: 'Potřebuje nastavení',
      pending_restart: 'Restart je nutný',
      retrying: 'Znovu se snaží',
      startup_failed: 'Spuštění selhalo'
    },
    unknown: 'Neznámý',
    hintPendingRestart: 'Restartujte bránu ze stavového řádku a použijte tuto změnu.',
    sharedListenerUrl: 'Poskytováno posluchačem sdílené brány na adrese',
    hintGatewayStopped: 'Spusťte bránu ze stavového řádku pro připojení.',
    credentialsSet: 'Přihlašovací údaje jsou nastaveny.',
    needsSetup: 'Potřebuje nastavení',
    gatewayStopped: 'Brána pro zprávy je zastavena',
    getCredentials: 'Získejte své pověření',
    openSetupGuide: 'Otevřít návod k nastavení',
    required: 'Požadované',
    recommended: 'Doporučené',
    advanced: count => `Pokročilé (${count})`,
    noTokenNeeded:
      'Tato platforma zde token nepotřebuje. Použijte výše uvedený návod k nastavení a potom ji níže povolte.',
    enabled: 'Povoleno',
    disabled: 'Zakázáno',
    unsavedChanges: 'Neuložené změny',
    saving: 'Ukládání…',
    saveChanges: 'Uložit změny',
    saved: 'Uloženo',
    replaceValue: 'Nahradit aktuální hodnotu',
    openDocs: 'Otevřít dokumentaci',
    clearField: key => `Vymazat ${key}`,
    clearConfirmTitle: key => `Vymazat ${key}?`,
    clearConfirmDesc: platform => `${platform} ztratí tuto uloženou hodnotu. Vložte ji znovu pro obnovení.`,
    addListEntry: 'Přidat další',
    removeListEntry: 'Odebrat',
    listEntryPlaceholder: 'Zadejte ID',
    enableAria: name => `Povolit ${name}`,
    disableAria: name => `Zakázat ${name}`,
    platformEnabled: name => `${name} povoleno`,
    platformDisabled: name => `${name} vypnuto`,
    restartToApply: 'Tato změna nabývá účinku po restartu brány.',
    setupSaved: name => `${name}: nastavení uloženo`,
    restartToReconnect: 'Nové přihlašovací údaje se projeví po restartování brány.',
    appliedLive: 'Použito na spuštěné bráně.',
    connectingLive: 'Spuštěná brána se připojuje pomocí nových přihlašovacích údajů.',
    keyCleared: key => `Pole ${key} bylo vymazáno.`,
    setupUpdated: name => `${name}: nastavení bylo aktualizováno.`,
    failedUpdate: name => `Nepodařilo se aktualizovat ${name}`,
    failedSave: name => `Nepodařilo se uložit ${name}`,
    failedClear: key => `Nepodařilo se vymazat ${key}`,
    pendingRequests: count => `Čekající žádosti (${count})`,
    pendingAria: count =>
      `${count} ${count === 1 ? 'čekající žádost' : count >= 2 && count <= 4 ? 'čekající žádosti' : 'čekajících žádostí'} o spárování`,
    approvedUsers: count => `Schválení uživatelé (${count})`,
    approve: 'Schválit',
    approving: 'Schvalování…',
    revoke: 'Odebrat přístup',
    revoking: 'Odebírání přístupu…',
    revokeAria: name => `Odebrat přístup uživateli ${name}`,
    revokeTitle: 'Zrušit přístup',
    revokeDesc: name => `${name} ztratí přístup a při své příští zprávě už nebude rozpoznán.`,
    approvedUser: name => `Přístup uživatele ${name} byl schválen.`,
    approvedHint: 'Rozpoznají se automaticky při své další zprávě.',
    revokedUser: name => `Uživateli ${name} byl odebrán přístup.`,
    failedApprove: name => `Nepodařilo se schválit ${name}`,
    failedRevoke: name => `Nepodařilo se odebrat přístup uživateli ${name}`,
    pairingLockedOut: 'Příliš mnoho neúspěšných pokusů o schválení. Platforma je dočasně uzamčena; zkuste to později.',
    waitingSince: minutes => (minutes < 1 ? 'právě teď' : `před ${minutes} min`),
    restartNeeded: 'Uloženo. Aby se nové nastavení projevilo, restartujte bránu zpráv.',
    restartNow: 'Restartovat nyní',
    restarting: 'Restartování…',
    restartFailedManual: 'Hermes se kvůli použití nastavení zpráv nepodařilo restartovat',
    restartFailedManualDetail: 'Zkuste restart znovu; pokud opět selže, otevřete protokoly a odešlete diagnostiku.',
    restartAgain: 'Restartovat znovu',
    openLogs: 'Otevřít protokoly',
    relayLink: {
      title: 'Týmová brána',
      badge: 'Bez tokenu bota',
      intro: platform =>
        `Pro spojení s tímto agentem využívá ${platform} sdíleného bota Hermes. Propojte s ním svůj účet na platformě ${platform} a napište botovi zprávu. Odpoví vám váš agent.`,
      link: platform => `Propojit ${platform}`,
      linkAnother: platform => `Propojit další účet ${platform}`,
      linkedAccounts: 'Propojené účty',
      unlink: 'Odpojit',
      unlinkFailed: 'Tento účet se nepodařilo odpojit',
      unlinkConfirmTitle: 'Odpojit tento účet?',
      unlinkConfirmDesc: (account, platform) =>
        `${account} už nemůže psát Hermesu na ${platform}, dokud se znovu nepřipojí.`,
      stepOpen: platform => `1. Naskenujte kód telefonem, nebo otevřete bota v ${platform}.`,
      stepSend: '2. Pošlete botovi tuto zprávu z účtu, který chcete propojit:',
      open: platform => `Otevřít ${platform}`,
      copy: 'Kopírovat zprávu',
      copied: 'Zkopírováno',
      copyFailed: command => `Kopírování selhalo. Napište místo toho ${command}.`,
      waiting: 'Čeká se, až bot uvidí vaši zprávu. Kód platí jen jednou.',
      linked: platform => `Účet ${platform} je propojen. Napište botovi — budete mluvit se svým agentem.`,
      expired: 'Platnost kódu vypršela dřív, než se stihl použít. Získejte nový kód a zkuste to znovu.',
      refused: platform => `${platform} propojení odmítl. Získejte nový kód a zkuste to znovu.`,
      qrAlt: platform => `QR kód sdíleného bota ${platform}`,
      managed: 'Spravuje Týmová brána',
      managedNote: platform =>
        `Zprávy na tomto nasazení zajišťuje Týmová brána, takže brána při každém startu vypne přímé připojení ${platform}. Aby běželo souběžně s relay, nastavte v prostředí brány GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS=true (přímé připojení brání škálování na nulu a může doručit zprávy dvakrát).`,
      managedIntro: 'Účty tohoto agenta se propojují z portálu Nous.',
      openPortal: 'Propojit účty na portálu Nous',
      noNewAccount: platform =>
        `Kód už není aktivní a žádný nový účet se neobjevil. Pokud váš účet ${platform} v seznamu není, získejte nový kód a zkuste to znovu.`
    },
    telegramQr: {
      title: 'Zvolte způsob připojení bota Telegram',
      subtitle: 'Obě možnosti připojí bota, kterého ovládáte, a uloží jeho údaje pouze do této instalace Hermesu.',
      quickSetup: 'Rychlé nastavení',
      recommended: 'Doporučené',
      quickHelp:
        'Naskenujte QR kód a potvrďte jej v Telegramu. Hermes vytvoří bota a automaticky zjistí vaše uživatelské ID Telegramu.',
      createWithQr: 'Vytvořit pomocí QR',
      starting: 'Spouštění…',
      replaceWarning:
        'Údaje Telegramu jsou již nastavené. Nové nastavení QR nebo token bota při uložení nahradí současného bota.',
      scanHint: 'Naskenujte kód aplikací Telegram v telefonu nebo otevřete odkaz v tomto počítači.',
      waiting: 'Čeká se na Telegram…',
      expiresIn: remaining => `Vyprší za ${remaining}`,
      expired: 'Platnost vypršela',
      openTelegram: 'Otevřít Telegram',
      ready: 'Bot byl vytvořen',
      allowedUsers: 'Povolení uživatelé',
      ownerDetected: 'Vlastník byl rozpoznán',
      addAtLeastOne: 'Přidejte alespoň jedno uživatelské ID Telegramu.',
      userIdPlaceholder: 'Uživatelské ID Telegramu',
      add: 'Přidat',
      numericOnly: 'Povolená uživatelská ID Telegramu musí být číselná.',
      saveAndRestart: 'Uložit a restartovat',
      applying: 'Ukládání…',
      pairingExpired: 'Platnost párování Telegramu vypršela. Zahajte nové nastavení pomocí QR.',
      stillWaiting: detail => `Stále se čeká na Telegram. Další pokus po: ${detail}`,
      savedRestarting: 'Telegram byl uložen; brána se restartuje…',
      savedRestartFailed: detail => `Telegram byl uložen; restart brány selhal${detail}`
    },
    fieldCopy: {
      TELEGRAM_BOT_TOKEN: {
        label: 'Token bota',
        help: 'Vytvořte bota pomocí @BotFather a vložte token, který vám poskytne.',
        placeholder: 'Vložit telegram bot token'
      },
      TELEGRAM_ALLOWED_USERS: {
        label: 'Povolená identifikační čísla uživatele Telegramu',
        help: 'Doporučeno. Číselná ID z @userinfobot, každé do samostatného pole. Bez tohoto seznamu povolených uživatelů může botovi poslat soukromou zprávu kdokoli.'
      },
      TELEGRAM_PROXY: {
        label: 'URL proxy serveru',
        help: 'Je potřeba pouze v sítích, kde je Telegram blokován.'
      },
      DISCORD_BOT_TOKEN: {
        label: 'Token bota',
        help: 'Vytvořte aplikaci na portálu Discord Developer, přidejte bota a vložte jeho token.'
      },
      DISCORD_ALLOWED_USERS: {
        label: 'Povolená uživatelská ID Discordu',
        help: 'Doporučeno. Uživatelská ID Discordu, každé do samostatného pole.'
      },
      DISCORD_REPLY_TO_MODE: {
        label: 'Styl odpovídání',
        help: 'first, all nebo off.'
      },
      DISCORD_ALLOW_ALL_USERS: {
        label: 'Povolit všem uživatelům Discordu',
        help: 'Pouze pro vývoj. Je-li tato volba zapnutá, kdokoli může botovi poslat soukromou zprávu bez kontroly seznamu povolených uživatelů.'
      },
      DISCORD_HOME_CHANNEL: {
        label: 'ID domovského kanálu',
        help: 'Kanál, do kterého bot odesílá aktivní zprávy, například výstupy naplánovaných úloh a připomínky.'
      },
      DISCORD_HOME_CHANNEL_NAME: {
        label: 'Název domovského kanálu',
        help: 'Zobrazovaný název domovského kanálu v protokolech a stavovém výstupu.'
      },
      BLUEBUBBLES_ALLOW_ALL_USERS: {
        label: 'Povolit všechny uživatele iMessage',
        help: 'Je-li tato volba zapnutá, seznam povolených uživatelů BlueBubbles se nekontroluje.'
      },
      MATTERMOST_ALLOW_ALL_USERS: {
        label: 'Povolit všem Mattermost uživatelům'
      },
      MATTERMOST_HOME_CHANNEL: { label: 'Domácí kanál' },
      QQ_ALLOW_ALL_USERS: { label: 'Povolit všem QQ uživatelům' },
      QQBOT_HOME_CHANNEL: {
        label: 'QQ domácí kanál',
        help: 'Výchozí kanál nebo skupina pro cron doručení.'
      },
      QQBOT_HOME_CHANNEL_NAME: { label: 'QQ název domovského kanálu' },
      SLACK_BOT_TOKEN: {
        label: 'Token bota Slack',
        help: 'Po instalaci aplikace Slack použijte token bota z části OAuth & Permissions.',
        placeholder: 'Vložit Slack bot token'
      },
      SLACK_APP_TOKEN: {
        label: 'Token aplikace Slack',
        help: 'Použijte token na úrovni aplikace, který je vyžadován pro režim Socket Mode.',
        placeholder: 'Vložte token aplikace Slack'
      },
      SLACK_ALLOWED_USERS: {
        label: 'Povolené ID uživatelů Slacku',
        help: 'Doporučeno. Uživatelská ID Slacku, každé do samostatného pole.'
      },
      MATTERMOST_URL: {
        label: 'URL serveru',
        placeholder: 'https://mattermost.example.com'
      },
      MATTERMOST_TOKEN: { label: 'Token bota' },
      MATTERMOST_ALLOWED_USERS: {
        label: 'Povolená uživatelská ID',
        help: 'Doporučeno. Uživatelská ID Mattermostu, každé do samostatného pole.'
      },
      MATRIX_HOMESERVER: {
        label: 'URL domovského serveru',
        placeholder: 'https://matrix.org'
      },
      MATRIX_ACCESS_TOKEN: { label: 'Přístupový token' },
      MATRIX_USER_ID: {
        label: 'ID uživatele botu',
        placeholder: '@hermes:example.org'
      },
      MATRIX_ALLOWED_USERS: {
        label: 'Povolená ID uživatelů Matrixu',
        help: 'Doporučeno. Uživatelská ID ve formátu @user:server, každé do samostatného pole.'
      },
      SIGNAL_HTTP_URL: {
        label: 'URL mostu Signal',
        placeholder: 'http://127.0.0.1:8080',
        help: 'URL spuštěného REST mostu signal-cli.'
      },
      SIGNAL_ACCOUNT: {
        label: 'Telefonní číslo',
        help: 'Číslo registrované u vašeho mostu signal-cli.'
      },
      SIGNAL_ALLOWED_USERS: {
        label: 'Povolení uživatelé Signalu',
        help: 'Doporučeno. Identifikátory Signalu, každý do samostatného pole.'
      },
      WHATSAPP_ENABLED: {
        label: 'Povolit most WhatsApp',
        help: 'Tato hodnota se nastavuje automaticky přepínačem níže. Neměňte ji, pokud nevíte, že ji potřebujete.'
      },
      WHATSAPP_MODE: { label: 'Režim mostu' },
      WHATSAPP_ALLOWED_USERS: {
        label: 'Povolení uživatelé WhatsAppu',
        help: 'Doporučeno. Telefonní čísla nebo ID WhatsAppu, každé do samostatného pole.'
      }
    },
    platformIntro: {}
  },
  webhooks: {
    search: 'Hledat webhooky…',
    loading: 'Načítání webhooků…',
    loadFailed: 'Webhooky se nepodařilo načíst',
    subscriptions: count => `Odběry (${count})`,
    hint: 'Odběry podporují hot-reload po spuštění přijímače. Zakázané odběry odmítají příchozí události.',
    empty: 'Zatím žádné odběry.',
    disabledTitle: 'Přijímač webhooků je vypnutý',
    disabledBody:
      'Webhooky fungují jako samostatná brána platformy. Povolte je zde, aby přijímaly příchozí události HTTP; chatovací kanály jsou potřeba pouze tehdy, když odběr doručuje zprávy do Telegramu, Discordu, Slacku nebo jiného kanálu.',
    enable: 'Povolit webhooky',
    enabling: 'Povolování…',
    enabled: name => `Povoleno: "${name}"`,
    disabled: name => `Zakázáno: "${name}"`,
    enableRow: 'Povolit',
    disableRow: 'Zakázat',
    delete: 'Odstranit',
    deleting: 'Odstraňování…',
    deleted: 'Webhook smazán',
    deleteTitle: 'Smazat webhook',
    deleteDescPrefix: 'Tímto trvale odstraníte ',
    deleteDescSuffix: '. Tuto akci nelze vrátit zpět.',
    deleteFailed: name => `Smazání selhalo "${name}"`,
    toggleFailed: (name, enabled) => `Nepodařilo se ${enabled ? 'zapnout' : 'vypnout'} „${name}“`,
    newSubscription: 'Nový odběr',
    restarting: 'Brána se restartuje…',
    restartNeeded:
      'Webhooks jsou povoleny, ale brána stále potřebuje restartovat, než se může přijímač připojit online.',
    restartGateway: 'Restartovat bránu',
    restartingGateway: 'Restartuje se…',
    restartFailed: detail => `Restart brány selhal${detail}`,
    enabledRestarting: 'Webhooks zapnuto; restartování brány...',
    all: '(všechny)',
    deliverOnly: 'pouze dodat',
    createdTitle: 'Vytvořeno předplatné',
    createdSecretHint: 'Tajný klíč zkopírujte nyní; zobrazí se pouze jednou.',
    webhookUrl: 'URL webhooku',
    secretOnce: 'Tajný klíč (zobrazí se pouze jednou)',
    done: 'Hotovo.',
    fieldName: 'Název',
    fieldNamePlaceholder: 'např. github-push',
    fieldDescription: 'Popis',
    fieldDescriptionPlaceholder: 'Co tento webhook dělá (nepovinné)',
    fieldEvents: 'Události',
    fieldEventsPlaceholder: 'Oddělte čárkami; prázdné pole znamená všechny události',
    fieldSkills: 'Dovednosti',
    fieldSkillsPlaceholder: 'Názvy dovedností oddělené čárkami (volitelné)',
    fieldDeliver: 'Doručit',
    fieldDeliverOnly: 'Doručit pouze data události',
    fieldSignature: 'Podpis',
    fieldSignatureHint:
      'Jediné schéma podpisu, které tato trasa přijímá. Dodávky z GitHubu, GitLabu a Linearu potřebují vlastní nastavení.',
    signatureOptions: {
      generic: 'Obecné (s časovým razítkem)',
      github: 'GitHub',
      gitlab: 'GitLab',
      linear: 'Linear'
    },
    fieldPrompt: 'Zadání',
    fieldPromptPlaceholder: 'Pokyny pro agenta při spuštění tohoto webhooku (volitelné)',
    nameRequired: 'Požadované jméno',
    create: 'Vytvořit',
    creating: 'Tvořím...',
    created: 'Vytvořeno',
    createFailed: detail => `Selhalo vytvoření: ${detail}`,
    copy: 'Kopírovat',
    deliverOptions: {
      log: 'Záznam',
      telegram: 'Telegram',
      discord: 'Discord',
      slack: 'Slack',
      email: 'E-mail',
      github_comment: 'GitHub komentář'
    }
  },
  profiles: {
    close: 'Zavřít profily',
    nameHint: 'Malá písmena, číslice, pomlčky a podtržení. Musí začít s písmenem nebo číslicí.',
    title: 'Profily',
    count: count => `${count} ${count === 1 ? 'profil' : count >= 2 && count <= 4 ? 'profily' : 'profilů'}`,
    search: 'Prohledat profily...',
    loading: 'Načítám profily...',
    newProfile: 'Nový profil',
    importProfile: 'Importovat profil...',
    exportProfile: 'Exportovat profil...',
    imported: 'Profil importován',
    importLeftOut:
      'Ze sdíleného souboru config.yaml se nezkopírovala tato nastavení (v případě potřeby je nastavte sami)',
    exported: 'Profil exportován',
    failedImport: 'Nepodařilo se importovat profil',
    failedExport: 'Nepodařilo se exportovat profil.',
    exportNeedsHost: name =>
      `Prohlížeč nedokáže uložit archiv profilu. Na hostiteli Hermes spusťte: hermes profile export ${name}`,
    allProfiles: 'Všechny profily',
    showAllProfiles: 'Zobrazit všechny profily',
    notServedHere: 'Zde není k dispozici',
    switchToProfile: name => `Přepnout na ${name}`,
    switchToConnection: name => `Přepnout na ${name}`,
    switchConnectionFailed: name => `Nelze připojit k ${name}`,
    manageProfiles: 'Spravovat profily...',
    connectGateway: 'Spravovat brány...',
    fleet: {
      allOnGateway: 'Všechny profily na této bráně',
      gateway: gateway => `Profily na ${gateway}`,
      gatewayUnreachable: gateway => `${gateway} · nedostupné`,
      onGateway: (name, gateway) => `${name} · ${gateway}`,
      switchTo: (name, gateway) => `Otevřít ${name} na bráně ${gateway}`,
      deleteOn: gateway => ` na bráně ${gateway}`,
      localDevice: 'Toto zařízení (místní backend — nainstaluje Hermes, pokud chybí, jinak otevře novou relaci)',
      installDeviceTitle: 'Nainstalovat Hermes na toto zařízení?',
      installDeviceDesc:
        'Hermes se nainstaluje místně a poté se na tomto počítači otevře nová relace. Nic se nenainstaluje, dokud nepotvrdíte.',
      installDeviceConfirm: 'Nainstalovat místně',
      connectExistingInstead: 'Raději se připojit ke stávajícímu'
    },
    status: {
      unread: count =>
        count === 1
          ? '1 nepřečtená relace'
          : `${count} ${count >= 2 && count <= 4 ? 'nepřečtené relace' : 'nepřečtených relací'}`,
      needsInput: count =>
        count === 1
          ? '1 relace čeká na vaši odpověď'
          : `${count} ${count >= 2 && count <= 4 ? 'relace čekají' : 'relací čeká'} na vaši odpověď`,
      working: count =>
        count === 1 ? '1 relace běží' : `${count} ${count >= 2 && count <= 4 ? 'relace běží' : 'relací běží'}`
    },
    remoteOverride: {
      menuItem: 'Připojit ke vzdálenému hostiteli…',
      badge: host => `Běží na ${host}`,
      runHere: 'Spustit na tomto počítači…',
      sandboxed: 'V sandboxu',
      title: profile => `Připojit profil ${profile} ke vzdálenému hostiteli`,
      description:
        'Relace v tomto profilu budou místo na tomto počítači běžet ve vzdáleném Hermes, na který profil odkazuje.',
      urlLabel: 'Vzdálená adresa',
      urlPlaceholder: 'https://hermes.example.com',
      urlInvalid: 'Zadejte úplnou adresu začínající na http:// nebo https://',
      tokenLabel: 'Přístupový token',
      tokenPlaceholder: 'Vložte token vzdálené relace',
      tokenSavedHint: 'Token je již uložen. Ponechte pole prázdné, chcete-li jej zachovat.',
      plainTextOptIn:
        'Tento počítač nemá bezpečné úložiště klíčů, takže by se token uložil na disk bez šifrování. Přesto jej uložit.',
      collisionWarning: label =>
        `Brána s názvem „${label}“ již v Nastavení existuje. Připojení tohoto profilu je samostatné a existující bránu nezmění.`,
      confirmTitle: 'Připojit tento profil k vzdálenému hostiteli?',
      confirmNote: (profile, host) =>
        `Nové chaty v profilu ${profile} poběží na ${host}. Příkazy se budou spouštět a soubory číst na vzdáleném počítači, nikoli na tomto. Připojujte se pouze k hostiteli, kterému důvěřujete.`,
      confirmBack: 'Zpět',
      connect: 'Připojit',
      connecting: 'Připojuji...',
      disconnect: 'Odstranit vzdálené připojení',
      savedTitle: 'Profil připojen',
      savedMessage: (profile, host) => `${profile} nyní běží na ${host}`,
      removedTitle: 'Vzdálené připojení odstraněno',
      removedMessage: profile => `${profile} nyní běží na tomto počítači`,
      removeFailed: 'Nelze odstranit vzdálené připojení',
      authFailedTitle: 'Vzdálený hostitel odmítl uložený token',
      authFailedMessage: (profile, host) =>
        `${host} odmítl token uložený pro profil ${profile}. Token se mohl na vzdáleném serveru změnit.`,
      updateToken: 'Zadejte nový token…'
    },
    actions: 'Činnosti',
    color: 'Barva...',
    colorFor: 'Barva',
    openInNewWindow: 'Otevřít v novém okně',
    setAsDefault: 'Nastavit jako výchozí',
    defaultProfile: 'Výchozí profil',
    defaultSet: name => `${name} je nyní výchozí`,
    defaultDescription:
      'Používá se při spuštění Hermesu a pro nové chaty. Stávající relace zůstanou ve svých profilech.',
    failedSetDefault: 'Výchozí profil se nepodařilo nastavit',
    setColor: color => `Nastavit barvu ${color}`,
    autoColor: 'Automaticky',
    noProfiles: 'Zatím žádné profily.',
    selectPrompt: 'Vyberte profil pro zobrazení jeho detailů.',
    refresh: 'Obnovit profily',
    refreshing: 'Obnovování profilů…',
    default: 'výchozí',
    skills: count => `${count} ${count === 1 ? 'dovednost' : count >= 2 && count <= 4 ? 'dovednosti' : 'dovedností'}`,
    env: 'env',
    defaultBadge: 'Výchozí',
    rename: 'Přejmenovat',
    renameMenu: 'Přejmenovat...',
    exportMenu: 'Exportovat...',
    editSoul: 'Upravit SOUL.md...',
    copySetup: 'Kopírovat příkaz pro nastavení',
    copying: 'Kopíruji...',
    modelLabel: 'Model',
    skillsLabel: 'Dovednosti',
    notSet: 'Není nastaveno',
    soulDesc: 'Systémový prompt a pokyny pro personu, které jsou součástí tohoto profilu.',
    soulMissing:
      'Pro tento profil zatím neexistuje soubor SOUL.md. Přidejte níže instrukce a uložením jej vytvoříte. Předvolby osobnosti v souboru config.yaml se spravují zvlášť.',
    soulOptional: 'volitelné',
    soulPlaceholder: mode =>
      `Systémový prompt / persona tohoto profilu. Ponechte prázdné, chcete-li zachovat výchozí hodnotu ${mode}.`,
    soulPlaceholderCloned: 'klonovaný',
    soulPlaceholderEmpty: 'prázdný',
    unsavedChanges: 'Neuložené změny',
    loadingSoul: 'Načítám SOUL.md...',
    emptySoul: 'Soubor SOUL.md je prázdný. Začněte psát osobnost…',
    saving: 'Ukládání…',
    saveSoul: 'Uložit SOUL.md',
    deleteTitle: 'Smazat profil?',
    deleteDescPrefix: 'Tímto smažete profil ',
    deleteDescMid: ' a odstraníte jeho adresář ',
    deleteDescSuffix: '. Tuto akci nelze vrátit zpět.',
    deleting: 'Odstraňování…',
    createDesc: 'Profily jsou nezávislá prostředí Hermes s vlastní konfigurací, dovednostmi a souborem SOUL.md.',
    nameLabel: 'Název',
    cloneFrom: 'Klon z',
    cloneFromNone: 'Žádný (prázdný profil)',
    cloneFromDesc: 'Zkopíruje konfiguraci, dovednosti a SOUL.md z vybraného zdrojového profilu.',
    cloneFromDefault: 'Klonovat z výchozího profilu',
    cloneFromDefaultDesc: 'Kopírovat konfiguraci, dovednosti a SOUL.md z výchozího profilu.',
    invalidName: hint => `Neplatné jméno. ${hint}`,
    nameRequired: 'Jméno je vyžadováno.',
    creating: 'Tvořím...',
    createAction: 'Vytvořit profil',
    renameTitle: 'Přejmenovat profil',
    renameDescPrefix: 'Renaming aktualizuje adresář profilu a všechny skripty v obalu ',
    renameDescSuffix: '.',
    displayNameTitle: 'Pojmenujte tohoto agenta.',
    displayNameDesc: 'Nastaví zobrazovaný název používaný v celé aplikaci. Interní ID profilu zůstane „default“.',
    displayNameLabel: 'Zobrazovaný název',
    newNameLabel: 'Nové jméno',
    renaming: 'Přejmenovávání…',
    created: 'Profil vytvořen',
    renamed: 'Profil přejmenován',
    deleted: 'Profil smazán',
    setupCopied: 'Příkaz pro nastavení zkopírován',
    soulSaved: 'Soubor SOUL.md byl uložen',
    failedLoad: 'Nepodařilo se načíst profily',
    failedDelete: 'Nepodařilo se smazat profil.',
    failedCopy: 'Nepodařilo se zkopírovat příkaz nastavení',
    failedLoadSoul: 'Selhalo načtení SOUL.md',
    unfinishedDelete: 'Smazání se nedokončilo',
    failedSaveSoul: 'SOUL.md se nepodařilo uložit',
    failedCreate: 'Selhalo vytvoření profilu',
    failedRename: 'Profil se nepodařilo přejmenovat'
  },
  modelAssignment: {
    saveFailed: 'Hermes tuto změnu modelu neuložil.',
    confirmTitle: 'Upozornění na výběr modelu',
    confirmDetail: 'Potvrďte pouze, pokud přijmete tento kompromis.',
    confirmAction: 'Potvrdit',
    declined: 'Změna modelu byla zrušena, protože jste odmítli upozornění týkající se úrovně data-tréninku.'
  },
  cron: {
    control: {
      stop: 'Zastavit',
      stopping: 'Zastavuji…',
      stopped: 'Běh zrušen',
      finishedFirst: 'Běh skončil dřív, než se mohl zastavit',
      nothingToStop: 'Žádný běh neprobíhá',
      failedStop: 'Běh se nepodařilo zastavit',
      lastCancelled: reason => (reason ? `Poslední běh zrušen: ${reason}` : 'Poslední běh zrušen'),
      catchUpLabel: 'Zmeškané běhy',
      catchUpHint: 'Co dělat s běhy, které se zmeškaly, když Hermes neběžel.',
      catchUpChoices: {
        default: 'Použít výchozí nastavení',
        run: 'Spustit jednou po obnovení',
        skip: 'Přeskočit'
      }
    },
    close: 'Zavřít cron',
    title: 'Naplánované úlohy',
    count: count => `${count} ${count === 1 ? 'úloha' : count >= 2 && count <= 4 ? 'úlohy' : 'úloh'}`,
    search: 'Hledat naplánované úlohy…',
    loading: 'Načítání naplánovaných úloh…',
    states: {
      enabled: 'povoleno',
      scheduled: 'plánované',
      running: 'probíhá',
      paused: 'pozastaveno',
      disabled: 'vypnuto',
      error: 'poslední běh selhal',
      completed: 'dokončen'
    },
    lastRunFailed: 'Poslední běh selhal:',
    editJob: 'Upravit úlohu',
    runAgain: 'Spustit znovu',
    deliveryLabels: {
      local: 'Tato plocha',
      telegram: 'Telegram',
      discord: 'Discord',
      slack: 'Slack',
      email: 'E-mail'
    },
    scheduleLabels: {
      daily: 'Denně',
      weekdays: 'Pondělí až pátek',
      weekly: 'Týdenní',
      monthly: 'Měsíční',
      hourly: 'Každou hodinu',
      'every-15-minutes': 'Každých 15 minut',
      custom: 'Vlastní'
    },
    scheduleHints: {
      daily: 'Každý den v 9:00',
      weekdays: 'Od pondělí do pátku v 9:00',
      weekly: 'Každé pondělí v 9:00',
      monthly: 'První den každého měsíce v 9:00',
      hourly: 'Na začátku každé hodiny',
      'every-15-minutes': 'Každých 15 minut',
      custom: 'Syntaxe Cron nebo přirozený jazyk'
    },
    days: {
      '0': 'Neděle',
      '1': 'pondělí',
      '2': 'Úterý',
      '3': 'Středa',
      '4': 'Čtvrtek',
      '5': 'Pátek',
      '6': 'Sobota',
      '7': 'Neděle'
    },
    dayFallback: value => `den ${value}`,
    everyDayAt: time => `Každý den v ${time}`,
    weekdaysAt: time => `Od pondělí do pátku v ${time}`,
    everyDayOfWeekAt: (day, time) => `Každý týden: ${day} v ${time}`,
    monthlyOnDayAt: (dayOfMonth, time) => `Každý měsíc ${dayOfMonth}. den v ${time}`,
    topOfHour: 'Na začátku každé hodiny',
    everyHourAt: minute => `Každou hodinu v :${minute}`,
    newCron: 'Nová naplánovaná úloha',
    emptyDescNew:
      'Naplánujte spuštění zadání podle výrazu cron. Hermes jej spustí a výsledky doručí na vámi zvolené místo.',
    emptyDescSearch: 'Zkuste širší dotaz.',
    emptyTitleNew: 'Zatím nejsou naplánované žádné úlohy',
    emptyTitleSearch: 'Žádné shody.',
    last: 'Poslední:',
    next: 'Další:',
    overdueSince: 'Po termínu od:',
    noRuns: 'Zatím žádné běhy.',
    queuedRun: 'Spuštění ve frontě',
    manage: 'Správa',
    showRuns: 'Zobrazit spuštění',
    hideRuns: 'Skrýt spuštění',
    runHistory: 'Historie spuštění',
    actionsTitle: 'Akce naplánované úlohy',
    resume: 'Obnovit cron',
    pause: 'Pozastavit naplánovanou úlohu',
    resumeTitle: 'Pokračovat',
    pauseTitle: 'Pozastavit',
    triggerNow: 'Spustit nyní',
    edit: 'Upravit cron',
    deleteTitle: 'Smazat naplánovanou úlohu?',
    deleteDescPrefix: 'Tímto odstraníte ',
    deleteDescSuffix: ' natrvalo. Úloha se okamžitě přestane spouštět.',
    deleting: 'Odstraňování…',
    resumed: 'Spouštění naplánované úlohy obnoveno',
    paused: 'Naplánovaná úloha pozastavena',
    triggered: 'Naplánovaná úloha spuštěna',
    deleted: 'Naplánovaná úloha odstraněna',
    created: 'Naplánovaná úloha vytvořena',
    updated: 'Cron aktualizován',
    failedLoad: 'Naplánované úlohy se nepodařilo načíst',
    failedUpdate: 'Chyba při aktualizaci cronu',
    failedTrigger: 'Selhalo spuštění cronu',
    failedDelete: 'Chyba při smazání cronu',
    failedSave: 'Naplánovanou úlohu se nepodařilo uložit',
    editTitle: 'Upravit naplánovanou úlohu',
    createTitle: 'Nová naplánovaná úloha',
    editDesc: 'Upravte plán, zadání nebo cíl doručení. Změny se projeví při příštím spuštění.',
    createDesc:
      'Naplánujte automatické spouštění zadání. Použijte syntaxi cron nebo anglický výraz, například „every 15 minutes“ (každých 15 minut).',
    nameLabel: 'Název',
    namePlaceholder: 'Ranní porada',
    promptLabel: 'Zadání',
    scriptLabel: 'Skript',
    scriptBadge: 'skript',
    promptPlaceholder: 'Shrň moje nepřečtená vlákna na Slacku a pošli mi e-mailem 5 nejdůležitějších…',
    frequencyLabel: 'Frekvence',
    deliverLabel: 'Doručit',
    deliverNeedsHomeChannel: 'Nejprve nastavte domovský kanál',
    modelLabel: 'Model',
    modelDefault: 'Výchozí (globální model)',
    customScheduleLabel: 'Vlastní plán',
    customPlaceholder: '0 9 * * * nebo ve všední dny v 9:00',
    customHint:
      'Výraz cron nebo anglické fráze jako „every hour“ (každou hodinu) či „weekdays at 9am“ (od pondělí do pátku v 9:00).',
    optional: 'Nepovinné',
    promptRequired: 'Zadání je povinné.',
    promptScheduleRequired: 'Zadání i plán jsou povinné.',
    scheduleRequired: 'Je nutný časový plán.',
    scriptOnlyEditHint: 'Úloha obsahující pouze skript (bez zadání pro AI). ID úlohy:',
    saveChanges: 'Uložit změny',
    createAction: 'Vytvořit cron',
    tabs: { jobs: 'Úlohy', blueprints: 'Plány' },
    blueprints: {
      tab: 'Plány',
      startFrom: 'Začít od',
      custom: 'Vlastní',
      subtitle: 'Automatizace připravené k použití',
      dialogDesc: 'Vyplňte podrobnosti a naplánujte to.',
      scheduleIt: 'Naplánuj to.',
      scheduling: 'Plánování...',
      scheduled: 'Automatizace naplánována',
      loading: 'Načítám plány...',
      failedLoad: 'Plány se nepodařilo načíst',
      emptyTitle: 'Nejsou k dispozici žádné plány',
      emptyDesc: 'Na tomto backendu nejsou k dispozici žádné plány automatizace.'
    }
  },
  artifacts: {
    search: 'Hledat artefakty…',
    refresh: 'Obnovit artefakty',
    refreshing: 'Obnovování artefaktů',
    indexing: 'Indexování artefaktů z nedávných relací',
    tabAll: 'Vše',
    tabImages: 'Obrázky',
    tabFiles: 'Soubory',
    tabLinks: 'Odkazy',
    noArtifactsTitle: 'Nebyly nalezeny žádné artefakty',
    noArtifactsDesc: 'Vytvořené obrázky a soubory se zde objeví po jejich vzniku v relacích.',
    failedLoad: 'Artefakty se nepodařilo načíst',
    openFailed: 'Otevření se nezdařilo',
    itemsImage: 'obrázky',
    itemsLink: 'odkazy',
    itemsFile: 'soubory',
    itemsGeneric: 'položky',
    zero: '0',
    rangeOf: (start, end, total) => `${start}–${end} z ${total}`,
    goToPage: (itemLabel, page) => `Přejít na stránku ${page}: ${itemLabel}`,
    colTitleLink: 'Název odkazu',
    colTitleFile: 'Název',
    colTitleDefault: 'Název',
    colLocationLink: 'URL',
    colLocationFile: 'Cesta',
    colLocationDefault: 'Umístění',
    colSession: 'Relace',
    kindImage: 'obrázek',
    kindFile: 'soubor',
    kindLink: 'odkaz',
    chat: 'Chat',
    copyUrl: 'Kopírovat URL',
    copyPath: 'Kopírovat cestu'
  },
  artifactCard: {
    kind: { code: 'Kód', html: 'Interaktivní stránka', svg: 'Grafika' },
    generating: lines => `Generování… ${lines} řádků`,
    versionBadge: count => `Počet verzí: ${count}`,
    open: 'Otevřít'
  },
  artifactPreview: {
    versionOf: (current, total) => `verze ${current} z ${total}`,
    olderVersion: 'Starší verze',
    newerVersion: 'Novější verze',
    latest: 'Nejnovější',
    copyContent: 'Kopírovat obsah',
    download: 'Stáhnout',
    openInBrowser: 'Otevřít v prohlížeči',
    openInBrowserFailed: 'Otevření v prohlížeči se nezdařilo',
    missingTitle: 'Artefakt není dostupný',
    missingBody: 'Tento artefakt již není v místním registru.'
  },
  sidebar: {
    filter: {
      grouping: 'Seskupení',
      ordering: 'Řazení',
      show: 'Zobrazit',
      filters: 'Filtry',
      status: 'Stav',
      pullRequest: 'Pull request',
      profile: 'Profil',
      project: 'Projekt',
      archived: 'Archivováno',
      source: 'Zdroj',
      hideMessagingChats: 'Skrýt chaty ze zpráv',
      messagingChatsHidden: 'Chaty ze zpráv skryty',
      resetToDefaults: 'Obnovit výchozí nastavení',
      expandAll: 'Rozbalit vše',
      collapseAll: 'Sbalit vše',
      inboxStyle: 'Styl doručené pošty',
      updated: 'Aktualizováno',
      created: 'Vytvořeno',
      tokens: 'Tokeny',
      manual: 'Ruční',
      preview: 'Náhled',
      pr: 'PR',
      needsInput: 'Vyžaduje vstup',
      working: 'Probíhá',
      unread: 'Nepřečtené',
      draft: 'Koncept',
      idle: 'Nečinné',
      open: 'Otevřít',
      merged: 'Sloučeno',
      closed: 'Uzavřeno',
      noPR: 'Bez PR'
    },
    gatewayGroups: {
      grouping: 'Brána a profil',
      rename: 'Přejmenovat skupinu',
      aliasLabel: 'Zobrazovaný název',
      aliasHint: 'Pouze zobrazovaný název; názvy brány a profilu zůstanou beze změny.',
      resetName: 'Obnovit název',
      moveUp: 'Posunout nahoru',
      moveDown: 'Posunout dolů',
      reorder: 'Změnit pořadí skupiny',
      actions: 'Akce skupiny'
    },
    profileRail: 'Lišta profilů',
    nav: {
      'new-session': 'Nová relace',
      capabilities: 'Schopnosti',
      messaging: 'Zprávy',
      artifacts: 'Artefakty',
      cron: 'Naplánované úlohy',
      inbox: 'Doručené'
    },
    searchAria: 'Hledat relace',
    searchPlaceholder: 'Hledat relace…',
    clearSearch: 'Vymazat hledání',
    noMatch: query => `Žádná relace neodpovídá „${query}“.`,
    results: 'Výsledky',
    pinned: 'Připnuté',
    resizePinned: 'Změnit šířku připnutých (dvojklikem obnovíte výchozí)',
    hidePinnedDetails: 'Skrýt profil a bránu',
    showPinnedDetails: 'Zobrazit profil a bránu',
    sessions: 'Relace',
    terminal: 'Terminál',
    files: 'Soubory',
    review: 'Kontrola',
    logs: 'Protokoly',
    cronJobs: 'Naplánované úlohy',
    groupAriaGrouped: 'Zobrazit relace jako jediný seznam',
    groupAriaUngrouped: 'Seskupit relace podle pracovního prostoru',
    showProjects: 'Zobrazit projekty',
    showSessions: 'Zobrazit relace',
    groupTitleGrouped: 'Zrušit seskupení relací',
    groupTitleUngrouped: 'Seskupit podle pracovního prostoru',
    allPinned: 'Všechno je tu připnuté. Odepněte chat, aby se zobrazil mezi nedávnými relacemi.',
    shiftClickHint: 'Připněte chat kliknutím se stisknutou klávesou Shift.',
    noWorkspace: 'Bez pracovního prostoru',
    projectEmpty: 'Zatím žádné relace',
    projectLoadFailed: 'Relace se nepodařilo načíst',
    noSessions: 'Zatím žádné relace',
    storageCorrupt: {
      title: 'Databáze relací je poškozená',
      body: profiles =>
        `Hermes nemůže přečíst celou historii relací profilů ${profiles}. Chaty, které v seznamu chybí, nebyly smazány; soubor, v němž jsou uložené, je poškozený.`,
      action: 'Ukončete Hermes v tomto profilu a potom soubor beze změn prohlédněte nebo obnovte snímek:',
      guide: 'Průvodce obnovením'
    },
    noFilterMatches: 'Žádná relace neodpovídá filtrům',
    projects: {
      showAllSessions: 'Zobrazit všechny relace',
      sectionLabel: 'Projekty',
      home: 'Domů',
      autoDiscovered: 'Automaticky rozpoznáno',
      newButton: 'Nový projekt',
      createTitle: 'Nový projekt',
      createDesc: 'Pojmenujte pracovní prostor a přidejte jednu nebo více složek.',
      renameTitle: 'Přejmenovat projekt',
      addFolderTitle: 'Přidat složku',
      namePlaceholder: 'např. Skunkworks',
      foldersLabel: 'Složky',
      ideaLabel: 'Nápad',
      ideaPlaceholder: 'O čem je tento projekt? (uloží se do IDEA.md)',
      ideaGenerate: 'Generovat nápad',
      ideaGenerating: 'Generuji...',
      ideaShuffle: 'Zamíchat šablony',
      noFolders: 'Zatím žádné složky.',
      addFolder: 'Přidat složku',
      primaryBadge: 'primární',
      removeFolder: 'Odebrat',
      create: 'Vytvořit',
      menu: 'Činnosti',
      menuRename: 'Přejmenovat...',
      menuAppearance: 'Vzhled',
      noColor: 'Žádná barva',
      defaultIcon: 'Výchozí ikona',
      menuAddFolder: 'Přidat složku',
      menuSetActive: 'Nastavit aktivní',
      menuClearActive: 'Zrušit aktivní',
      menuDelete: 'Odstranit',
      moveToProject: 'Přesunout do projektu',
      movedTo: name => `přesunuto do ${name}`,
      moveFailed: 'Nelze přesunout relaci',
      moveNoFolder: 'Tento projekt nemá složku, do které by bylo možné relaci přesunout.',
      moveBusy: 'Zastavte běžící tah a pak konverzaci přesuňte',
      moveNoProjects: 'Žádné jiné projekty',
      reveal: 'Zobrazit ve složce',
      copyPath: 'Kopírovat cestu',
      removeFromSidebar: 'Skrýt od postranní lišty',
      createdInPreviousContext:
        'Projekt byl vytvořen v předchozím připojení nebo profilu. Přepněte se zpět, abyste jej našli; soubor IDEA.md nebyl zapsán.',
      hiddenFromSidebar: 'Skryto v postranním panelu',
      undoHide: 'Vrátit',
      createFailed: 'Nelze vytvořit projekt',
      staleBackend:
        'Aktualizujte backend Hermes, abyste mohli vytvářet projekty — váš backend je starší než tato desktopová aplikace (Nastavení → Aktualizace → Backend).',
      deleteConfirm:
        'Tím se odstraní uložený projekt z Hermes. Soubory, git repos a pracovní stromy zůstávají nedotčeny.',
      startWork: 'Nový pracovní strom',
      newWorktreeTitle: 'Nový pracovní strom',
      newWorktreeDesc: 'Pojmenuj větev pro tento pracovní strom.',
      branchPlaceholder: 'např. my-feature',
      branchOff: () => ({ after: '', before: 'Odvětvit z ' }),
      baseBranchPlaceholder: 'Hledat větve...',
      baseBranchNone: 'Žádné větve nenalezeny',
      startWorkFailed: 'Nelze vytvořit pracovní strom',
      worktreeStaleBackend:
        'Aktualizujte backend Hermes, abyste mohli přes toto vzdálené připojení vytvářet pracovní stromy. Současný backend ještě rozhraní Git worktree nepodporuje.',
      lowDiskTitle: 'Na nový pracovní strom není dost místa na disku',
      lowDiskBody: (free, need) =>
        `Nový worktree potřebuje na tomto disku ${need} volného místa a zbývá jen ${free}. Uvolněte místo příkazem \`hermes worktree prune --emergency\`, nebo nastavte \`worktree_min_free_gb: 0\` v config.yaml, abyste tuto kontrolu vypnuli.`,
      lowDiskFree: 'Volné',
      lowDiskNeeded: 'Potřebné',
      lowDiskRepo: 'Repozitář',
      lowDiskCreateAnyway: 'Přesto vytvořit',
      lowDiskCreating: 'Vytváří se…',
      worktreeProjectLabel: 'Projekt',
      worktreeProjectPlaceholder: 'Hledat projekty...',
      worktreeProjectNone: 'Žádné projekty se složkou',
      convertBranch: 'Převést větev...',
      convertBranchTitle: 'Převést větev',
      convertBranchDesc: 'Otevřít již checkoutované větve nebo vytvořit worktree pro volnou větev.',
      convertBranchPlaceholder: 'Hledat větve...',
      convertBranchInstead: 'Převést existující větev',
      branchOpenExisting: 'otevřeno',
      branchSwitchHome: 'přepnout domů',
      branchCreateWorktree: 'nový pracovní strom',
      branchTrackRemote: 'Sledovat vzdálenou větev',
      branchesLoading: 'Načítám větve...',
      noBranches: 'Žádné větve nenalezeny',
      removeWorktree: 'Odstranit pracovní strom',
      removeWorktreeFailed: 'Nelze odstranit pracovní strom (neuzavřené změny?)',
      removeWorktreeConfirm:
        'Odstranit pracovní strom z Gitu včetně jeho složky (větev zůstane), nebo jen skrýt jeho řádek v postranním panelu a ponechat jej na disku.',
      removeWorktreeDirty:
        'Tento worktree obsahuje necommitované změny. Vynutit odstranění (zahodí tyto změny), nebo jen skrýt řádek a ponechat worktree na disku.',
      forceRemove: 'Vynutit odstranění',
      enter: label => `Otevřít ${label}`,
      reorder: label => `Změnit pořadí ${label}`,
      toggle: (label, open) => `${open ? 'Zobrazit' : 'Skrýt'} relace: ${label}`,
      showAllCount: count => `Zobrazit všechny relace (${count})`,
      back: 'Všechny projekty',
      shareAgents: 'Sdílet s agenty…',
      shareAgentsTitle: name => `Sdílet „${name}“`,
      shareAgentsHint: 'Vyberte, kteří agenti zde tento projekt uvidí.',
      shareAgentsRequired: 'Nechte připojeného aspoň jednoho agenta.',
      shareAgentsSave: 'Uložit',
      sharedWith: agents => `Sdíleno s ${agents}`,
      deleteSharedTitle: name => `Smazat „${name}“?`,
      deleteSharedBody:
        'Tento projekt je sdílený s více než jedním agentem. Odeberte ho jen tomuto agentovi, nebo ho smažte pro všechny agenty.',
      removeFromAgent: agent => `Odebrat z ${agent}`,
      deleteForAllAgents: 'Smazat pro všechny agenty',
      createShareAgents: 'Sdílet s agenty',
      createShareHint: 'Nepovinné – zaškrtnutí agenti tento projekt také uvidí.'
    },
    newSessionIn: label => `Nová relace v ${label}`,
    showMoreIn: (count, label) => `Zobrazit další relace (${count}) v ${label}`,
    loading: 'Načítání…',
    loadMore: 'Načíst další',
    loadOlder: 'Načíst starší',
    loadCount: step => `Načíst ${step} více`,
    messageCount: count => `${count} ${count === 1 ? 'zpráva' : count >= 2 && count <= 4 ? 'zprávy' : 'zpráv'}`,
    toolCallCount: count => `${count} ${count === 1 ? 'volání nástroje' : 'volání nástrojů'}`,
    row: {
      pin: 'Připnout',
      unpin: 'Odepnout',
      markUnread: 'Označit jako nepřečtené',
      markRead: 'Označit jako přečtené',
      unreadFailed: 'Nelze aktualizovat nepřečtený stav',
      copyId: 'Kopírovat ID',
      export: 'Exportovat',
      branchFrom: 'Odvětvit',
      branchTag: branch => `větev ${branch}`,
      rename: 'Přejmenovat…',
      archive: 'Archivovat',
      unarchive: 'Zrušit archivaci',
      newWindow: 'Nové okno',
      openInTerminal: 'Otevřít v terminálu',
      hideTabBar: 'Skrýt panel karet',
      openInNewTab: 'Otevřít v nové kartě',
      openInSplit: 'Otevřít v rozděleném zobrazení',
      alreadyOpen: 'Již otevřeno',
      openInNewTabAlreadyOpen: 'Otevřít na nové kartě, nedostupné, již otevřeno',
      copyIdFailed: 'Nelze zkopírovat ID relace',
      sessionActions: 'Akce relace',
      sessionRunning: 'Relace je spuštěna',
      needsInput: 'Potřebuje váš vstup',
      waitingForAnswer: 'Čekám na odpověď',
      finishedUnread: 'Dokončeno — nepřečteno',
      backgroundRunning: 'Úloha běží na pozadí',
      draftSession: 'Koncept — zatím nebylo nic odesláno',
      statusWorking: 'Pracuje',
      statusNeedsYou: 'Čeká na vás',
      statusNeedsInput: 'Čeká na vstup',
      statusDelegatingSimple: count => `${count} běží`,
      statusDelegatingAdvanced: count =>
        `${count} ${count === 1 ? 'subagent' : count >= 2 && count <= 4 ? 'subagenti' : 'subagentů'}`,
      popoverWorkingSimple: count =>
        `Píše odpověď · běží ${count} ${count === 1 ? 'úloha' : count >= 2 && count <= 4 ? 'úlohy' : 'úloh'}`,
      popoverWorkingAdvanced: count =>
        `Píše odpověď · běží ${count} ${count === 1 ? 'subagent' : count >= 2 && count <= 4 ? 'subagenti' : 'subagentů'}`,
      popoverDelegatingSimple: count =>
        `Dokončování · ${count >= 2 && count <= 4 ? 'zbývají' : 'zbývá'} ${count} ${count === 1 ? 'úloha' : count >= 2 && count <= 4 ? 'úlohy' : 'úloh'}`,
      popoverDelegatingAdvanced: count =>
        `${count} ${count === 1 ? 'subagent' : count >= 2 && count <= 4 ? 'subagenti' : 'subagentů'} běží`,
      taskStatusRunning: 'Běží',
      taskStatusDone: 'Hotovo',
      srDelegatingSimple: count =>
        `Odpověď je připravena, stále běží ${count} ${count === 1 ? 'úloha' : count >= 2 && count <= 4 ? 'úlohy' : 'úloh'}`,
      srDelegatingAdvanced: count =>
        `Odpověď je připravena, stále běží ${count} ${count === 1 ? 'subagent' : count >= 2 && count <= 4 ? 'subagenti' : 'subagentů'}`,
      srAllTasksDoneSimple: 'všechny úkoly hotovy',
      srAllTasksDoneAdvanced: 'všichni subagenti hotovi',
      rollupNeedsYou: count => `${count} ${count === 1 ? 'čeká' : count >= 2 && count <= 4 ? 'čekají' : 'čeká'} na vás`,
      rollupWorking: count => `${count} ${count === 1 ? 'pracuje' : count >= 2 && count <= 4 ? 'pracují' : 'pracuje'}`,
      rollupRunning: count => `${count} běží`,
      handoffOrigin: platform => `Odevzdáno ${platform}`,
      ownedByProfile: profile => `Profil: ${profile}`,
      renamed: 'Přejmenováno',
      renameFailed: 'Přejmenovat selhalo',
      renameTitle: 'Přejmenovat relaci',
      renameDesc: 'Ponecháním prázdného pole název odstraníte.',
      untitledPlaceholder: 'Relace bez názvu',
      deleteTitle: 'Odstranit relaci?',
      deleteDesc: title => `Relace „${title}“ bude trvale odstraněna. Tuto akci nelze vrátit.`,
      deleting: 'Odstraňování…',
      deleted: 'Relace odstraněna',
      untitledChat: id => `Chat ${id}`,
      messageCount: count => `${count} ${count === 1 ? 'zpráva' : count >= 2 && count <= 4 ? 'zprávy' : 'zpráv'}`,
      todoProgress: 'Splněny úkoly',
      ageNow: 'Teď',
      ageDay: 'd',
      ageHour: 'h',
      ageMin: 'm',
      pinFailed: 'Relaci se nepodařilo připnout',
      unpinFailed: 'Relaci se nepodařilo odepnout'
    },
    dateDivider: {
      today: 'Dnes',
      yesterday: 'Včera',
      thisWeek: 'Tento týden',
      lastWeek: 'Minulý týden',
      thisMonth: 'Tento měsíc'
    },
    statusDivider: { working: 'Probíhá', done: 'Hotovo' },
    markAllRead: 'Označit vše jako přečtené'
  },
  composer: {
    message: 'Zpráva',
    switchingProfile: profile => `Přepínání na ${profile}…`,
    switchingProfileSlow: 'Stále se připojuji. Zprávy odeslané teď počkají a odejdou tomuto agentovi.',
    switchProfileFailed: profile => `Nepodařilo se přepnout na ${profile}`,
    willSendTo: profile => `Odešle se do ${profile}`,
    placeholderStarting: 'Spouštění Hermes…',
    placeholderReconnecting: 'Opětovné připojování k Hermes…',
    placeholderFollowUp: 'Odeslat doplňující zprávu',
    useSuggestion: 'Použít návrh',
    browseAllSessions: 'Procházet všechny relace…',
    newSessionPlaceholders: [
      'Co budeme stavět?',
      'Zadejte Hermesovi úlohu',
      'Co máte na mysli?',
      'Popište, co potřebujete',
      'Do čeho se pustíme?',
      'Zeptejte se na cokoli',
      'Začněte cílem'
    ],
    followUpPlaceholders: [
      'Napište doplnění',
      'Doplňte kontext',
      'Upřesněte zadání',
      'Co dál?',
      'Pokračujte',
      'Posuňte to dál',
      'Upravte nebo pokračujte'
    ],
    startVoice: 'Zahájit hlasovou konverzaci',
    openDirective: 'Otevřít',
    queueMessage: 'Zařadit zprávu do fronty',
    steer: 'Upravit právě probíhající úlohu',
    redirect: 'Přesměrovat aktuální běh',
    stop: 'Zastavit',
    send: 'Odeslat',
    speaking: 'Mluví',
    transcribing: 'Přepisování',
    thinking: 'Přemýšlení',
    muted: 'Ztlumeno',
    listening: 'Poslech',
    muteMic: 'Ztlumit mikrofon',
    unmuteMic: 'Zapnout mikrofon',
    stopListening: 'Ukončit poslech a odeslat',
    stopShort: 'Zastavit',
    endConversation: 'Ukončit hlasovou konverzaci',
    endShort: 'Ukončit',
    stopDictation: 'Ukončit diktování',
    transcribingDictation: 'Přepis diktátu',
    voiceControls: 'Hlas',
    sessionControls: 'Ovládání relace',
    voiceEngine: 'Engine hlasového chatu',
    voiceEngineChained: 'Převod řeči na text + hlas Hermesu',
    voiceEngineLive: 'GPT-Live (plně duplexní, deleguje Hermesu)',
    voiceEngineLiveNeedsKey: 'GPT-Live: přihlaste se k Nous nebo ChatGPT, nebo přidejte API klíč OpenAI',
    voiceEngineGeminiLive: 'Gemini Live (plně duplexní, deleguje Hermesu)',
    voiceEngineGeminiLiveNeedsKey: 'Gemini Live: přidejte API klíč Gemini',
    voiceEngineNotInNous:
      'GPT-Live běží na vašem účtu Nous (placený přístup), vašem přihlášení k ChatGPT nebo klíči OpenAI; ostatní živé hlasy běží na vašem vlastním účtu xAI, Google nebo ElevenLabs. Převod řeči na text + hlas Hermesu funguje i s Nous.',
    voiceAccessDescription:
      'Živé hlasy běží na vašem přihlášení k předplatnému, vašem vlastním API klíči, nebo (GPT-Live) na vašem účtu Nous. V režimu Auto jde nejdřív vaše přihlášení, potom váš API klíč a nakonec kredity Nous; každá možnost se použije, když ta předchozí nemůže hovor přijmout.',
    voiceAccessUse: engine => `${engine} běží na`,
    voiceAccessAuto: 'Nejdřív předplatné, potom API klíč',
    voiceAccessAutoNous: 'Nejdřív předplatné, potom API klíč, potom Nous',
    voiceAccessSubscriptionOnly: 'Pouze předplatné',
    voiceAccessApiKeyOnly: vendor => `Pouze API klíč ${vendor}`,
    voiceAccessNousOnly: 'Pouze Nous kredity',
    voiceAccessSignedIn: account => `Přihlášení ${account}: připojeno`,
    voiceAccessNotSignedIn: account => `Přihlášení ${account}: nepřipojeno`,
    voiceAccessNoSubscription: (engine, vendor) =>
      `${engine} nemá možnost přihlášení: běží na vašem API klíči ${vendor}.`,
    voiceAccessKeyAdded: vendor => `${vendor} API klíč: přidán`,
    voiceAccessKeyMissing: vendor => `${vendor} API klíč: nepřidán`,
    voiceAccessNous: held =>
      held ? 'Kredity Nous: k dispozici (placený účet Nous)' : 'Kredity Nous: nedostupné (vyžaduje placený účet Nous)',
    voiceAccessNousRefresh: 'Nous kredity: vaše přihlášení k Nous se obnoví při startu volání',
    voiceAccessAddKey: 'Přidat API klíč',
    voiceAccessNextSubscription: account => `Příští volání: váš tarif ${account}`,
    voiceAccessNextChain: steps =>
      `Příští volání: ${steps}, každý se použije, když ten předchozí nemůže hovor přijmout`,
    voiceAccessThen: (before, after) => `${before}, pak ${after}`,
    voiceAccessStepPlan: account => `váš tarif ${account}`,
    voiceAccessStepApiKey: vendor => `váš API klíč ${vendor}`,
    voiceAccessStepNous: 'vaše Nous kredity',
    voiceAccessNextApiKey: vendor => `Příští volání: váš API klíč ${vendor} (účtováno po minutách)`,
    voiceAccessNextNous: 'Příští volání: vaše Nous kredity (účtováno po sekundách)',
    voiceAccessNextNone: 'Příští volání: zatím není k dispozici.',
    voiceAccessNextPinned:
      'Příští volání: s touto volbou není k dispozici. Přihlaste se, nebo vyberte jinou možnost výše.',
    voiceEngineChangeFailed: 'Engine hlasového chatu se nepodařilo změnit',
    voiceEngineChainedShort: 'převod řeči na text',
    voiceEngineLiveShort: 'GPT-Live',
    voiceEngineGeminiLiveShort: 'Gemini Live',
    voiceEngineAuto: 'Auto (nejlepší živý hlas s klíčem)',
    voiceEngineAutoPicked: name => `Auto — ${name}`,
    voiceEngineGrokLive: 'Grok Voice (plně duplexní, deleguje Hermesu)',
    voiceEngineGrokLiveNeedsKey: 'Grok Voice: přihlaste se, nebo přidejte API klíč xAI',
    voiceEngineElevenLabsLive: 'ElevenLabs Realtime (plně duplexní, deleguje Hermesu)',
    voiceEngineElevenLabsLiveNeedsKey: 'ElevenLabs Realtime: přidejte API klíč ElevenLabs',
    voiceEngineElevenLabsLiveShort: 'ElevenLabs',
    voiceEngineGrokLiveShort: 'Grok Voice',
    voiceEngineSignIn: account => `Přihlásit se pomocí ${account}`,
    voiceDictation: 'Hlasové diktování',
    speakReplies: 'Předčítat odpovědi',
    stopSpeakingReplies: 'Ukončit předčítání odpovědí',
    wakeWord: phrase => `Aktivační slovo „${phrase}“`,
    wakeWordLabel: 'Aktivační slovo',
    wakeWordHint: phrase => `Pro spuštění řekněte „${phrase}“`,
    wakeWordUnspellable: phrases => `Model aktivačního slova nerozpozná ${phrases}; zvolte frázi z běžných písmen`,
    wakeWordPhraseTaken: (phrase, agent, winner) => `Fráze „${phrase}“ je nastavena i pro ${agent}; otevírá ${winner}`,
    wakeWordNotSaved: reason => `Aktivační slovo je zatím zapnuté, ale nepodařilo se ho uložit: ${reason}`,
    wakeWordListening: phrase => `Poslech aktivační fráze „${phrase}“`,
    wakeWordOff: phrase => `Aktivační slovo „${phrase}“ — vypnuto`,
    wakeWordPausedVoice: phrase => `Aktivační fráze: „${phrase}“ — pozastaveno během hlasového chatu`,
    lookupLoading: 'Vyhledávání…',
    lookupNoMatches: 'Žádné výsledky.',
    lookupTry: 'Zkus to.',
    lookupOr: 'nebo',
    commonCommands: 'Běžné příkazy',
    hotkeys: 'Hotkey',
    helpFooter: 'otevře celý panel · nápovědu zavřete klávesou Backspace',
    commandDescs: {
      '/help': 'Zobrazit lomítkové příkazy desktopu',
      '/clear': 'Zahájit novou relaci',
      '/resume': 'Obnovit uloženou relaci',
      '/details': 'Nastavit úroveň podrobností přepisu',
      '/copy': 'Zkopírovat výběr nebo poslední zprávu asistenta',
      '/quit': 'Ukončit Hermes',
      '/start': 'Potvrdit spouštěcí signál platformy bez odpovědi',
      '/new': 'Zahájit nový desktopový chat',
      '/topic': 'Zapnout nebo zkontrolovat tematické relace soukromých zpráv Telegramu',
      '/save': 'Uložit aktuální přepis do JSON',
      '/retry': 'Zopakovat poslední zprávu (znovu ji odeslat agentovi)',
      '/prompt': 'Sestavit další prompt v $EDITOR (Markdown) a odeslat jej',
      '/undo': 'Vrátit N tahů uživatele a zadat prompt znovu (výchozí 1)',
      '/title': 'Přejmenovat aktuální relaci',
      '/handoff': 'Předat relaci na platformu zpráv',
      '/branch': 'Rozvětvit poslední zprávu do nového chatu',
      '/worktree': 'Zobrazit, vypsat, vytvořit nebo vyčistit izolované pracovní stromy Gitu',
      '/compress': 'Komprimovat kontext této konverzace',
      '/rollback': 'Vypsat nebo obnovit kontrolní body souborů (ruční úpravy zůstanou; --all je přepíše)',
      '/export': 'Exportovat profil (konfiguraci, dovednosti a motiv) do sdíleného archivu',
      '/import': 'Importovat sdílený archiv jako nový profil',
      '/stop': 'Zastavit aktivní tah a procesy na pozadí',
      '/pause': 'Globálně pozastavit novou práci (nouzové zastavení); /pause off ji obnoví',
      '/bg': 'Spustit prompt v samostatné relaci na pozadí',
      '/btw': 'Položit doplňující otázku bez přerušení konverzace',
      '/agents': 'Zobrazit aktivní agenty a běžící úlohy',
      '/journey': 'Otevřít graf paměti — dovednosti a vzpomínky v čase',
      '/queue': 'Zařadit prompt pro další tah nebo spravovat frontu promptů',
      '/steer': 'Vložit zprávu po příštím volání nástroje bez přerušení',
      '/goal': 'Nastavit trvalý cíl, na němž Hermes pracuje napříč tahy',
      '/refine': 'Zkontrolovat konverzaci a uložit poznatky do paměti či dovedností',
      '/review': 'Spustit nezávislého dílčího agenta ke kontrole právě probírané práce',
      '/loop': 'Opakovaně spouštět prompt v nastaveném intervalu této relace',
      '/plan': 'Zapsat implementační plán do .hermes/plans/ bez jeho provedení',
      '/moa': 'Spustit prompt přes výchozí předvolbu Směsi agentů a poté obnovit model',
      '/status': 'Zobrazit stav aktuální relace',
      '/context':
        'Zobrazit podrobný přehled kontextového okna včetně měřiče využití, rozpisu kategorií, statistik komprese a propustnosti',
      '/whoami': 'Zobrazit přístup k lomítkovým příkazům (správce / uživatel)',
      '/profile': 'Přepnout aktivní profil Hermesu',
      '/personality': 'Nastavit předvolenou osobnost',
      '/timestamps': 'Přepnout časové značky [HH:MM] u zpráv a /history',
      '/diff': 'Zobrazit změny Gitu v pracovním adresáři',
      '/yolo': 'Přepnout YOLO — automatické schvalování nebezpečných příkazů',
      '/approvals': 'Zobrazit nebo nastavit trvalý režim schvalování nebezpečných příkazů',
      '/reasoning': 'Úroveň či zobrazení uvažování [<level> [--global]|show|hide|full|clamp]',
      '/skin': 'Přepnout motiv desktopu nebo přejít na další',
      '/wake': 'Ovládat posluchač aktivačního slova [on|off|status]',
      '/tools': 'Spravovat nástroje: /tools [list|disable|enable] [název…]',
      '/memory': 'Zkontrolovat čekající zápisy do paměti nebo přepnout schvalování',
      '/bundles': 'Vypsat balíčky dovedností (aliasy /<name> pro více dovedností)',
      '/pet': 'Zobrazit, skrýt nebo adoptovat maskota Petdex (/pet, /pet list, /pet boba)',
      '/hatch': 'Vygenerovat nového mazlíčka',
      '/learn': 'Naučit se opakovaně použitelnou dovednost z popisu, adresáře, URL, chatu či poznámek',
      '/init': 'Vygenerovat nebo aktualizovat projektové pokyny AGENTS.md z kontroly repozitáře',
      '/suggestions': 'Prohlédnout navržené automatizace',
      '/blueprint': 'Nastavit automatizaci ze šablony plánu',
      '/browser': 'Spravovat prohlížeč agenta [connect|disconnect|status|use]',
      '/palette': 'Otevřít paletu příkazů s přibližným hledáním (také Ctrl+P)',
      '/usage': 'Zobrazit využití tokenů a limity; reset uplatní uložený reset limitu Codexu',
      '/platform': 'Pozastavit, obnovit nebo vypsat selhávající platformu brány',
      '/version': 'Zobrazit verzi Hermes Agent',
      '/debug':
        'Diagnostický souhrn (verze, názvy nastavení a počty chyb, bez textu protokolů). Zobrazí informace o soukromí. Příkaz /debug upload vytvoří odkazy ke sdílení.',
      '/model': 'Přepnout model této relace'
    },
    hotkeyDescs: {
      'composer.mention': 'Odkazovat na soubory, složky, URL a Git',
      'composer.slash': 'slash příkazová paleta',
      'composer.help': 'Tuto rychlou nápovědu zavřete klávesou Delete',
      'composer.sendNewline': 'odeslat · Shift+Enter pro nový řádek',
      'composer.sendQueued': 'odeslat další tah ve frontě',
      'keybinds.openPanel': 'všechny klávesové zkratky',
      'composer.cancel': 'zavřít místní nabídku · zrušit běh',
      'composer.history': 'Procházet nabídku / historii'
    },
    attachUrlTitle: 'Připojit URL',
    attachUrlDesc: 'Hermes načte stránku a zahrne ji jako kontext pro tento tah.',
    urlPlaceholder: 'https://example.com/post',
    urlHintPre: 'Zahrňte celý URL, např. ',
    attach: 'Připojit',
    queued: count => `Ve frontě: ${count}`,
    queuedPaused: count => `Ve frontě: ${count} — pozastaveno`,
    queuedOffline: count => `${count} ve frontě – čeká se na obnovení připojení`,
    queueUnconfirmedNote: 'Požadavek už možná proběhl. Než ho odešlete znovu, zkontrolujte chat.',
    queueNotSentNote: 'Zprávu se nepodařilo odeslat. Pošlete ji znovu.',
    queuedAutomatic: count => `Automaticky: ${count}`,
    queueAutomaticNote: 'Automatické, ne od vás',
    attachmentOnly: 'Tah obsahující pouze přílohu',
    emptyTurn: 'Prázdný tah',
    hiddenQueued: 'Poznámka k nastavení',
    attachments: count => `${count} ${count === 1 ? 'příloha' : count >= 2 && count <= 4 ? 'přílohy' : 'příloh'}`,
    editingInComposer: 'Úprava v editoru zprávy',
    editingQueuedInComposer: 'Úprava tahu zařazeného ve frontě v editoru zprávy',
    restoredDraftNotice: 'Vaše neodeslaná zpráva byla obnovena',
    restoredDraftUndo: 'Vrátit zpět',
    queueEdit: 'Upravit',
    queueExpand: 'Rozbalit',
    queueCollapse: 'Sbalit',
    queueSendNext: 'Další',
    queueSteer: 'Ovlivnit — ihned změnit probíhající tah',
    queueSend: 'Odeslat',
    queueDelete: 'Odstranit',
    queueLostNote: 'Tah ztracen při restartu',
    workerChecking: 'Kontroluji předchozí běh',
    workerPaused: 'Chat pozastaven. Předchozí běh může stále běžet.',
    workerStillPaused: 'Stále pozastaveno. Předchozí běh může stále běžet.',
    workerCheckAgain: 'Zkontrolovat znovu',
    workerInspect: 'Prohlédnout průběh',
    workerLeavePaused: 'Nechat pozastavené',
    workerCheckFailed: 'Předchozí běh se nepodařilo zkontrolovat. Tento chat je stále pozastavený.',
    workerNoProgress: 'Zatím není uložený žádný průběh.',
    workerReadFailed: 'Uložený průběh se nepodařilo přečíst.',
    restoreImageDraft: 'Obnovit koncept s obrázkem',
    queueCancelFailed: 'Zařazený tah se nepodařilo odebrat',
    steerAnsweredTitle: 'Oprava dorazila k agentovi',
    steerAnsweredBody:
      'Spojení se přerušilo, ale Hermes ukazuje, že agent vaši opravu přijal a před koncem tahu na ni odpověděl. Znovu se neodesílá — zkontrolujte odpověď, zda se projevila.',
    steerUnansweredTitle: 'Oprava odeslána, bez odpovědi',
    steerUnansweredBody:
      'Vaše oprava byla odeslána, ale tah skončil dřív, než na ni agent odpověděl. Znovu se neodesílá — než ji zopakujete, zkontrolujte, zda se projevila.',
    steerUnknownTitle: 'Opravu se nepodařilo potvrdit',
    steerUnknownBody:
      'Spojení se přerušilo dřív, než Hermes vaši opravu potvrdil, a její doručení nelze ověřit. Znovu se neodesílá — než ji zopakujete, zkontrolujte chat.',
    steerRanSeparatelyTitle: 'Odesláno jako samostatná zpráva',
    steerRanSeparatelyBody:
      'Spojení se přerušilo dřív, než Hermes vložil vaši opravu do běžícího tahu, takže ji fronta spustila jako samostatný tah. Byla doručena a znovu se neodesílá — její odpověď je v chatu.',
    steerRanSeparatelyFailedTitle: 'Odesláno jako samostatná zpráva, ale selhalo',
    steerRanSeparatelyFailedBody:
      'Spojení se přerušilo dřív, než Hermes vložil vaši opravu do běžícího tahu, takže ji fronta spustila jako samostatný tah a ten skončil chybou. Byla doručena a znovu se neodesílá — chybu najdete v chatu.',
    queueLostDiscard: 'Zahodit',
    queueLostDiscardTip:
      'Brána se restartovala uprostřed tahu a tento tah nemůže dokončit. Zahoďte ho, aby se spustily tahy ve frontě za ním.',
    queueResume: 'Pokračovat',
    queueResumeTip: 'Pozastaveno tlačítkem Zastavit — pokračujte odesláním tahů ve frontě',
    queueStuckTitle: 'Zpráva ve frontě nebyla odeslána',
    queueStuckBody: 'Odesílání tahu ve frontě opakovaně selhává. Tah zůstává ve frontě; zkuste jej odeslat znovu.',
    queueDroppedTitle: 'Zadání ve frontě bylo zahozeno',
    queueDroppedBody:
      'Tato položka fronty na pozadí byla zahozena, protože její relaci nešlo po opakovaných pokusech obnovit. Ostatní položky ve frontě zůstaly nedotčeny.',
    imageAttachmentLimit: limit =>
      `Limit obrázků na zprávu: ${limit}. Odeberte přebytečné obrázky a odešlete zprávu znovu.`,
    terminalSelectionMissingTitle: 'Výběr terminálu není k dispozici',
    terminalSelectionMissingBody:
      'Před odesláním znovu vyberte řádky terminálu (Ctrl/Cmd+L) — tento štítek nemá původní text.',
    queuedTerminalSelectionExpiredBody:
      'Tento zařazený výběr terminálu již není k dispozici. Znovu vyberte řádky (Ctrl/Cmd+L) a zprávu znovu zařaďte do fronty.',
    previewUnavailable: 'Náhled nedostupný',
    previewLabel: label => `Náhled ${label}`,
    couldNotPreview: label => `Náhled ${label} se nepodařilo zobrazit`,
    removeAttachment: label => `Odstranit ${label}`,
    dictating: 'Diktace',
    preparingAudio: 'Příprava zvuku',
    speakingResponse: 'Přehrávání hlasové odpovědi',
    readingAloud: 'Čtení nahlas',
    themeSuggestions: 'Návrhy motivů Desktopu',
    noMatchingThemes: 'Žádná odpovídající témata.',
    themeTryPre: 'Vyzkoušejte ',
    themeTryPost: '.',
    attachLabel: 'Připojit',
    files: 'Soubory...',
    folder: 'Složka...',
    images: 'Obrázky...',
    pasteImage: 'Vložit obrázek',
    url: 'URL…',
    promptSnippets: 'Úryvky promptů…',
    tipPre: 'Tip: napište ',
    tipPost: ' pro vložení odkazu na soubory přímo do zprávy.',
    snippetsTitle: 'Šablony promptů',
    snippetsDesc: 'Výběrem návrhu jej vložíte do editoru zprávy.',
    dropFiles: 'Přetažením sem přiložte soubory',
    dropSession: 'Přetažením sem propojte tento chat',
    messageHermes: 'Napsat zprávu Hermesovi',
    portalPlaceholders: [
      agent => `Zeptejte se agenta ${agent} na cokoli`,
      agent => `Zadejte úkol agentovi ${agent}`,
      agent => `Automatizujte něco s agentem ${agent}`
    ],
    talkToHermes: 'Hovořit s Hermesem',
    dictate: 'Diktovat',
    turnOffDictation: 'Vypnout diktování',
    cancelDictation: 'Zrušit diktování',
    stopAndSend: 'Zastavit a odeslat zprávu',
    dictationStarted: 'Diktování spuštěno',
    dictationAdded: 'Diktování bylo přidáno do vaší zprávy',
    dictationCanceled: 'Diktování zrušeno',
    hermesWorking: 'Hermes právě běží',
    stopAnnouncement: 'Zastaveno',
    hermesListening: agent => `${agent} poslouchá…`,
    hermesTalking: agent => `${agent} mluví…`,
    announceListening: agent => `${agent} poslouchá`,
    announceTalking: agent => `${agent} mluví`,
    micMuted: 'Váš mikrofon je ztlumený',
    voiceConversationEnded: 'Hlasová konverzace skončila',
    fileAdded: name => `${name} přidáno`,
    voiceOptions: 'Možnosti hlasu',
    voiceSettings: 'Nastavení hlasu',
    addFilesOrLinks: 'Přidat soubory nebo odkazy',
    filesAndPhotos: 'Soubory a obrázky',
    link: 'Odkaz',
    attachTipSimple: paste => `Přetáhněte soubory nebo vložte (${paste})`,
    attachTipAdvanced: '@ pro soubory, / pro příkazy',
    moreOptions: 'Další možnosti',
    changeModel: 'Změnit model',
    queuedForRun: 'Ve frontě · odešle se po dokončení tohoto běhu',
    snippets: {
      codeReview: {
        label: 'Kontrola kódu',
        description:
          'Zkontrolujte aktuální změny, zda neobsahují regrese, opomenuté okrajové případy nebo chybějící testy.',
        text: 'Zkontrolujte prosím, zda se v tom nevyskytují chyby či regrese a zda nechybí testy.'
      },
      implementationPlan: {
        label: 'Prováděcí plán',
        description: 'Než začnete upravovat kód, načrtněte postup, aby diff zůstal úzce zaměřený.',
        text: 'Před změnou kódu udělejte stručný prováděcí plán.'
      },
      explainThis: {
        label: 'Vysvětli to.',
        description: 'Vysvětlete, jak vybraný kód funguje, a odkažte na důležité soubory.',
        text: 'Vysvětlete mi, jak to funguje a nasměrujte mě na klíčové soubory.'
      }
    },
    placeholderPreparingPlugins: 'Připravuji pluginy po aktualizaci. Může to trvat několik minut…',
    queueUnsavedBody:
      'Hermes nedokázal na tomto zařízení uložit zprávu ve frontě. Přesto ji odešle. Do té doby nechte aplikaci otevřenou, jinak o zprávu přijdete.',
    queueUnsavedTitle: 'Zpráva ve frontě se neuložila'
  },
  statusStack: {
    hideStack: 'Skrýt zásobník stavů',
    showStack: 'Zobrazit zásobník stavů',
    agents: 'Agenti',
    background: count => `Úlohy na pozadí: ${count}`,
    backgroundTask: 'Úloha na pozadí',
    subagent: 'Pomocný subagent',
    goalActive: 'Cíl aktivní',
    goalBlocked: 'Cíl je zablokován',
    goalNeedsYou: 'Cíl čeká na vás',
    goalDone: 'Cíl dokončen',
    goalPaused: 'Cíl je pozastaven',
    goalWaiting: 'Cíl čeká',
    subagents: count => `${count} ${count === 1 ? 'subagent' : count >= 2 && count <= 4 ? 'subagenti' : 'subagentů'}`,
    todos: (done, total) => `Úkoly ${done}/${total}`,
    previousTodos: (done, total) => `Předchozí úkoly ${done}/${total}`,
    running: 'Spuštěno',
    tasksRunning: count => `${count} ${count === 1 ? 'úloha' : count >= 2 && count <= 4 ? 'úlohy' : 'úloh'} běží`,
    stop: 'Zastavte!',
    dismiss: 'Skrýt',
    exit: code => `exit ${code}`,
    control: {
      goalActiveTurns: (turn, maxTurns) => `Tah ${turn}/${maxTurns}`,
      goalDoneTurns: turns => `${turns} ${turns === 1 ? 'tah' : turns >= 2 && turns <= 4 ? 'tahy' : 'tahů'}`,
      goalTurn: turn => `Tah ${turn}`,
      goalActions: 'Akce cíle',
      copyGoal: 'Zkopírovat cíl',
      editGoal: 'Upravit cíl',
      stopGoal: 'Zastavit cíl',
      viewDetails: 'Zobrazit podrobnosti',
      addCriterion: 'Přidat kritérium',
      addCriterionDialogTitle: 'Přidat kritérium',
      addCriterionPlaceholder: 'Zadejte text kritéria…',
      criterionLabel: 'Kritérium',
      pauseGoal: 'Pozastavit cíl',
      resumeGoal: 'Obnovit cíl',
      continueGoal: turns =>
        `Pokračovat ještě ${turns} ${turns === 1 ? 'tah' : turns >= 2 && turns <= 4 ? 'tahy' : 'tahů'}`,
      resumeNow: 'Obnovit nyní',
      clearGoal: 'Vymazat cíl',
      clearGoalConfirmTitle: 'Vymazat cíl?',
      clearGoalConfirmBody: 'Opravdu chcete vymazat aktivní cíl? Tuto akci nelze vrátit zpět.',
      copyCriterion: index => `Kopírovat kritérium ${index}`,
      removeCriterion: index => `Odebrat kritérium ${index}`,
      removeCriterionConfirmTitle: index => `Odebrat kritérium ${index}?`,
      removeCriterionConfirmBody: index => `Opravdu chcete odebrat kritérium ${index}?`,
      clearCriteria: 'Vymazat všechna kritéria',
      clearCriteriaConfirmTitle: 'Vymazat všechna kritéria?',
      clearCriteriaConfirmBody: 'Opravdu chcete z tohoto cíle odebrat všechna kritéria?',
      criteriaHeader: count => `Kritéria · ${count}`,
      noCriteria: 'Žádná kritéria',
      goalDetailsTitle: 'Podrobnosti cíle',
      objectiveLabel: 'Záměr',
      goalChangedReopen:
        'Tento cíl se od doby, kdy jste ho otevřeli, změnil. Zrušte ho a znovu otevřete, abyste mohli upravit aktuální cíl.',
      contractOutcome: 'Výsledek',
      contractVerification: 'Ověření',
      contractConstraints: 'Omezení',
      contractBoundaries: 'Hranice',
      contractStopWhen: 'Zastavit, když',
      waitBarrierTitle: 'Podmínka čekání',
      waitUntil: target => `Čeká se do ${target}`,
      waitSession: target => `Čeká se na relaci ${target}`,
      waitPid: pid => `Čeká se na proces ${pid}`,
      qualityGatesTitle: 'Kontroly kvality',
      gateCommand: 'Příkaz',
      gateAttempts: (attempts, max) => `Pokusy: ${attempts}/${max}`,
      gateTimeout: seconds => `Časový limit ${seconds} s`,
      gateLastExit: code => (code === null ? 'Čeká' : `Návratový kód: ${code}`),
      loopActive: 'Smyčka je aktivní',
      loopPaused: 'Smyčka je pozastavena',
      loopDeferred: 'Smyčka je odložena',
      loopFinished: 'Smyčka byla dokončena',
      loopRuns: runs => `${runs} ${runs === 1 ? 'běh' : runs >= 2 && runs <= 4 ? 'běhy' : 'běhů'}`,
      loopRunCount: (current, total) => `Běh ${current}/${total}`,
      loopNext: time => `další ${time}`,
      loopEverySeconds: seconds => `každých ${seconds} s`,
      loopEveryMinutes: minutes => `každých ${minutes} min`,
      loopEveryHours: hours => `každých ${hours} h`,
      loopSelfPaced: 'vlastním tempem',
      loopActions: 'Akce smyčky',
      pauseLoop: 'Pozastavit smyčku',
      resumeLoop: 'Obnovit smyčku',
      stopLoop: 'Zastavit smyčku',
      stopLoopConfirmTitle: 'Zastavit smyčku?',
      stopLoopConfirmBody: 'Opravdu chcete tuto smyčku zastavit?',
      dismissLoop: 'Skrýt smyčku',
      dismissGoal: 'Zavřít cíl',
      goalIdleHours: hours => `nečinný ${hours} h`,
      goalIdleDays: days => `nečinný ${days} d`,
      loopPromptLabel: 'Zadání',
      loopCadenceLabel: 'Interval',
      loopUntilLabel: 'Koncová podmínka',
      loopDeferredNotice: 'Relaci nyní řídí aktivní cíl.',
      loopAwaitingResponse: 'Čeká se na odpověď',
      heartbeatActive: 'Prezenční signál je aktivní',
      heartbeatPaused: 'Prezenční signál je pozastaven',
      heartbeatEveryMinutes: minutes => `každých ${minutes} min`,
      heartbeatEveryHours: hours => `každých ${hours} h`,
      heartbeatEverySeconds: seconds => `každých ${seconds} s`,
      heartbeatNext: time => `další ${time}`,
      dueWaitingForIdle: 'ke splnění — čeká na volno',
      heartbeatActions: 'Akce prezenčního signálu',
      pauseHeartbeat: 'Pozastavit prezenční signál',
      resumeHeartbeat: 'Obnovit prezenční signál',
      clearHeartbeat: 'Vymazat prezenční signál',
      clearHeartbeatConfirmTitle: 'Vymazat prezenční signál?',
      clearHeartbeatConfirmBody: 'Opravdu chcete tento prezenční signál vymazat?',
      heartbeatFiredCount: count => `Spuštěno ${count}krát`,
      actionFailed: msg => `Akce selhala: ${msg}`,
      actionSucceeded: 'Akce byla úspěšná',
      copySuccess: 'Kritérium bylo zkopírováno do schránky',
      copyFailure: 'Kritérium se nepodařilo zkopírovat do schránky',
      continuationFailed: 'Pokračování cíle se nepodařilo odeslat',
      continuationQueued: 'Cíl byl obnoven — pokračování je ve frontě do dokončení aktuálního tahu',
      continuationBusy:
        'Cíl byl obnoven — relace je zaneprázdněná; nejprve zastavte aktuální odpověď (tlačítko Stop nebo Esc) a pak pokračujte.',
      controlUnavailable: msg => `Ovládání relace není dostupné: ${msg}`,
      dismissError: 'Skrýt chybu',
      add: 'Přidat'
    },
    coding: {
      title: 'Pracovní strom',
      noBranch: 'Žádná větev',
      detached: 'oddělený',
      clean: 'Čisté',
      changed: count => `Změněno: ${count}`,
      ahead: count => `${count} dopředu`,
      behind: count => `${count} za`,
      review: 'Přezkum',
      close: 'Zavřít',
      openChanges: 'Otevřít změny',
      openFile: 'Otevřít soubor',
      stage: 'Přidat do indexu',
      unstage: 'Odebrat z indexu',
      stageAll: 'Přidat vše do indexu',
      viewAsTree: 'Pohled jako strom',
      viewAsList: 'Zobrazit jako seznam',
      revert: 'Vrátit',
      revertAll: 'Vrátit vše zpět',
      revertConfirm:
        'Zahodit změny v tomto souboru a obnovit jej do stavu posledního commitu? Tuto akci nelze vrátit zpět.',
      revertAllConfirm:
        'Zahodit všechny změny a obnovit soubory do stavu posledního commitu? Tuto akci nelze vrátit zpět.',
      staged: 'Přidané do indexu',
      noChanges: 'Žádné změny',
      notRepo: 'Není to repozitář Git',
      noDiff: 'Není co zobrazit',
      scopeUncommitted: 'Necommitované změny',
      scopeBranch: 'Větev',
      scopeLastTurn: 'Poslední tah',
      pinnedTo: title => `Připnuto k ${title}`,
      pinnedToOtherChat: 'Připnuto k jinému chatu',
      readOnlyScope: 'Zobrazení pouze pro čtení — připravit, vrátit zpět a zapsat platí pro Nezapsané změny',
      commit: 'Vytvořit commit',
      commitAndPush: 'Vytvořit commit a provést push',
      commitPlaceholder: shortcut => `Zpráva (${shortcut} pro vytvoření commitu)`,
      generateCommitMessage: 'Vygenerovat zprávu commitu',
      stopGenerating: 'Zastavit generování',
      createPr: 'Vytvořit PR',
      openPr: 'Otevřít PR',
      ghMissing: 'Nainstalujte GitHub CLI (gh) a přihlaste se k otevření PR',
      agentShip: 'Požádejte Hermes o otevření PR',
      agentShipUnavailable: 'Chat, který vlastní tyto změny, není na obrazovce.',
      agentShipPrompt:
        'Zkontrolujte aktuální změny, vytvořte commit s jasnou zprávou ve formátu Conventional Commits, proveďte push větve a otevřete pull request.',
      newBranch: 'Nová větev',
      branchOffFrom: base => `Nová větev z ${base}`,
      switchTo: branch => `Přepnout na ${branch}`,
      switchFailed: branch => `Nelze přepnout na ${branch}`,
      branchInFolder: (branch, folder) => `${branch}, checkout v ${folder}`,
      sessionBranches: count => (count === 1 ? '1 větev' : `${count} ${count >= 2 && count <= 4 ? 'větve' : 'větví'}`),
      sessionBranchesTitle: 'Větve, na kterých tento chat pracuje',
      mainLane: 'Tento chat',
      worktrees: 'Pracovní stromy',
      readOnlyTurnDiff: 'Přehled je jen ke čtení. Zachycuje úpravy provedené v tomto tahu.',
      returnToChatFolder: 'Vrátit se do složky chatu',
      switchRepo: 'Přepnout repozitář',
      turnDiffLabel: 'Změny v tahu · Jen ke čtení',
      listTruncated: (shown, total) =>
        `Zobrazeno ${shown} z ${total} změn. Volby „Přidat vše do indexu“, „Vrátit vše zpět“ a „Vytvořit commit“ se vztahují i na nezobrazené změny.`,
      revertFolderConfirm: 'Celá tato složka je nová. Smazat ji i se vším, co obsahuje? Tuto akci nelze vrátit zpět.',
      revertAllCount: (count, newFolders) => {
        const changes = count === 1 ? '1 změnu' : count >= 2 && count <= 4 ? `${count} změny` : `${count} změn`
        if (newFolders > 0) {
          const folders =
            newFolders === 1 ? '1 nové složky a jejího obsahu' : `${newFolders} nových složek a jejich obsahu`
          return `Zahodí ${changes} včetně ${folders}.`
        }
        return `Zahodí ${changes}.`
      }
    },
    rosterDelayed: seconds => `Aktualizace stavu subagentů mají zpoždění · ${seconds} s`
  },
  updates: {
    discontinuedTitle: 'Toto sestavení Hermes už není podporováno',
    discontinuedBody:
      'Toto sestavení Hermes už není podporováno a může se rozbít — odinstalujte jej. Vaše data zůstanou na disku.',
    channels: { stable: 'Stabilní', canary: 'Canary' },
    bundleSwapPending: 'Dokončit aktualizaci restartováním',
    bundleSwapPendingDesc:
      'Aktualizovaná aplikace je už nainstalovaná — Hermes stačí restartovat, aby se načetla. Chaty a nastavení zůstanou nedotčené.',
    bundleSwapPendingAction: 'Restartovat Hermes',
    stages: {
      idle: 'Připravuji se…',
      prepare: 'Připravuji se…',
      fetch: 'Stahování…',
      pull: 'Už to bude…',
      pydeps: 'Dokončuji…',
      update: 'Aktualizuji Hermes…',
      rebuild: 'Sestavuji desktopovou aplikaci…',
      restart: 'Restartuji Hermes…',
      done: 'Aktualizace dokončena',
      manual: 'Aktualizace z vašeho terminálu',
      guiSkew: 'Aktualizovat desktopovou aplikaci',
      error: 'Aktualizace pozastavena'
    },
    checking: 'Hledám aktualizace…',
    checkFailedTitle: 'Aktualizace se nepodařilo zkontrolovat',
    tryAgain: 'Zkuste to znovu',
    notAvailableTitle: 'Aktualizace není k dispozici',
    unsupportedMessage: 'Tato verze Hermesu se zevnitř aplikace nedokáže sama aktualizovat.',
    connectionRetry:
      'Hermes se nemohl připojit k aktualizačnímu serveru. Zkontrolujte internetové připojení a zkuste to znovu. Používáte-li vzdálený Hermes, ověřte, že je online.',
    gitUnusable: 'Hermes v tomto počítači nemohl spustit Git, takže nemohl zkontrolovat aktualizace.',
    connectionSettings: 'Nastavení připojení',
    openDownloadPage: 'Otevřít stránku pro stažení',
    latestBody: 'Používáte nejnovější verzi.',
    latestBodyBackend: 'Backend používá nejnovější verzi.',
    latestBodyBackendTrack: track => `Backend používá nejnovější verzi (${track}).`,
    latestBodyBackendAhead: track => `Backend je napřed před nejnovějším vydáním (${track}).`,
    allSetTitle: 'Vše je připraveno',
    availableTitle: 'Nová dostupná aktualizace',
    availableBody: 'Nová verze Hermes je připravena k instalaci.',
    availableTitleBackend: 'Je k dispozici aktualizace backendu',
    availableBodyBackend: 'K instalaci je připravena novější verze připojeného backendu Hermes.',
    availableBodyNoChangelog: 'Je připravena novější verze. Poznámky k vydání nejsou pro tento typ instalace dostupné.',
    availableBodyAppInstaller:
      'Nová verze Hermes je připravena. Hermes se zavře, Windows dokončí aktualizaci a Hermes se sám znovu otevře.',
    updateNow: 'Aktualizovat nyní',
    restartToUpdate: 'Restartovat a provést aktualizaci',
    updateStagedReady: 'Aktualizace připravena – restartem se použije',
    updatePreparingBackground: 'Příprava aktualizace na pozadí…',
    maybeLater: 'Možná později',
    moreChanges: count =>
      `+ ${count} ${count === 1 ? 'další změna' : count >= 2 && count <= 4 ? 'další změny' : 'dalších změn'} v aktualizaci.`,
    copyFullLog: 'Kopírovat celý seznam změn',
    manualTitle: 'Aktualizace z vašeho terminálu',
    manualUnavailableTitle: 'Odtud aktualizovat nelze',
    manualBody:
      'Hermes jste nainstalovali z příkazového řádku, proto se stejným způsobem provádějí také aktualizace. Vložte do terminálu tento příkaz:',
    manualBodyBackend:
      'Backend Hermesu se spravuje mimo tuto aplikaci. Spusťte tento příkaz na serveru, který jej hostuje:',
    manualPickedUp: 'Hermes vyzvedne novou verzi příště, až ji spustíte.',
    manualPickedUpBackend: 'Backend převezme novou verzi po dokončení aktualizace.',
    guiSkewTitle: 'Aktualizovat desktopovou aplikaci',
    guiSkewBody:
      'Backend byl aktualizován, ale balíček této desktopové aplikace se nezměnil. Aby verze odpovídaly, aktualizujte nebo přeinstalujte desktopovou aplikaci Hermes (vaši AppImage / .deb / .rpm).',
    copy: 'Kopírovat',
    copied: 'Zkopírováno',
    done: 'Hotovo',
    applyingBody:
      'Aktualizátor Hermesu převezme řízení ve vlastním okně a po dokončení Hermes automaticky znovu otevře. Dokud aktualizace běží, Hermes sám neotevírejte.',
    applyingBodyBackend:
      'Vzdálený backend právě provádí aktualizaci a restartuje se. Jakmile bude zpět, Hermes se automaticky znovu připojí.',
    applyingClose: 'Toto okno se během aktualizace zavře, potom se Hermes sám znovu otevře.',
    applyingBodyAppInstaller:
      'Hermes se zavře a Windows dokončí aktualizaci. Po dokončení se Hermes znovu otevře — nemusíte nic dělat.',
    applyingCloseAppInstaller: 'Toto okno se zavře, Windows dokončí aktualizaci a Hermes se sám znovu otevře.',
    checkUnknownTitleAppInstaller: 'Aktualizace se nepodařilo zkontrolovat',
    checkUnknownBodyAppInstaller:
      'Windows teď nemohl zkontrolovat aktualizace. Aktualizace se instalují také automaticky při restartu Hermes.',
    errorTitle: 'Aktualizace se nedokončila',
    errorBody: 'Bez obav, nic se neztratilo. Můžete to zkusit znovu.',
    blockerTitle: 'Zavřít místní náhledy pro aktualizaci Hermes?',
    blockerBody:
      'Hermes musí tyto lokální náhledy před aktualizací zastavit. To nebude upravovat ani mazat vaše soubory.',
    foreignBlockerTitle: 'Zavřít další procesy pro aktualizaci Hermes',
    foreignBlockerBody:
      'Hermes nemůže tyto procesy bezpečně ukončit automaticky. Zavřete aplikaci, terminál nebo službu, která každý z nich vlastní, a zkuste aktualizaci znovu.',
    mixedBlockerBody:
      'Hermes může uzavřít místní náhledy uvedené níže. Jiné procesy musí být uzavřeny ručně, než může aktualizace pokračovat.',
    closePreviewsAndUpdate: 'Zavřít náhledy a aktualizovat',
    closePreviewsAndCheckAgain: 'Zavřít náhledy a znovu zkontrolovat',
    localPreview: 'Místní náhled',
    portLabel: port => `Port ${port}`,
    pidLabel: pid => `PID ${pid}`,
    technicalDetails: 'Technické podrobnosti',
    notNow: 'Teď ne',
    clientAlsoBehindTitle: 'Desktopová aplikace je pozadu',
    clientAlsoBehindMessage:
      'Backend je aktuální, ale tato desktopová aplikace je stále ve starší verzi. Aktualizujte ji, abyste získali nejnovější opravy.',
    clientAlsoBehindAction: 'Aktualizovat desktopovou aplikaci',
    everythingDispatched: 'Aktualizace odeslána',
    everythingSkipped: 'Přeskočeno',
    everythingRowFailed: 'Aktualizace selhala',
    everythingFanoutFailedTitle: 'Ostatní instance se nepodařilo aktualizovat',
    changeLogNew: 'Novinky',
    changeLogFixed: 'Opraveno',
    changeLogFaster: 'Rychlejší',
    changeLogImproved: 'Vylepšeno',
    changeLogOther: 'Další vylepšení',
    changeLogFallbackLabel: 'V této aktualizaci',
    changeLogFallbackItem: 'Vylepšení a opravy',
    wait: {
      preflightHeading: count =>
        count === 1
          ? 'Běží 1 aktivní úloha'
          : `Běží ${count} ${count >= 2 && count <= 4 ? 'aktivní úlohy' : 'aktivních úloh'}`,
      preflightBody:
        'Běžící práce se nikdy nepřerušuje. Pokud aktualizaci spustíte hned, počká na jejich dokončení a pak restartuje.',
      preflightErrorHeading: 'Aktivní úlohy se nepodařilo zkontrolovat',
      retryCheck: 'Zkusit ověření znovu',
      updateWhenIdle: 'Aktualizovat při nečinnosti',
      waitingTitle: 'Čeká se na dokončení běžící práce',
      waitingBody: 'Běžící práce se nikdy nepřerušuje. Až tyto skončí, aktualizace bude pokračovat automaticky.',
      waitingCountdown: remaining => `Čekací okno: zbývá ${remaining}`,
      waitingForAnswer: 'Čeká na vaši odpověď',
      openChat: 'Otevřít chat',
      continueInBackground: 'Pokračovat na pozadí',
      cancelUpdate: 'Zrušit aktualizaci',
      cancelling: 'Ruší se…',
      cancelUnavailable: 'Aktualizace se už začala používat a nelze ji zrušit.',
      forceAction: 'Zastavit běžící práci a aktualizovat',
      forceConfirmTitle: 'Zastavit běžící práci a aktualizovat?',
      forceConfirmBody: count =>
        count === 1
          ? 'Tím přerušíte 1 běžící úlohu, aby se backend mohl okamžitě restartovat.'
          : `Tím přerušíte ${count} ${count >= 2 && count <= 4 ? 'běžící úlohy' : 'běžících úloh'}, aby se backend mohl okamžitě restartovat.`,
      forceConfirmAction: 'Zastavit a provést aktualizaci',
      forcing: 'Zastavuje se běžící práce…',
      keepWaiting: 'Dál čekat',
      pillHint: count => (count > 0 ? `čekání · ${count}` : 'čekání'),
      pillTooltip: count =>
        count === 1
          ? 'Aktualizace backendu čeká na 1 aktivní úlohu — klikněte pro zobrazení'
          : `Aktualizace backendu čeká na ${count} ${count >= 2 && count <= 4 ? 'aktivní úlohy' : 'aktivních úloh'} — klikněte pro zobrazení`,
      kindChat: 'Aktivní chat',
      kindRoutine: 'Naplánovaná úloha',
      kindSubagent: 'Pomocný subagent',
      kindProcess: 'Příkaz na pozadí',
      kindWork: 'Aktivní úloha',
      kindApi: 'Požadavek API',
      kindBackgroundPrompt: 'Zadání na pozadí',
      kindDeferred: 'Nedokončená práce z předchozího tahu',
      kindMutation: 'Změna v chatu',
      kindNotice: 'Doručení výsledku od subagenta',
      kindPreviewRestart: 'Restart náhledu',
      kindSideQuestion: 'Doplňující otázka',
      windowsAppBody:
        'Hermes se zavře a počká až 10 minut na dokončení práce. Pak se aktualizuje a znovu otevře. Vše, co po uplynutí této doby stále poběží, se zastaví.'
    },
    applyStatus: {
      preparing: 'Aktualizuji backend…',
      pulling: 'Aktualizuji backend…',
      restarting: 'Backend se restartuje, aby načetl aktualizaci…',
      notAvailable: 'Aktualizace není pro tento backend dostupná.',
      failed: 'Aktualizace backendu selhala.',
      noReturn:
        'Backend se znovu nepřipojil. Aktualizace možná nebyla dokončena; zkontrolujte backend na hostitelském počítači.',
      owed: steps =>
        `Backend aktualizován, ale zbývá dokončit: ${steps}. Dokončete je opětovným spuštěním \`hermes update\`.`
    },
    appName: 'Hermes',
    version: value => `Verze ${value}`,
    versionUnavailable: 'Verze nedostupná',
    checkNow: 'Zkontrolovat nyní',
    seeWhatsNew: 'Podívat se, co je nového',
    releaseNotes: 'Poznámky k vydání',
    onLatest: 'Používáte nejnovější verzi.',
    installing: 'Aktualizace se právě instaluje.',
    cantReach: 'Nepodařilo se připojit k serveru aktualizací.',
    tapCheck: 'Kliknutím na „Zkontrolovat nyní“ vyhledáte aktualizace.',
    updateReady: count =>
      `Je připravena nová aktualizace (${count} ${count === 1 ? 'změna' : count >= 2 && count <= 4 ? 'změny' : 'změn'}).`,
    updateReadyUnknown: 'Je připravena nová aktualizace.',
    availableBodyRelease: tag => `Verze ${tag} je připravena k instalaci.`,
    lastChecked: age => `Poslední kontrola ${age}`,
    never: 'nikdy',
    justNow: 'právě teď',
    minAgo: count => `před ${count} ${count === 1 ? 'minutou' : 'minutami'}`,
    hoursAgo: count => `před ${count} ${count === 1 ? 'hodinou' : 'hodinami'}`,
    daysAgo: count => `před ${count} ${count === 1 ? 'dnem' : 'dny'}`,
    justNowSuffix: ' · právě teď',
    bundleOutOfSync: 'Sestavení aplikace je zastaralé',
    bundleOutOfSyncDesc:
      'Runtime Hermes byl aktualizován, ale samotná desktopová aplikace je stále starší sestavení. Aktualizujte ji, abyste získali nejnovější opravy.',
    bundleOutOfSyncAction: 'Získat instalátor',
    checkingShort: 'Kontrola…',
    releaseAvailable: tag => `Verze ${tag} je k dispozici.`,
    versionDetailsTitle: 'Podrobnosti o verzi',
    versionDetailsBody:
      'Tato instalace je spravována mimo aplikaci. Aktualizujte ji stejným způsobem, jakým jste ji nainstalovali.',
    versionDetailsVersion: 'Verze',
    versionDetailsClient: 'Toto zařízení',
    versionDetailsBackend: 'Připojený backend',
    versionDetailsCommit: 'Commit',
    versionDetailsBuildOrigin: 'Původ sestavení',
    versionDetailsDistribution: 'Distribuce',
    versionDetailsDistributionDesktop: 'Desktopová aplikace',
    versionDetailsDistributionDesktopMsix: 'Desktopová aplikace (MSIX)',
    versionDetailsDistributionDesktopInstaller: 'Desktopová aplikace (instalační program)',
    versionDetailsDistributionSourceInstaller: 'Zdroj (instalační skript)',
    versionDetailsDistributionSourceInstallerDesktop: 'Zdroj (instalační skript) + hermes desktop',
    versionDetailsDistributionSource: 'Zdroj',
    versionDetailsDistributionSourceDesktop: 'Zdroj + hermes desktop',
    versionDetailsDistributionStore: 'Microsoft Store',
    versionDetailsRuntime: 'Runtime',
    versionDetailsRuntimeEmbedded: 'Vestavěný runtime',
    versionDetailsRuntimeExternal: 'Externí (používá runtime počítače)',
    versionDetailsInstallId: 'ID instalace',
    versionDetailsUncommittedChanges: 'nepotvrzené změny'
  },
  install: {
    stageStates: {
      pending: 'Čeká se',
      running: 'Instalace',
      succeeded: 'Hotovo.',
      skipped: 'Přeskočeno',
      failed: 'Selhalo'
    },
    oneTimeTitle: 'Hermes vyžaduje jednorázovou instalaci',
    unsupportedDesc: platform =>
      `Automatická instalace při prvním spuštění zatím není na platformě ${platform} dostupná. Otevřete Terminál a spusťte níže uvedený příkaz, potom aplikaci spusťte znovu. Při dalších spuštěních se tento krok přeskočí.`,
    installCommand: 'Instalační příkaz',
    copyCommand: 'Kopírovat příkaz',
    viewDocs: 'Zobrazit dokumentaci k instalaci',
    installTo: 'Nainstaluje se do',
    retryAfterRun: 'Příkaz už jsem spustil(a) — zkusit znovu',
    chooseCloudAgents: 'Vyberte jeden nebo více agentů. První vybraný se hned otevře.',
    runLocally: 'Spustit Hermes na tomto počítači',
    fullDesktopDownload: 'Stáhnout plnou desktopovou aplikaci.',
    remoteAccessOff: 'Vzdálení agenti začínají s vypnutým přístupem k tomuto počítači.',
    changeCloudAccount: 'Použít jiný účet nebo tým',
    setupChoiceTitle: 'Nastavit Hermes Desktop',
    setupChoiceDesc:
      'Připojte tuto aplikaci k bráně Hermes, kterou už provozujete, nebo nainstalujte Hermes místně na tomto počítači.',
    setupChoiceDescLocal:
      'Nainstalujte Hermes na tento počítač, nebo se připojte k bráně Hermes, kterou už provozujete.',
    connectExistingTitle: 'Připojit se ke stávajícímu Hermes',
    connectExistingShort: 'Připojit ke stávající bráně',
    connectExistingDesc:
      'Použije vzdálený backend s tokenem relace nebo přihlášením v prohlížeči. Místní instalace se nespustí.',
    installLocalTitle: 'Nainstalujte Hermes místně',
    installLocalDesc: 'Stáhněte si Hermes, vytvořte si Python prostředí a spusťte backend na tomto počítači.',
    useLocalTitle: 'Použít Hermes na tomto počítači',
    useLocalDesc: 'Runtime Hermes je zde už nainstalovaný — jediným kliknutím jej spustíte. Nic se nestahuje.',
    bundledLocalDesc: 'Použijte runtime Hermes dodávaný s touto aplikací — přibalený backend je místní instalace.',
    localStartUnavailable: 'Místní instalaci se nepodařilo spustit. Restartujte Hermes Desktop a zkuste to znovu.',
    remoteSetupTitle: 'Připojit se ke stávajícímu Hermes',
    remoteSetupDesc: 'Zadejte URL brány. Hermes Desktop zjistí, zda vyžaduje token, nebo přihlášení v prohlížeči.',
    remoteUrlTitle: 'URL brány',
    remoteUrlDesc: 'Použijte základní URL brány Hermes; při vzdáleném připojení uveďte i https://.',
    remoteUrlPlaceholder: 'https://gateway.example.com/hermes',
    probing: 'Zjišťování způsobu ověření brány…',
    probeError:
      'Hermes se k této adrese nemůže připojit. Zkontrolujte URL a zda je na druhém počítači spuštěný Hermes — možnosti přihlášení se zobrazí, jakmile odpoví.',
    probeErrorDetails: 'Podrobnosti',
    identityProvider: 'Váš poskytovatel totožnosti',
    authTitle: 'Ověření',
    authNeedsOauth: provider => `Přihlaste se pomocí ${provider} před testováním této brány.`,
    authSignedIn: 'Přihlášení prohlížeče dokončeno.',
    connected: 'Připojen',
    signIn: 'Přihlaste se',
    signInWith: provider => `Přihlásit se pomocí ${provider}`,
    enterUrlFirst: 'Nejprve zadejte URL brány.',
    signInIncomplete: 'Přihlašovací okno se zavřelo před dokončením ověření.',
    tokenTitle: 'Token relace',
    tokenDesc: 'Vložte token relace ze souboru .env vzdálené brány.',
    pasteSessionToken: 'Vložit token relace',
    incompleteSignInTest: 'Před testováním této brány s ověřováním přes OAuth se přihlaste.',
    incompleteTokenTest: 'Před otestováním této brány zadejte token relace.',
    testConnection: 'Otestovat připojení',
    testSucceeded: (baseUrl, version) => `Připojeno k ${baseUrl}${version ? ` (${version})` : ''}.`,
    applyRemote: 'Použít a znovu se připojit',
    backToSetup: 'Zpět',
    failedTitle: 'Instalace selhala',
    settingUpTitle: 'Nastavení Hermes Agent',
    finishingTitle: 'Dokončuji',
    failedDesc:
      'Jeden z kroků nastavení nebyl dokončen. Může se to stát, když běží jiná kopie Hermesu, vypadne internet nebo instalátor zablokuje antivirus. Zavřete ostatní okna Hermesu, zvolte Znovu načíst a opakujte akci. Pokud znovu selže, otevřete protokoly a odešlete je podpoře.',
    activeDesc:
      'Jedná se o jednorázové nastavení. Instalátor Hermes stahuje závislosti a konfiguruje váš stroj. Následné spuštění tento krok přeskočí.',
    progress: (completed, total) => `Dokončené kroky: ${completed} z ${total}`,
    currentStage: stage => ` -- teď: ${stage}`,
    fetchingManifest: 'Načítám manifest instalátoru…',
    error: 'Chyba',
    hideOutput: 'Skrýt instalační výstup',
    showOutput: 'Zobrazit výstup instalátoru',
    lines: count => `${count} ${count === 1 ? 'řádek' : count >= 2 && count <= 4 ? 'řádky' : 'řádků'}`,
    noOutput: 'Zatím žádný výstup.',
    cancelling: 'Zrušení...',
    cancelInstall: 'Zrušit instalaci',
    transcriptSaved: 'Plný přepis uložen do',
    copiedOutput: 'Okopírováno!',
    copyOutput: 'Kopírovat výstup',
    reloadRetry: 'Znovu načíst a znovu zkusit',
    openLogs: 'Otevřít protokoly'
  },
  onboarding: {
    headerTitle: 'Začněme s nastavením Hermes Agent',
    headerDesc: 'Připojte poskytovatele modelu a začněte chatovat. U většiny možností stačí jedno kliknutí.',
    preparingInstall: 'Hermes dokončuje instalaci. To obvykle trvá méně než minutu při prvním spuštění.',
    starting: 'Spouštím Hermes...',
    setupSlowTitle: 'Nastavení trvá déle než obvykle.',
    setupSlowBody: 'Hermes se stále spouští na pozadí.',
    continueWithoutSetup: 'Pokračovat bez nastavení',
    lookingUpProviders: 'Hledám poskytovatele...',
    collapse: 'Sbalit',
    otherProviders: 'Ostatní poskytovatelé',
    haveApiKey: 'Mám API klíč',
    chooseLater: 'Vyberu si poskytovatele později.',
    recommended: 'Doporučené',
    connected: 'Připojen',
    featuredPitch: 'Jedno předplatné a více než 300 špičkových modelů — doporučený způsob používání Hermes',
    fireworksPitch: 'Přímé API modelů — špičkové modely hostované u Fireworks',
    localModelsTitle: 'Spustit modely lokálně',
    localModelsPitch: 'Bez nutnosti účtu — stáhněte model a spusťte jej na tomto počítači',
    openRouterPitch: 'Jeden klíč, stovky modelů — dobrá výchozí volba',
    apiKeyOptions: {
      fireworks: {
        short: 'přímé API modelů',
        description: 'Přímý přístup k modelům hostovaným u Fireworks AI.'
      },
      openrouter: {
        short: 'jeden klíč, mnoho modelů',
        description: 'Za jedním klíčem nabízí stovky modelů. Dobrá výchozí volba pro nové instalace.'
      },
      openai: {
        short: 'Modely třídy GPT',
        description: 'Přímý přístup k modelům OpenAI.'
      },
      gemini: {
        short: 'Modely Gemini',
        description: 'Přímý přístup k modelům Google Gemini.'
      },
      xai: {
        short: 'Grok modely',
        description: 'Přímý přístup k modelům xAI Grok.'
      },
      local: {
        short: 'vlastní hosting',
        description:
          'Připojí Hermes k místnímu nebo vlastnímu koncovému bodu kompatibilnímu s OpenAI (vLLM, llama.cpp, Ollama atd.).'
      }
    },
    backToSignIn: 'Zpět k přihlášení',
    getKey: 'Získat klíč',
    replaceCurrent: 'Nahradit aktuální hodnotu',
    pasteApiKey: 'Vložit API klíč',
    localApiKeyPlaceholder: 'API klíč (volitelné — pouze pokud jej koncový bod vyžaduje)',
    localModelNamePlaceholder: 'Název modelu (např. command-a-plus-05-2026)',
    couldNotSave: 'Přihlašovací údaj se nepodařilo uložit.',
    connecting: 'Připojování',
    update: 'Aktualizovat',
    flowSubtitles: {
      pkce: 'Otevře prohlížeč a pak pokračuje zde',
      device_code: 'Otevře ověřovací stránku v prohlížeči — Hermes se připojí automaticky.',
      external: 'Přihlaste se jednou v terminálu a potom se vraťte k chatu.'
    },
    startingSignIn: provider => `Zahajuje se přihlášení k ${provider}…`,
    verifyingCode: provider => `Ověřuji váš kód s ${provider}...`,
    connectedProvider: provider => `${provider} připojeno`,
    connectedPicking: provider => `${provider} připojeno. Vybírám výchozí model...`,
    signInFailed: 'Přihlášení se nezdařilo. Zkuste to znovu.',
    signInExpired:
      'Přihlašovací stránce vypršel časový limit. Zkuste to znovu a během několika minut dokončete krok v prohlížeči, nebo použijte API klíč.',
    signInDidNotFinish: provider =>
      `Přihlášení k ${provider} nebylo dokončeno. Zkontrolujte internetové připojení a zkuste to znovu nebo zvolte jiného poskytovatele.`,
    tryAgain: 'Zkusit znovu',
    useApiKeyInstead: 'Použít API klíč',
    errorDetails: 'Podrobnosti',
    pickDifferentProvider: 'Vyberte si jiného poskytovatele',
    signInWith: provider => `Přihlásit se pomocí ${provider}`,
    openedBrowser: provider => `Otevřeli jsme ${provider} ve vašem prohlížeči.`,
    authorizeThere: 'Autorizujte Hermes.',
    copyAuthCode: 'Zkopírujte autorizační kód a vložte ho níže.',
    pasteAuthCode: 'Vložit autorizační kód',
    reopenAuthPage: 'Znovu otevřít autorizační stránku',
    waitingAuthorize: 'Čekám, až mi schválíš...',
    externalPending: provider =>
      `${provider} používá přihlášení ve vlastním CLI. Spusťte uvedený příkaz v terminálu a potom se vraťte a vyberte „Jsem přihlášen“:`,
    qwenOAuthDiscontinued:
      'Přihlášení přes Qwen OAuth už není dostupné. Spusťte tento příkaz v terminálu, vyberte poskytovatele Qwen s API klíčem, pak se vraťte a zvolte „Jsem přihlášen“:',
    signedIn: 'Přihlásil(a) jsem se',
    deviceCodeOpened: provider => `Otevřeli jsme ${provider} ve vašem prohlížeči. Zadejte tam tento kód:`,
    reopenVerification: 'Znovu otevřít ověřovací stránku',
    copy: 'Kopírovat',
    defaultModel: 'Výchozí model',
    defaultReadyDesc: 'Výchozí model můžete změnit teď nebo kdykoli z pole pro psaní zprávy.',
    defaultUnchangedDesc: 'Váš výchozí model se nezměnil. Nové modely jsou připraveny ve výběru modelů.',
    freeTier: 'Bezplatná úroveň',
    pro: 'Pro',
    free: 'Zdarma',
    price: (input, output) => `${input} vstup / ${output} výstup za milion tokenů`,
    change: 'Změnit',
    startChatting: 'Začněte',
    docs: provider => `${provider} – dokumentace`,
    cliSignIn: {
      intro: 'V prohlížeči se otevře přihlašovací stránka. Potvrďte to tam a Hermes dokončí zbytek.',
      runYourself: 'Raději terminál? Spusťte příkaz sami',
      starting: 'Otevírá se přihlašovací stránka…',
      opened:
        'Přihlašovací stránka je otevřená v prohlížeči. Potvrďte to tam a vše se dokončí samo. Pokud stránka místo toho zobrazí kód, vložte ho níže.',
      startButton: 'Otevřít přihlašovací stránku',
      rowSubtitle: 'Přihlaste se přes prohlížeč',
      codeLabel: 'Kód z přihlašovací stránky',
      codePlaceholder: 'Vložte kód',
      reopen: 'Znovu otevřít přihlašovací stránku',
      waiting: 'Čeká se, až přihlášení v prohlížeči dokončíte…',
      accountAddedTitle: 'Účet přidán',
      signedInAgainTitle: 'Přihlášeno',
      accountAdded: provider =>
        `Přidán další účet ${provider}. Hermes přejde na další účet, jakmile jeden dosáhne limitu tarifu.`,
      signedInAgain: provider => `Účet ${provider} je znovu přihlášen.`,
      accountsTitle: 'Účty',
      accountsIntro: 'Hermes používá vždy jeden účet a jakmile dosáhne limitu tarifu, přejde na další.',
      addAccount: provider => `Přidat další účet ${provider}`,
      stateActive: 'Používá se',
      stateReady: 'Připraveno',
      stateSignedOut: 'Odhlášeno',
      stateRateLimited: time => `Dosažen limit tarifu · obnoví se ${time}`,
      signInAgain: 'Znovu se přihlásit',
      remove: label => `Odebrat ${label}`,
      removeDetail:
        'Hermes přestane tento účet používat a zapomene jeho přihlášení na tomto počítači. Samotný účet se nezmění.'
    },
    runOnMachine: machine => `Spusťte příkaz na počítači ${machine}, ne na tomto počítači.`
  },
  freeTier: {
    providerRowTitle: 'Nous · bezplatná úroveň',
    providerRowPitch: 'Přihlaste se účtem Nous a odemkněte další modely a nástroje.',
    readyTitle: 'Hermes je připraven.',
    readyCaption: 'Zdarma · konektory zahrnuty',
    begin: 'Začněte',
    signInInstead: 'Místo toho se přihlásit účtem Nous',
    otherProviders: 'Ostatní poskytovatelé',
    stripTitle: 'Bezplatná inference Nous a konektory jsou nyní dostupné.',
    stripBody: 'Vyzkoušejte je otevřením výběru modelu nebo se přihlaste účtem Nous.',
    openModelPicker: 'Otevřít výběr modelu',
    dismiss: 'Zavřít',
    providerName: 'Nous',
    statusLabel: model => `Nous · ${model}`,
    signIn: 'Přihlásit se',
    signInHeading: 'Přihlaste se účtem Nous a odemkněte další modely a nástroje.',
    settingUp: 'Nastavuje se bezplatná inference…',
    finishInBrowser: 'Dokončit v prohlížeči',
    doNotShare: 'Tento kód nikomu nesdělujte.',
    openPageAgain: 'Otevřít stránku znovu',
    waiting: 'Čeká se na přihlášení…',
    finishingHeading: 'Dokončuje se přihlášení…',
    finishingBody: 'V prohlížeči bylo schváleno. Získávají se tokeny vašeho účtu.',
    signedInAsLabel: 'Přihlášen jako',
    signedIn: 'Přihlášeno.',
    completedBody: 'Váš účet nyní poskytuje inferenci a nástroje.',
    reconnect: 'Připojit znovu',
    openConnectors: 'Otevřít konektory',
    defaultModel: 'Výchozí model',
    change: 'Změnit',
    done: 'Hotovo',
    notNow: 'Teď ne',
    tryAgain: 'Zkusit znovu',
    didNotComplete: 'Přihlášení nebylo dokončeno',
    timedOutHeading: 'Platnost přihlašovacího odkazu vypršela',
    timedOutBody: 'Až budete chtít, začněte znovu. Stále používáte bezplatnou službu Nous.',
    errorBody: 'Přihlášení nebylo dokončeno. Až budete chtít, zkuste to znovu.',
    busyHeading: 'Už jen chvíli',
    busyBody: wait =>
      `Hermes nemohl dokončit přihlášení, protože je služba Nous vytížená. Zkuste to znovu za ${wait}. Vaše relace mezitím zůstává zachována.`,
    unreachableBody:
      'Hermes se kvůli dokončení přihlášení nemohl spojit se službou Nous. Zkontrolujte internet a zkuste to znovu. Vaše relace zůstává zachována.',
    alreadySignedInHeading: 'Už jste přihlášeni.',
    alreadySignedInBody: 'Tento Hermes už je přihlášen k účtu Nous.',
    offer: {
      heading: 'Pokračujte s Hermes',
      body: 'Jste na bezplatném limitu. Pokud budete Hermes používat dál, začnete narážet na omezení. Přihlaste se bezplatným účtem Nous a limit bude vyšší.',
      signIn: 'Přihlásit se',
      notNow: 'Teď ne'
    },
    setupFailed: {
      gateClosed:
        'Tuto verzi Hermesu nelze spustit bez účtu Nous. Přihlaste se nebo si bezplatný účet během chvíle vytvořte.',
      paused:
        'Používání Hermesu bez přihlášení je na chvíli pozastaveno. Hermes bude kontrolu opakovat. Přihlášení je zdarma a umožní pokračovat ihned.',
      rateLimited: wait =>
        `Právě začíná mnoho uživatelů, takže Hermes to zkusí znovu za ${wait}. Bezplatným přihlášením čekání přeskočíte.`,
      unreachable:
        'Hermes se nemohl spojit se službou Nous. Zkontrolujte internet a klepněte na Zkusit znovu, nebo zatím připojte jiného poskytovatele.',
      serverError:
        'Služba Nous měla potíže. Za chvíli klepněte na Zkusit znovu nebo zatím připojte jiného poskytovatele.',
      powRequired:
        'Server Nous vyžádal důkaz práce, který zatím váš Agent nepodporuje. Přihlaste se nebo pokračujte vytvořením bezplatného účtu Nous.',
      locked: 'Tato relace nemůže pokračovat bez přihlášení. Přihlaste se nebo si vytvořte bezplatný účet Nous.',
      generic:
        'Hermes nemohl nastavit bezplatný přístup bez přihlášení. Přihlášení je zdarma, případně připojte jiného poskytovatele.',
      signInBelow: 'Přihlášení je zdarma. Níže vyberte Nous.',
      tryAgain: 'Zkusit znovu',
      retrying: 'Probíhá další pokus…'
    }
  },
  modelPicker: {
    title: 'Přepnout model',
    current: 'aktuální:',
    unknown: '(neznámý)',
    search: 'Filtrovat poskytovatele a modely…',
    noModels: 'Nenašli jsme žádné modely.',
    addProvider: 'Přidat poskytovatele',
    loadFailed: 'Nelze načíst modely',
    loadingIntoMemory: 'Načítání do paměti',
    downloading: 'Stahování',
    localDownloadsHeading: 'Místní',
    noAuthenticatedProviders: 'Žádní ověření poskytovatelé.',
    pro: 'Pro',
    proNeedsSubscription: 'Pro modely potřebují placené předplatné Nous.',
    free: 'Zdarma',
    freeTier: 'Bezplatná úroveň',
    priceTitle: 'Cena vstupu / výstupu za milion tokenů',
    wasPrice: 'bylo',
    customModel: 'Vlastní model',
    addCustomModelAction: 'Přidat vlastní model…',
    customModelPlaceholder: 'Zadejte ID modelu, např. openai/gpt-5',
    customModelUse: (model, provider) => `Použít „${model}“ jako vlastní model na ${provider}`,
    today: 'Dnes',
    week: 'Týden',
    month: 'Měsíc',
    topTier: 'Velké modely (měsíčně)',
    included: 'Všechny modely níže jsou zahrnuté',
    pausedRenewal: 'pozastaveno: nezaplacené obnovení',
    pausedOther: 'pozastaveno',
    includedUsedUp: 'Zahrnuté využití je vyčerpané',
    limitReached: name => `${name.charAt(0).toUpperCase()}${name.slice(1)}: dosažen limit`,
    limitNames: {
      day: 'denní limit',
      month: 'měsíční limit',
      top_tier: 'měsíční limit velkých modelů',
      week: 'týdenní limit'
    },
    limitThenCredits: 'placené modely nyní čerpají vaše kredity (platba za použití)',
    limitThenCreditsLarge: 'velké modely nyní čerpají vaše kredity (platba za použití)',
    limitThenWait: 'do té doby jen modely zdarma',
    limitThenWaitLarge: 'velké modely pozastaveny do té doby',
    percentUsed: percent => `vyčerpáno ${percent}`,
    resetsIn: duration => `obnoví se za ${duration}`,
    usageFree: 'Zdarma',
    usageBasis: model => `1× = cena ${model}`,
    usageMultiplierTip: (multiplier, model) =>
      `Spotřebuje na požadavek přibližně ${multiplier}× více z limitu vašeho tarifu než ${model}.`,
    usageLessTip: model => `Spotřebuje na požadavek méně z limitu vašeho tarifu než ${model}.`,
    sectionRecommended: 'Doporučené',
    sectionOther: 'Ostatní modely'
  },
  modelVisibility: {
    title: 'Modely',
    search: 'Vyhledávání modelů',
    noAuthenticatedProviders: 'Žádní ověření poskytovatelé.',
    addProvider: 'Přidat poskytovatele...',
    addCustomModel: 'Přidat vlastní model',
    removeCustomModel: 'Odebrat vlastní model',
    resetToDefaults: 'Obnovit výchozí hodnoty',
    resetConfirm: 'Obnovit viditelnost modelů na výchozí hodnoty?',
    resetDescription:
      'Vaše zobrazené a skryté volby modelů se vymažou a vrátí se výchozí seznam každého poskytovatele. Vlastní modely, které jste přidali, zůstanou zachovány a zobrazeny.',
    resetAction: 'Obnovit'
  },
  shell: {
    windowControls: 'Ovládání oken',
    paneControls: 'Ovládání panelu',
    appControls: 'Ovládání aplikací',
    modelMenu: {
      pickDeferred: model => `${model} se použije od vaší další zprávy`,
      search: 'Vyhledávání modelů',
      noModels: 'Nebyly nalezeny žádné modely',
      editModels: 'Upravit modely...',
      followDefault: 'Použít výchozí z nastavení',
      refreshModels: 'Obnovit modely',
      favorites: 'Oblíbené',
      addFavorite: 'Přidat do oblíbených',
      removeFavorite: 'Odebrat z oblíbených',
      favoriteShortcut: '⇧ Kliknutí',
      fast: 'Rychle',
      free: 'zdarma',
      cacheRead: 'čtení z cache',
      priceTitle: (input, output, cache) =>
        `Vstup ${input}/Mtok · Výstup ${output}/Mtok` + (cache ? ` · Čtení z cache ${cache}/Mtok` : ''),
      localSetup: {
        title: 'Běží lokálně · zdarma a v soukromí',
        text: (model, size) => `${model} odpovídá tomuto počítači · stahování ${size}`,
        action: 'Nastavit'
      },
      limited: 'Omezeno',
      limitedUntil: time => `Omezeno do ${time}`,
      limitedTip: (provider, time) =>
        time
          ? `${provider} dosáhl limitu použití. Obnoví se v ${time}; model na později si můžete vybrat i teď.`
          : `${provider} dosáhl limitu použití. Model na později si můžete vybrat i teď, než se limit obnoví.`,
      modelResets: time => `obnoví se ${time}`,
      modelLimitedTip: time =>
        `Tento model dosáhl vlastního limitu a obnoví se v ${time}. Ostatní modely zde fungují dál.`,
      allowanceUsed: percent => `využito ${percent} %`,
      allowanceRemaining: percent => `zbývá ${percent} %`,
      modelShares: 'Podíl využití podle modelu',
      usageUnavailable: 'Využití je dočasně nedostupné',
      usageLastKnown: (percent, ago) => `${percent} % zbývalo (údaj ${ago})`,
      usageLeft: (percent, time) => (time ? `${percent} % zbývá · obnoví se ${time}` : `${percent} % zbývá`),
      poolAccounts: count => `${count} ${count === 1 ? 'účet' : count >= 2 && count <= 4 ? 'účty' : 'účtů'}`,
      poolLimited: (limited, total) => `omezené účty: ${limited}/${total}`,
      poolAccount: number => `Účet ${number}`,
      poolUnknown: 'Použití není k dispozici',
      sessionExpired: 'Relace vypršela',
      sessionExpiredDetail: 'Vaše relace vypršela. Obnovte ji připojením.',
      signInExpired: provider => (provider ? `${provider}: přihlášení vypršelo` : 'Přihlášení vypršelo'),
      poolUnavailable: 'Přihlaste se znovu',
      usageTip: provider => `${provider} se blíží limitu použití.`,
      usageWindow: (label, percent, time) =>
        time ? `${label}: zbývá ${percent} %, obnoví se ${time}` : `${label}: zbývá ${percent} %`
    },
    modelOptions: {
      noOptions: 'Žádné možnosti pro tento model',
      options: 'Možnosti',
      thinking: 'Přemýšlím',
      fast: 'Rychle',
      ultrafast: 'Ultrarychlé',
      useStandardSpeed: 'Použít standardní rychlost',
      effort: 'Úsilí',
      minimal: 'Minimální',
      low: 'Nízká',
      medium: 'Střední',
      high: 'Vysoká',
      xhigh: 'Extra vysoká',
      max: 'Max',
      ultra: 'Ultra',
      persistent: 'Trvalé',
      sendsOnRoute: level => `na této trase odesílá úroveň ${level}`,
      updateFailed: 'Aktualizace volby modelu selhala',
      fastFailed: 'Aktualizace rychlého režimu se nezdařila',
      daybreak: 'Daybreak',
      daybreakFailed: 'Aktualizace Daybreak se nezdařila',
      extendedContext: size => `kontext ${size}`
    },
    gatewayMenu: {
      connectionLabel: 'Připojení',
      inferenceLabel: 'Odvozování',
      gateway: 'Gateway',
      connected: 'Připojeno',
      connecting: 'Připojování',
      offline: 'Offline',
      inferenceReady: 'Inference je připravena',
      inferenceNotReady: 'Inference není připravena',
      checkingInference: 'Kontrola inference',
      disconnected: 'Odpojeno',
      reconnectGateway: 'Znovu připojit gateway',
      openSystem: 'Otevřít systémový panel',
      connection: label => `Spojení: ${label}`,
      recentActivity: 'Nedávná aktivita',
      viewAllLogs: 'Zobrazit všechny záznamy →',
      messagingPlatforms: 'Platformy pro zasílání zpráv',
      machineStatus: (machine, status) => `${machine} – stav: ${status}`,
      address: 'Adresa',
      cloudMachine: 'Stroj Hermes Cloud',
      deviceActions: device => `Podrobnosti a akce zařízení: ${device}`,
      expandAgentsFor: device => `Rozbalit agenty pro ${device}`,
      collapseAgentsFor: device => `Sbalit agenty pro ${device}`,
      openInSettings: 'Otevřít v nastavení',
      ordering: 'Pořadí',
      troubleshootConnection: 'Řešit problémy s připojením',
      viewActivity: 'Zobrazit činnost',
      reconnectDevice: 'Znovu připojit toto zařízení',
      checkAgain: 'Znovu ověřit',
      switchToMachine: 'Přepnout na tento gateway',
      machineSettings: 'Gatewaye',
      restartTitle: 'Provést restart gateway?',
      restartBody: 'Tahy běžící na tomto gatewayi se zastaví. Za několik sekund se obnoví a sám se znovu připojí.'
    },
    approvalMode: {
      perProfile: 'Pro každý profil',
      perProfileDescription:
        'Režimy schválení se nastavují pro každý profil zvlášť. Otevřete bota nebo profil a jeho režim změňte.',
      title: 'Režim schválení',
      ariaLabel: mode => `Režim schválení: ${mode}`,
      manual: 'Ruční',
      manualDescription: 'Ptát se před akcemi vyžadujícími schválení',
      smart: 'Chytré',
      smartDescription: 'Automaticky posuzovat akce a ptát se, když je to potřeba',
      off: 'Vypnuto',
      offDescription: 'Spouštět bez výzev ke schválení',
      unread: 'Neznámé',
      unreadDescription: 'Tento agent teď není připojený, takže jeho režim schvalování zatím nelze zjistit.',
      managedDescription:
        'Režim nastavil správce nebo správce balíčků, který nainstaloval Hermes. Tady ho proto nelze změnit.',
      notSaved: 'Nový režim se nepodařilo uložit do nastavení tohoto agenta.',
      yoloDescription:
        'V tomto chatu je zapnutý režim YOLO, takže se nevyžaduje schválení. Vypnete ho příkazem /yolo v chatu. Níže uvedený režim platí pro ostatní chaty tohoto agenta.',
      unchangedTitle: 'Režim schvalování se nezměnil',
      unchangedMessage: mode => `Požadovaná změna se neprojevila. Režim schvalování zůstává nastavený na „${mode}“.`,
      updateFailed: mode => `Režim schvalování zůstává nastavený na „${mode}“`
    },
    statusbar: {
      unknown: 'neznámý',
      restart: 'restartovat',
      update: 'aktualizovat',
      updateInProgress: 'Aktualizace',
      commitsBehind: (count, branch) =>
        `Větev ${branch} je o ${count} ${count === 1 ? 'commit' : count >= 2 && count <= 4 ? 'commity' : 'commitů'} pozadu`,
      releaseAvailable: tag => `Je dostupná verze ${tag}.`,
      desktopVersion: version => `Hermes Desktop v${version}`,
      backendVersion: version => `backend v${version}`,
      clientLabel: version => `klient v${version}`,
      connectionSsh: host => `SSH: ${host}`,
      connectionRemote: host => `Vzdálené: ${host}`,
      connectionCloud: host => `Cloud: ${host}`,
      connectionCloudTooltip: host => `Hermes Cloud · ${host}`,
      connectionSshTooltip: host => `SSH · ${host}`,
      connectionRemoteTooltip: host => `Vzdálené · ${host}`,
      backendLabel: version => `backend v${version}`,
      commit: sha => `commit ${sha}`,
      branch: branch => `větev ${branch}`,
      closeCommandCenter: 'Zavřít centrum příkazů',
      openCommandCenter: 'Otevřít centrum příkazů',
      showTerminal: 'Zobrazit terminál',
      promptCache: {
        live: 'Cache živá',
        cold: 'Cache studená',
        liveTitle: until =>
          `Cache promptu je živá do ${until} — další zpráva ji využije, takže stojí méně a začne rychleji`,
        coldTitle: 'Cache promptu je studená — další zpráva celý prompt zpracuje znovu za plnou cenu',
        toggle: 'Cache promptu',
        unknown: 'Cache',
        unknownTitle: 'Tato trasa neuvádí, jak dlouho její cache promptu vydrží — otevřete pro poslední neúspěch cache',
        missHeading: 'Poslední neúspěch cache',
        missNone: 'V tomto chatu zatím žádný neúspěch cache.',
        missReplyUnreported: 'Nejnovější odpověď nehlásila čtení z cache.',
        missUnreported: 'Tento poskytovatel nehlásí čtení z cache, takže neúspěch nelze zjistit.',
        missCounts: (expected, surprises) => `Očekávané přestavby: ${expected} · neočekávané neúspěchy: ${surprises}`,
        missLastTokens: (read, written) => `Přečteno ${read} · zapsáno ${written} tokenů (nahlásil poskytovatel)`,
        missWriteUnknown: 'nenahlášeno',
        missWritten: tokens => `${tokens} tokenů zapsaných kvůli neočekávaným neúspěchům (nahlásil poskytovatel)`,
        missRecached: tokens => `~${tokens} tokenů nepřečteno z cache (odhad Hermesu)`,
        scopeMain: 'Rozsah: tento chat. Udržovací požadavky se nepočítají.',
        scopeChild: 'Rozsah: tento subagent. Udržovací požadavky se nepočítají.',
        missChildren: (expected, surprises) => `Subagenti: ${expected} očekávaných · ${surprises} neočekávaných`,
        missCause: {
          compaction: 'komprimace',
          route_change: 'přepnutí modelu nebo trasy',
          new_session: 'nový chat',
          tools_changed: 'změna seznamu nástrojů',
          system_changed: 'změna systémového promptu',
          history_changed: 'starší zprávy se změnily',
          effort_changed: 'změna úsilí uvažování',
          thinking_changed: 'změna režimu přemýšlení',
          expired: 'cache vypršela',
          upstream_changed: 'obsloužil ji jiný upstream',
          scope_changed: 'změna rozsahu cache',
          unexplained: 'na straně Hermese se nic nezměnilo'
        },
        missConfidence: {
          expected: 'očekávané',
          likely: 'pravděpodobné',
          possible: 'možné',
          unknown: 'příčina neznámá'
        }
      },
      hideTerminal: 'Skrýt terminál',
      gateway: 'Gateway',
      backend: 'Backend',
      messagingStopped: 'zprávy zastaveny',
      messagingDegraded: name => `${name} mimo provoz`,
      gatewayReady: 'připraveno',
      gatewayNeedsSetup: 'vyžaduje nastavení',
      gatewayUnavailable: 'inference není dostupná',
      gatewayChecking: 'kontrola',
      gatewayConnecting: 'připojování',
      gatewayOffline: 'offline',
      gatewayRestarting: 'restartování…',
      gatewayTitle: 'Gateway',
      customizeTitle: 'Zobrazit ve stavové liště',
      hideStatusbar: 'Skrýt stavovou lištu',
      resetStatusbar: 'Obnovit výchozí hodnoty',
      toggleApprovalMode: 'Schválení',
      toggleBackendVersion: 'Verze backend',
      toggleCacheHitRate: 'Úspěšnost mezipaměti',
      toggleCommandCenter: 'Centrum příkazů',
      toggleContextUsage: 'Měřič využití kontextu',
      toggleRunningTimer: 'Časovač tahu',
      toggleSessionTimer: 'Časovač relace',
      toggleTerminal: 'Terminál',
      toggleTokensPerSecond: 'Tokeny za sekundu',
      toggleVersion: 'Verze a aktualizace',
      toggleFreeTier: 'Bezplatná úroveň',
      toggleWorkspace: 'Pracovní prostor',
      moreProjects: 'Další projekty',
      cacheHitRateTitle:
        'Úspěšnost mezipaměti promptů v této relaci — tokeny z mezipaměti stojí méně, takže vyšší hodnota je levnější',
      tokensPerSecondTitle: 'Výstupní tokeny za sekundu, průměr z posledních 10 volání modelu',
      togglePlanUsage: 'Využití tarifu',
      planUsageTitle: (used, resetsIn) =>
        `${used} z využití vašeho tarifu vyčerpáno${resetsIn ? ` · obnoví se za ${resetsIn}` : ''} · otevřít Fakturaci`,
      agents: 'Agenti',
      closeAgents: 'Zavřít agenty',
      openAgents: 'Otevřít agenty',
      subagents: count => `${count} ${count === 1 ? 'subagent' : count >= 2 && count <= 4 ? 'subagenti' : 'subagentů'}`,
      failed: count => `${count} selhalo`,
      running: count => `Probíhá: ${count}`,
      cron: 'Cron',
      openCron: 'Otevřít úlohy cron',
      webhooks: 'Webhooky',
      openWebhooks: 'Otevřít webhooky',
      starmap: 'Graf paměti',
      openStarmap: 'Otevřít graf paměti',
      turnRunning: 'Probíhá',
      contextUsage: 'Použití kontextu',
      compressions: count => `Komprese: ${count}`,
      systemResources: {
        title: 'Zdroje systému',
        loading: 'Zdroje...',
        gpuUtilization: 'Využití GPU',
        gpuMemory: 'Paměť GPU',
        ram: 'RAM',
        unifiedNote: 'Sjednocená paměť — GPU a systém sdílejí tento prostor.',
        toggle: 'Zdroje systému'
      },
      contextUsagePanel: {
        allowance: {
          failed: when => `Využití se nepodařilo obnovit (další pokus ${when})`,
          freshChat: 'Sdílí ho každý chat na tomto tarifu. Nový chat uvolní kontext, ne limit tarifu.',
          lastRead: ago => `Naposledy načteno ${ago}, není to živé.`,
          resetsIn: when => `obnoví se za ${when}`,
          throttled: when => `Čtení využití je omezené (další pokus ${when})`,
          title: 'Limit tarifu',
          unavailable: 'Využití teď není k dispozici',
          used: percent => `využito ${percent}`
        },
        categories: {
          conversation: 'Konverzace',
          mcp: 'MCP',
          memory: 'Paměť',
          rules: 'Pravidla',
          skills: 'Dovednosti',
          subagent_definitions: 'Definice subagentů',
          system_prompt: 'Systémové zadání',
          tool_definitions: 'Definice nástrojů'
        },
        compact: {
          action: 'Komprimovat konverzaci',
          busyHint: 'Nejprve dokončete nebo zastavte aktuální odpověď',
          confirm: 'Komprimovat',
          hint: 'Shrne starší kontext, aby se uvolnilo místo. Pokračujte ve stejné konverzaci.',
          question: 'Zkomprimovat tento chat do souhrnu?',
          questionNamed: title => `Zkomprimovat „${title}“ do souhrnu?`,
          working: 'Komprimuji…'
        },
        empty: 'Zatím žádná kontextová data',
        loading: 'Načítám rozpis…',
        percentFull: percent => `${percent} % zaplněno`,
        title: 'Použití kontextu',
        tokenSummary: (used, max) => `${used} / ${max} tokenů`
      },
      focusedSince: 'Aktivní od',
      focusedSinceTitle: 'Doba od aktivace tohoto chatu — nejde o dobu, po kterou běží tah',
      yoloOn:
        'YOLO je zapnuto — nebezpečné příkazy se schvalují automaticky. Shift+kliknutí přepne nastavení globálně.',
      yoloOff: 'YOLO je vypnuto. Shift+kliknutí přepne nastavení globálně.',
      modelNone: 'žádný',
      noModel: 'žádný model',
      switchModel: 'Přepnout model',
      openModelPicker: 'Otevřít výběr modelu',
      modelPinned: 'připnuto vámi; nové chaty použijí tento model místo výchozího modelu v Nastavení',
      modelTitle: (provider, model) => `Model · ${provider}: ${model}`,
      providerModelTitle: (provider, model) => `${provider} · ${model}`
    }
  },
  rightSidebar: {
    terminalReadOnly: 'Výstup pouze pro čtení',
    terminalReadOnlyHelp:
      'Chcete-li odpovídat na výzvy, zastavte příkaz na pozadí a spusťte jej v novém terminálu. Nový terminál otevře samostatný shell; nepřipojuje se k tomuto procesu.',
    terminalOpenInteractive: 'Otevřít nový terminál',
    aria: 'Pravá boční lišta',
    panelsAria: 'Panely pravého postranního panelu',
    files: 'Souborový systém',
    terminal: 'Terminál',
    noFolderSelected: 'Žádná složka není vybrána',
    changeCwdTitle: 'Změnit pracovní adresář',
    remotePickerTitle: 'Vybrat vzdálenou složku',
    remotePickerDescription: 'Procházejte složky na připojeném backendu.',
    remotePickerSelect: 'Vybrat složku',
    remotePickerNewFolder: 'Nová složka',
    remotePickerFolderName: 'Název složky',
    remotePickerCreateFolder: 'Vytvořit složku',
    remotePickerInvalidFolderName: 'Zadejte jediný název složky bez lomítek.',
    remotePickerCreateFolderFailed: error => `Složku se nepodařilo vytvořit (${error}).`,
    folderTip: cwd => cwd,
    openFolder: 'Otevřít složku',
    refreshTree: 'Obnovit strom',
    collapseAll: 'Sbalit všechny složky',
    showIgnored: 'Zobrazit soubory ignorované Gitem',
    hideIgnored: 'Skrýt soubory ignorované Gitem',
    previewUnavailable: 'Náhled nedostupný',
    couldNotPreview: path => `Náhled ${path} se nepodařilo zobrazit`,
    noProjectTitle: 'Žádný projekt',
    noProjectBody: 'Otevřete projekt a procházejte jeho soubory a kontrolujte změny.',
    noProjectOpen: 'Žádný projekt není otevřen',
    noDiffs: 'Žádné rozdíly',
    unreadableTitle: 'Nečitelné',
    unreadableBody: error => `Nelze přečíst tuto složku (${error}).`,
    emptyTitle: 'Prázdné',
    emptyBody: 'Tahle složka je prázdná.',
    treeErrorTitle: 'Chyba stromu',
    treeErrorBody: 'Při vykreslování této složky došlo v souborovém stromu k chybě.',
    tryAgain: 'Zkusit znovu',
    loadingTree: 'Načítám strom souboru',
    loadingFiles: 'Načítám soubory',
    terminalHide: 'Skrýt terminál',
    terminalsAria: 'Terminály',
    terminalNew: 'Nový terminál',
    terminalCloseOthers: 'Zavřít ostatní',
    terminalCloseAll: 'Zavřít vše',
    terminalNewOn: 'Nový terminál na…',
    terminalGatewayRemoved: 'Odebraná brána',
    terminalGatewayRemovedBody:
      'Brána, na které tento terminál běžel, byla odebrána, takže se nedá znovu otevřít. Zavřete tuto kartu.',
    terminalGatewayNoShellBody:
      'Tato brána nemá přístup k shellu, takže terminál nelze znovu otevřít. Zavřete tuto kartu.',
    terminalGatewayTooOldBody:
      'Hermes na této gatewayi je pro vzdálené terminály příliš starý. Aktualizujte tam Hermes a pak otevřete nový terminál.',
    terminalGatewayUnresolvedBody:
      'Desktop nedokázal načíst uložené gatewaye, takže tento terminál zatím nelze otevřít. Otevře se, jakmile se načtou.',
    terminalDisconnectedBody: 'Terminál se odpojil. Stisknutím Enter spustíte nový shell; historie zůstane zachována.',
    terminalDropUploadFailed: name => `Soubor ${name} se nepodařilo nahrát`,
    terminalDropTooLargeTitle: 'Příliš velké pro nahrání',
    terminalDropTooLarge: (names, limit) => `Každý soubor může mít až ${limit}. Nenahráno: ${names}`,
    terminalDropControlTitle: 'Nevloženo do terminálu',
    terminalDropControl: paths => `Tyto názvy obsahují řídicí znaky, které shell provede jako klávesy: ${paths}`,
    terminalDropUnquotable: (shell, paths) => `Tyto názvy nelze v ${shell} bezpečně zapsat: ${paths}`,
    addToChat: 'Přidat do chatu'
  },
  preview: {
    tab: 'Náhled',
    pin: 'Připnout do pracovního prostoru',
    unpin: 'Odepnout z pracovního prostoru',
    closePane: 'Zavřít panel náhledu',
    loading: 'Načítání náhledu',
    unavailable: 'Náhled nedostupný',
    missingTarget: 'Tato cesta v tomto počítači neexistuje',
    missingTitle: 'Soubor již neexistuje',
    missingBody: label =>
      `${label} byl smazán, přesunut nebo bylo vymazáno jeho dočasné umístění. Tato karta se při dalším spuštění neobnoví.`,
    opening: 'Otevírám...',
    hide: 'Skrýt',
    openPreview: 'Otevřít náhled',
    openInBrowser: 'Otevřít v prohlížeči',
    openInExternal: 'Otevřít externě',
    popIn: 'Přesunout dovnitř',
    popOut: 'Přesunout ven',
    linkHint: '⌘/Ctrl-kliknutím otevřete panel náhledu',
    sourceLineTitle: 'Kliknutím vyberete · Shift+kliknutím rozšíříte · přetažením vložíte do editoru zprávy',
    source: 'ZDROJ',
    renderedPreview: 'NÁHLED',
    diff: 'ROZDÍL',
    unknownSize: 'neznámá velikost',
    binaryTitle: 'Tohle vypadá jako binární soubor.',
    binaryBody: label => `Náhled ${label} může zobrazit nečitelný text.`,
    largeTitle: 'Tento soubor je velký',
    largeBody: (label, size) => `${label} je ${size}. Velké soubory se mohou načítat chvíli.`,
    previewAnyway: 'Přesto zobrazit náhled',
    truncated: 'Náhled byl zkrácen kvůli limitu velikosti.',
    notUtf8: 'Soubor není v kódování UTF-8. Některé znaky proto nelze zobrazit a soubor je zde jen ke čtení.',
    noInlineTitle: 'Žádný inline náhled',
    noInlineBody: mimeType => `${mimeType || 'Tento typ souboru'} lze stále přiložit jako kontext.`,
    edit: 'Upravit',
    editing: 'Úprava',
    unsavedChanges: 'Neuložené změny',
    saveFailed: message => `Uložení se nezdařilo: ${message}`,
    saveScopeChanged: 'Chcete-li tento koncept uložit, přepněte se zpět na původní připojení a profil.',
    diskChangedTitle: 'Soubor změněn na disku',
    diskChangedBody:
      'Tento soubor se od otevření změnil. Chcete ho přepsat svou verzí, nebo zahodit úpravy a znovu ho načíst?',
    overwrite: 'Přepsat',
    discardReload: 'Zahodit a znovu načíst',
    console: {
      deselect: 'Zrušit výběr položky',
      select: 'Vybrat položku',
      copyFailed: 'Nelze kopírovat výstup konzole',
      copyEntry: 'Zkopírovat tuto položku',
      sendEntry: 'Odeslat tuto položku do chatu',
      messages: count => `Počet zpráv v konzoli: ${count}`,
      resize: 'Změnit velikost konzole náhledu',
      title: 'Konzole náhledu',
      selected: count => `Vybráno: ${count}`,
      sendToChat: 'Odeslat do chatu',
      copySelected: 'Kopírovat vybrané do schránky',
      copyAll: 'Zkopírovat vše do schránky',
      copy: 'Kopírovat',
      clear: 'Vymazat',
      empty: 'Zatím žádné zprávy konzole.',
      promptHeader: 'Konzole náhledu:',
      sentTitle: 'Odesláno do chatu',
      sentMessage: count =>
        `Přidáno ${count} ${count === 1 ? 'záznam' : count >= 2 && count <= 4 ? 'záznamy' : 'záznamů'} z logu do pole zprávy`
    },
    web: {
      embeddedPreviewHint: 'Některé weby blokují vložené náhledy. Otevřete původní stránku v panelu prohlížeče.',
      appFailedToBoot: 'Aplikace náhledu selhala při zavádění',
      serverNotFound: 'Server nenalezen',
      remoteLoopback:
        'Tato adresa odkazuje na počítač, na kterém běží agent, nikoli na tento počítač. Panel prohlížeče načítá stránky místně, takže vzdálený vývojový server potřebuje přesměrovaný port nebo dostupný název hostitele.',
      failedToLoad: 'Náhled selhal při načtení',
      tryAgain: 'Zkusit znovu',
      restarting: 'Hermes se restartuje...',
      askRestart: 'Požádejte Hermes o restart serveru',
      lookingRestart: taskId => `Hermes hledá náhledový server pro restart (${taskId})`,
      restartingTitle: 'Restartování serveru náhledu',
      restartingMessage: 'Hermes pracuje na pozadí. Průběh sledujte v konzoli náhledu.',
      startRestartFailed: message => `Nelze spustit restart serveru: ${message}`,
      restartFailed: 'Restart serveru selhal',
      hideConsole: 'Skrýt konzoli náhledu',
      showConsole: 'Zobrazit konzoli náhledu',
      hideDevTools: 'Skrýt DevTools náhledu',
      openDevTools: 'Otevřít DevTools náhledu',
      goBack: 'Zpět',
      goForward: 'Vpřed',
      reload: 'Znovu načíst stránku',
      address: 'Adresa',
      addressPlaceholder: 'Hledat nebo zadat adresu',
      blankPageBody: 'Zadejte výše adresu pro procházení, nebo požádejte Hermes o otevření stránky.',
      finishedRestarting: message => `Hermes dokončil restart serveru náhledu${message ? `: ${message}` : ''}`,
      failedRestarting: message => `Restart serveru selhal: ${message}`,
      unknownError: 'neznámá chyba',
      restartedTitle: 'Restartovaný náhledový server',
      reloadingNow: 'Náhled se nyní znovu načítá.',
      restartFailedTitle: 'Restart náhledu selhal',
      restartFailedMessage: 'Hermes nemohl server restartovat.',
      stillWorking:
        'Hermes stále funguje, ale výsledek restartu zatím nedorazil. Příkaz serveru může být spuštěn v popředí.',
      workspaceReloading: 'Pracovní prostor se změnil, náhled se znovu načítá',
      fileChanged: url => `Soubor se změnil, náhled se znovu načítá: ${url}`,
      filesChanged: (count, url) => `Počet změn v souborech: ${count}. Znovu se načítá náhled: ${url}`,
      watchFailed: message => `Nelze sledovat náhled souboru: ${message}`,
      moduleMimeDescription:
        'Modulové skripty se poskytují s nesprávným typem MIME. Obvykle to znamená, že server statických souborů vrací aplikaci Vite/React namísto vývojového serveru projektu.',
      loadFailedConsole: (code, message) => `Načtení selhalo${code ? ` (${code})` : ''}: ${message}`,
      unreachableDescription: 'Stránku náhledu se nepodařilo načíst.',
      openTarget: url => `Otevřít ${url}`,
      fallbackTitle: 'Náhled',
      annotate: 'Přidat poznámky',
      annotateOn: 'Ukončit přidávání poznámek',
      annotateNeedPage: 'Nejprve otevřete stránku v prohlížeči v aplikaci.',
      annotateFailed: 'Nelze spustit anotace',
      annotateLost:
        'Na stránce se nepodařilo určit polohu vybraného prvku, proto se komentář nepřidal. Zkuste vybrat něco vedle něj.',
      commenting: 'Komentář',
      addComments: count =>
        count === 1 ? 'Přidat 1 komentář' : `Přidat ${count} ${count >= 2 && count <= 4 ? 'komentáře' : 'komentářů'}`,
      commentPlaceholder: 'Přidat komentář...',
      commentTitle: n => `Komentář ${n}`,
      saveComment: 'Uložit',
      cancelComment: 'Zrušit komentář',
      vaultFill: 'Vyplnit uložené přihlášení',
      vaultTitle: site => `Uložená přihlášení pro ${site}`,
      vaultLoading: 'Načítání uložených přihlášení…',
      vaultEmpty: 'Pro tento web není uložené žádné přihlášení',
      vaultUnlock: name => `Odemknout ${name}`,
      vaultOpenSettings: 'Otevřít nastavení trezoru přihlašovacích údajů',
      vaultFilled: label => `Vyplněno ${label}. Zkontrolujte formulář a poté se přihlaste.`,
      vaultFillFailed: 'Přihlášení se nepodařilo vyplnit',
      vaultLoadFailed: 'Uložená přihlášení se nepodařilo načíst',
      vaultPageNotReady: 'Stránka se stále načítá. Zkuste to znovu, až se dokončí.',
      certificateBody: 'Na tomto počítači se nepodařilo ověřit identitu webu, proto se stránka neotevřela.',
      certificateLocalBody:
        'Tento počítač certifikátu nedůvěřuje. U serverů na vlastním počítači nebo v místní síti je to běžné. Stránku otevřete jen v případě, že server znáte. Výjimka platí do ukončení aplikace.',
      certificateOpenAnyway: 'Přesto otevřít',
      certificateTitle: 'Certifikát tohoto webu není důvěryhodný',
      clearRecentPages: 'Vymazat vše',
      recentPages: 'Nedávné stránky',
      removeRecentPage: page => `Odebrat ${page}`,
      resetZoom: percent => `Obnovit výchozí přiblížení (${percent} %)`,
      searchWeb: text => `Vyhledat „${text}“ na webu`,
      siteSignInBody: 'Tento web vyžaduje uživatelské jméno a heslo. Žádá o ně web, nikoli Hermes.',
      siteSignInPassword: 'Heslo',
      siteSignInRetry: 'Web zadané uživatelské jméno a heslo nepřijal. Zkuste to znovu.',
      siteSignInSubmit: 'Přihlásit se',
      siteSignInPopup: 'Žádost pochází z okna, které otevřela tato stránka.',
      leaveTitle: 'Opustit tuto stránku?',
      leaveAsk: {
        back: 'Při návratu na předchozí stránku můžete přijít o údaje zadané na této stránce.',
        close: 'Při zavření této karty můžete přijít o údaje zadané na této stránce.',
        forward: 'Při přechodu vpřed můžete přijít o údaje zadané na této stránce.',
        open: address => `Při otevření adresy ${address} můžete přijít o údaje zadané na této stránce.`,
        reload: 'Při opětovném načtení této stránky můžete přijít o údaje, které jste na ní zadali.'
      },
      leaveConfirm: 'Opustit stránku',
      leaveGone: 'Cílová stránka už není v historii této karty, proto zůstáváte na původní stránce.',
      leaveStay: 'Zůstat',
      permissionAsk: {
        camera: 'Tento web chce používat vaši kameru.',
        microphone: 'Tento web chce používat váš mikrofon.',
        both: 'Tento web chce používat vaši kameru a mikrofon.'
      },
      permissionAllow: 'Povolit',
      permissionBlock: 'Blokovat',
      permissionLasts: 'Povolení pro tento web platí do ukončení aplikace.',
      permissionSystemRefused:
        'Tento počítač nedovoluje Hermesu používat kameru nebo mikrofon. Povolte přístup v systémovém nastavení soukromí a pak stránku načtěte znovu.',
      captureAway: {
        camera: site => `${site} může používat vaši kameru`,
        microphone: site => `${site} může používat váš mikrofon`,
        both: site => `${site} může používat vaši kameru a mikrofon`
      },
      captureShow: 'Zobrazit stránku',
      captureEnd: 'Zastavit',
      captureStop: {
        camera: 'Tato stránka může používat vaši kameru. Kliknutím přístup ukončíte a stránku znovu načtete.',
        microphone: 'Tato stránka může používat váš mikrofon. Kliknutím přístup ukončíte a stránku znovu načtete.',
        both: 'Tato stránka může používat vaši kameru a mikrofon. Kliknutím přístup ukončíte a stránku znovu načtete.'
      },
      siteSignInTitle: 'Přihlášení k tomuto webu',
      siteSignInUser: 'Uživatelské jméno',
      stopLoading: 'Zastavit načítání',
      zoom: 'Přiblížení',
      zoomIn: 'Přiblížit',
      zoomOut: 'Oddálit'
    },
    reportExport: {
      button: 'Exportovat',
      tip: 'Exportovat tuto zprávu jako Markdown, Word nebo PDF',
      title: 'Exportovat tuto verzi',
      snapshotNote: 'Exportuje text zobrazený zde do složky vedle souboru.',
      checking: 'Zjišťuji, co tento počítač umí exportovat…',
      formats: {
        md: 'Markdown (.md)',
        docx: 'Word (.docx)',
        pdf: 'PDF (.pdf)'
      },
      reasons: {
        documents_env_missing: 'Potřebuje prostředí documents. Požádejte Hermese, aby ho nastavil.',
        python_docx_missing: 'python-docx není nainstalovaný',
        needs_word: 'Potřebuje export do Wordu, který není dostupný',
        libreoffice_missing: 'LibreOffice není nainstalovaný',
        remote_workspace: 'Tento soubor je na SSH workspace; export běží na počítači, kde běží Hermes',
        not_written: 'Export tento formát nevytvořil'
      },
      unsupported: 'Tento backend neumí exportovat zprávy. Aktualizujte Hermese, aby to šlo.',
      preflightFailed: 'Nepodařilo se ověřit, které formáty jsou dostupné',
      exportAction: count =>
        `Exportovat ${count} ${count === 1 ? 'formát' : count >= 2 && count <= 4 ? 'formáty' : 'formátů'}`,
      exporting: 'Exportuji…',
      doneTitle: 'Zpráva exportována',
      doneMessage: (files, folder) => `${files} v ${folder}`,
      skipped: items => `Neexportováno: ${items}`,
      unverified: formats => `Odkazy nebo citace se nezachovaly v: ${formats}`,
      openPdf: 'Otevřít PDF',
      openCopy: 'Otevřít kopii',
      showInFolder: 'Zobrazit ve složce',
      failedTitle: 'Export selhal'
    },
    versionHistory: {
      restore: 'Obnovit tuto verzi',
      restoring: 'Obnovuji…',
      emptyBody:
        'Hermes před úpravou souboru ukládá jeho aktuální verzi. Tento soubor zatím není v žádném kontrolním bodě.',
      unsaved: 'V náhledu souboru máte neuložené změny. Před obnovením verze je uložte nebo zrušte.',
      saveCopy: 'Uložit kopii',
      copySaved: when => `Kopie byla uložena. Datum původní verze: ${when}.`,
      copyFailed: reason => `Kopii se nepodařilo uložit. ${reason}`,
      loadFailed: reason => `Verze se nepodařilo načíst: ${reason}`,
      loading: 'Načítám verze…',
      restoreFailed: reason => `Soubor se nepodařilo obnovit. ${reason}`,
      beforeRestore: 'Před obnovením',
      noSessionTitle: 'Nejprve otevřete konverzaci',
      unavailable: 'Náhled této verze nelze zobrazit.',
      emptyTitle: 'Zatím žádné uložené verze',
      changes: 'Změny',
      conflict:
        'Od otevření porovnání se soubor změnil, takže se nic neobnovilo. Zkontrolujte aktualizované porovnání a zkuste soubor obnovit znovu.',
      disabledBody:
        'V části Nastavení → Bezpečnost zapněte Kontrolní body. Hermes pak před každou úpravou souboru uloží jeho aktuální verzi.',
      title: 'Historie verzí',
      beforeCommand: command => `Před spuštěním příkazu: ${command}`,
      sandboxBody:
        'V této konverzaci se pracuje v kontejneru nebo přes SSH. Hermes uchovává verze jen pro složky na počítači, na kterém sám běží.',
      changesHint: 'Při obnovení se zelené řádky vrátí a červené zmizí.',
      openSettings: 'Otevřít nastavení kontrolních bodů',
      previewFile: 'Zobrazit náhled souboru',
      same: 'Shoduje se s aktuálním obsahem souboru.',
      unsupportedBody:
        'Tato konverzace běží ve starší verzi Hermesu. Po aktualizaci budete moct zobrazovat a obnovovat verze souborů.',
      noSessionBody: 'Uložené verze zobrazíte tak, že otevřete konverzaci ve stejné složce projektu.',
      sandboxTitle: 'Pro tuto složku nejsou k dispozici žádné verze',
      disabledTitle: 'Kontrolní body jsou vypnuté',
      retry: 'Zkusit znovu',
      current: 'Aktuální',
      beforeEdit: 'Před úpravou souboru',
      restored: when => `Obnovila se verze uložená ${when}.`,
      confirmTitle: name => `Obnovit soubor „${name}“?`,
      confirmBody: when =>
        `Aktuální obsah souboru nahradí verze uložená ${when}. Ostatní soubory i tato konverzace zůstanou beze změny.`,
      unsupportedTitle: 'Historie verzí zde není dostupná'
    },
    diskChangedKeepBoth:
      'Během vašich úprav tento soubor změnil také Hermes nebo jiný program. Úpravy se týkají různých míst, takže je možné zachovat obě změny.',
    keepBoth: 'Zachovat obě změny'
  },
  interfaceMode: {
    title: 'Režim rozhraní',
    hint: 'Mění pouze zobrazení, nikoli schopnosti Hermesu.',
    sessionNote:
      'Nastaveno jednoduchým režimem. Změna zde platí pro tuto relaci; přepnutím na Pokročilý ji nastavíte trvale.',
    simple: {
      label: 'Jednoduchý',
      description: 'Pro konverzaci s Hermesem. Postranní panel a chat; bez panelů terminálu, souborů a rozdílů.'
    },
    advanced: {
      label: 'Pokročilé',
      description: 'Pro vývojáře. Terminál, soubory, rozdíly, stavový řádek a rozvržení podle vašeho nastavení.'
    },
    actions: {
      switchToAdvanced: 'Přepnout do pokročilého režimu',
      switchToSimple: 'Přepnout do jednoduchého režimu',
      currentlySimple: 'Aktuálně jednoduchý',
      currentlyAdvanced: 'Aktuálně pokročilý'
    }
  },
  zones: {
    showTabStrip: 'Zobrazit karty',
    hideTabStrip: 'Skrýt karty',
    showStripTab: title => `Zobrazit ${title}`,
    hideStripTab: title => `Skrýt ${title}`,
    zoneMenuLabel: title => `Možnosti zóny pro ${title}`,
    lastTabKeptTitle: 'Poslední karta zůstane',
    resizePanes: 'Změnit velikost panelů',
    closePane: 'Zavřít panel a ponechat karty',
    lastTabKeptBody:
      'Tato zóna potřebuje alespoň jednu viditelnou kartu. Nejprve zobrazte jinou kartu nebo sbalte celý postranní panel.',
    toggleStripTab: title => `Přepnout kartu ${title}`,
    minimize: 'Minimalizovat',
    restore: 'Obnovit',
    closeRunningTitle: 'Zavřít aktivní kartu?',
    closeRunningBody:
      'Tento chat stále pracuje nebo čeká na váš vstup. Zavřením karty jej pouze skryjete — relace si zachová průběh a lze ji znovu otevřít z postranního panelu.',
    closeRunningConfirm: 'Zavřít kartu',
    reload: 'Znovu načíst',
    closeOthers: 'Zavřít ostatní',
    closeToRight: 'Zavřít karty napravo',
    closeAll: 'Zavřít vše',
    newSessionTab: 'Nová karta relace',
    newTab: 'Nová karta',
    pluginDisabled: pluginId => `Plugin „${pluginId}“ byl zakázán`,
    pluginDisabledBody: 'Panel obnovíte opětovným zapnutím pluginu v Schopnosti → Pluginy.',
    missingPane: paneId => `Chybí panel: ${paneId}`,
    editTitle: 'Rozložení',
    editHint: 'Vyberte rozložení nebo přetáhněte panely mezi zónami.',
    reset: 'Obnovit',
    templates: 'Šablony',
    custom: 'Vlastní',
    newGridLayout: 'Nové uspořádání mřížky',
    saveCurrentAs: 'Uložit aktuální uspořádání jako šablonu',
    nameLayoutPlaceholder: 'Pojmenujte toto rozložení…',
    deletePreset: name => `Smazat ${name}`,
    zoneEditorTitle: 'Editor zón',
    editorHintPre: 'klikněte na rozdělení · ',
    editorHintPost:
      ' překlopí čáru · přetažením přes zóny pro sloučení · přetažením sdílených hran pro změnu velikosti',
    templateColumns: 'Sloupce',
    templateRows: 'Řádky',
    templateGrid: 'Mřížka',
    templatePriority: 'Priorita',
    zoneTag: index => `Oblast ${index}`,
    mergeZones: count => `Sloučit zóny (${count})`,
    customZoneName: count => `Vlastní ${count}-zónové rozložení`,
    layoutNamePlaceholder: fallback => `Název rozložení (${fallback})`,
    saveApply: 'Uložit & použít',
    notExpressible: 'Toto uspořádání je propletené (pinwheel) — zatím ho nelze vyjádřit jako vnořená rozdělení.',
    zoneCount: count => `Počet zón: ${count}`,
    tabCount: count => `${count} ${count === 1 ? 'karta' : count >= 2 && count <= 4 ? 'karty' : 'karet'}`,
    tabActions: title => `Akce pro ${title}`
  },
  contextMenu: {
    link: {
      openInApp: 'Otevřít v prohlížeči v aplikaci',
      openExternal: 'Otevřít v externím prohlížeči',
      copyUrl: 'Kopírovat URL',
      copyResolvedUrl: 'Kopírovat vyřešené URL'
    },
    image: {
      copyImage: 'Kopírovat obrázek',
      copyImageAddress: 'Kopírovat adresu obrázku',
      saveImageAs: 'Uložit obrázek jako...'
    },
    edit: {
      cut: 'Vyjmout',
      paste: 'Vložit',
      selectAll: 'Vybrat vše',
      addToDictionary: 'Přidat do slovníku'
    },
    page: {
      copyPageUrl: 'Kopírovat stránku URL',
      inspectElement: 'Prohlédněte si prvek'
    }
  },
  assistant: {
    thread: {
      loadingSession: 'Načítání relace',
      showEarlier: 'Zobrazit dřívější zprávy',
      showNewer: 'Zobrazit novější zprávy',
      loadingResponse: 'Hermes načítá odpověď',
      loadingLocalModel: model => `Načítání modelu ${model} do paměti`,
      processingPrompt: 'Zpracování zadání',
      waitingForModel: model => `Čeká se na ${model}`,
      waitingForResponse: 'Čeká se na odpověď',
      waitingForNetwork: host =>
        `Čeká se na síť: k serveru ${host} se nelze připojit. Po obnovení spojení bude Hermes automaticky pokračovat. Pro ukončení stiskněte „Zastavit“.`,
      waitingSlowModel: model => `Čeká se na ${model} · trvá to déle než obvykle`,
      waitingSlowResponse: 'Trvá to déle než obvykle',
      stillThinking: 'Stále přemýšlí',
      reviewingToolOutput: 'Kontrola výstupu nástroje',
      continuingWithModel: model => `Pokračuje se s ${model}`,
      resumeWhenBackgroundDone: count =>
        count === 1
          ? 'Bude pokračovat, až bude úloha na pozadí dokončená'
          : `Bude pokračovat, až skončí ${count} ${count >= 2 && count <= 4 ? 'úlohy' : 'úloh'} na pozadí`,
      thinking: 'Přemýšlení',
      thought: 'Myšlenka',
      thoughtBriefly: 'Krátké zamyšlení',
      thoughtFor: duration => `Doba přemýšlení: ${duration}`,
      worked: 'Hotovo',
      workedFor: duration => `Pracoval ${duration}`,
      work: {
        authorized: name => `Autorizováno: ${name}`,
        checkedConnections: 'Připojení zkontrolována',
        checking: 'Kontroluje se',
        complete: 'Dokončeno',
        connected: name => (name ? `Připojeno: ${name}` : 'Připojeno'),
        couldNotConnect: name => (name ? `Nepodařilo se připojit: ${name}` : 'Nepodařilo se připojit'),
        disabled: name => `Vypnuto: ${name}`,
        dispatched: 'Odesláno',
        enabled: name => `Zapnuto: ${name}`,
        failed: 'Selhalo',
        installed: name => `Nainstalováno: ${name}`,
        openTask: goal => `Otevřít ${goal} v novém okně`,
        reconnected: name => `Připojeno znovu: ${name}`,
        removed: name => `Odebráno: ${name}`,
        renamed: name => `Přejmenováno: ${name}`,
        skipped: name => (name ? `Přeskočeno: ${name}` : 'Přeskočeno'),
        tasksComplete: count =>
          `${count} ${count === 1 ? 'úloha dokončena' : count >= 2 && count <= 4 ? 'úlohy dokončeny' : 'úloh dokončeno'}`,
        tasksFinished: (done, total) => `Dokončené úlohy: ${done} z ${total}`
      },
      turnDuration: duration => `Tento tah trval ${duration}`,
      reviewGroup: count => `Recenze sebezdokonalování: ${count}`,
      today: time => `Dnes, ${time}`,
      yesterday: time => `Včera, ${time}`,
      copy: 'Kopírovat',
      refresh: 'Obnovit',
      moreActions: 'Další akce',
      branchNewChat: 'Odvětvit do nového chatu',
      react: 'Reagovat',
      reply: 'Odpovědět',
      replyingTo: author => `Odpověď pro ${author}`,
      replyTargetUser: 'Vy',
      replyTargetAgent: 'Hermes',
      cancelReply: 'Zrušit odpověď',
      dismissError: 'Skrýt chybu',
      responseContinuing: 'Pokračuje…',
      responseStopped: 'Odpověď zastavena',
      contentRefusedNotice: 'Tuto zprávu odmítl bezpečnostní filtr modelu — zkuste jiný dotaz.',
      failedTurnRetry: {
        before: 'Váš požadavek nebyl zpracován. ',
        action: 'Odeslat požadavek znovu',
        after: ' pokud to ještě chcete provést.'
      },
      errorUpgradePlan: 'Zvýšit tarif',
      errorChooseCompressionModel: 'Vyberte kompresní model',
      errorDataPolicyFreeModel: {
        title: 'Bezplatné modely nemohou číst tento chat',
        body: 'Tento chat obsahuje výsledek z připojené aplikace a bezplatné modely mohou trénovat na vašich datech. Zvyšte tarif, nebo začněte nový chat bez tohoto výsledku.'
      },
      errorLayers: {
        auth: 'Problém s přihlášením',
        billing: 'Nedostatek kreditů',
        disk: 'Disk plný',
        endpoint: 'K serveru modelu se nelze připojit',
        gateway: 'Zprávu se nepodařilo odeslat',
        generic: 'Hermes nemohl dokončit odpověď',
        provider: 'Služba AI vrátila chybu',
        runtime: 'V Hermesu došlo k problému',
        streaming: 'Odpověď byla přerušena'
      },
      errorLayerBodies: {
        auth: 'Služba AI odmítla přihlášení. Zkontrolujte údaje poskytovatele a zprávu odešlete znovu.',
        billing:
          'Na účtu tohoto poskytovatele nezbývají kredity. Doplňte je nebo změňte poskytovatele a zprávu odešlete znovu.',
        disk: 'Disk je plný, takže Hermes nemohl konverzaci uložit. Uvolněte místo a akci opakujte.',
        endpoint: 'Hermes se nemůže připojit k vlastnímu serveru modelu. Ověřte, že běží, a zprávu odešlete znovu.',
        gateway:
          'Při zahájení odpovědi došlo v Hermesu k internímu problému. Zprávu odešlete znovu; pokud se to opakuje, odešlete diagnostiku.',
        generic: 'Během odpovídání Hermesu došlo k chybě. Zkuste to znovu; pokud se opakuje, zkopírujte podrobnosti.',
        provider: 'Služba AI nemohla požadavek dokončit. Za chvíli akci opakujte nebo změňte poskytovatele.',
        runtime:
          'Při zahájení odpovědi došlo v Hermesu k internímu problému. Zprávu odešlete znovu; pokud se to opakuje, odešlete diagnostiku.',
        streaming: 'Připojení se přerušilo před dokončením odpovědi. Odešlete požadavek znovu.'
      },
      errorCodes: {
        compression_deferred: {
          title: 'Nejdřív je potřeba shrnout tento chat',
          body: 'Než může Hermes odpovědět, musí dlouhý chat zkrátit. Nic se neztratí. Za chvíli zprávu pošlete znovu.',
          bodyNoRetry: 'Některé nástroje už se mohly spustit. Než budete pokračovat, zkontrolujte jejich výsledky.'
        },
        auth: {
          title: provider => `${provider} odmítl váš API klíč`,
          body: () => 'Uložený klíč API je neplatný nebo byl zrušen. Aktualizujte ho a zprávu odešlete znovu.'
        },
        auth_permanent: {
          title: provider => `${provider} odmítl váš API klíč`,
          body: () => 'Uložený klíč API je neplatný nebo byl zrušen. Aktualizujte ho a zprávu odešlete znovu.'
        },
        billing: {
          title: provider => `Na ${provider} došly kredity`,
          body: provider => `Doplňte kredity, abyste mohli na ${provider} dál používat placené modely.`
        },
        rate_limit: {
          title: provider => `${provider} je nyní vytížený`,
          body: provider => `Dosáhli jste limitu požadavků ${provider}. Chvíli počkejte a zkuste to znovu.`
        },
        upstream_rate_limit: {
          title: (_provider, model) => `${model ? model : 'Tento model'} je nyní vytížený`,
          body: (provider, model) =>
            `${model ? model : 'Tento model'} je omezený na straně ${provider}, ne na vašem účtu. Za chvíli to zkuste znovu.`
        },
        overloaded: {
          title: provider => `${provider} je nyní vytížený`,
          body: provider => `${provider} je přetížený a tento požadavek nepřijal. Za chvíli to zkuste znovu.`
        },
        server_error: {
          title: provider => `${provider} má potíže`,
          body: provider => `${provider} vrátil chybu serveru. Za chvíli to zkuste znovu.`
        },
        timeout: {
          title: provider => `${provider} není dostupný`,
          body: provider => `Hermes se k ${provider} nedostal. Zkontrolujte připojení a zkuste to znovu.`
        },
        stream_drop: {
          title: 'Odpověď byla přerušena',
          body: 'Připojení se přerušilo před dokončením odpovědi. Odešlete požadavek znovu.'
        },
        no_reply: {
          title: 'Odpověď nedorazila',
          body: 'Hermes tento tah dokončil, ale do tohoto okna nedorazila žádná odpověď. Zkuste to znovu.'
        },
        upstream_blocked: {
          title: provider => `${provider} tento požadavek zablokoval`,
          body: provider =>
            `Firewall před ${provider} požadavek odmítl, dřív než dorazil k modelu. Změňte poskytovatele, nebo pro něj nastavte vlastní User-Agent.`
        },
        ssl_cert_verification: {
          title: provider => `Připojení k ${provider} nelze ověřit`,
          body: provider =>
            `Zabezpečené připojení k ${provider} zablokovala proxy nebo zastaralé úložiště certifikátů. V návodu k nastavení najdete, jak to opravit.`
        },
        context_overflow: {
          title: 'Tento chat je příliš dlouhý',
          body: (_provider, model) =>
            `Konverzace se už nevejde do kontextového okna ${model ? model : 'modelu'}. Zkomprimujte ji, abyste mohli pokračovat.`
        },
        payload_too_large: {
          title: 'Tato zpráva je příliš velká',
          body: provider =>
            `Požadavek včetně příloh přesahuje velikostní limit ${provider}. Zkomprimujte konverzaci nebo odeberte přílohy.`
        },
        model_not_found: {
          title: (_provider, model) => `${model ? model : 'Tento model'} není dostupný`,
          body: (provider, model) =>
            `${provider} nenabízí ${model ? model : 'tento model'} pro váš účet. Vyberte jiný model.`
        },
        provider_policy_blocked: {
          title: (provider, model) => `Nastavení ${provider} blokuje ${model ? model : 'tento model'}`,
          body: provider =>
            `Nastavení soukromí vašeho účtu ${provider} vylučuje všechny koncové body pro tento model. Změňte je na ${provider}, nebo vyberte jiný model.`
        },
        data_policy_denied: {
          title: 'Tento chat potřebuje model, který netrénuje na vašich datech',
          body: (provider, model) =>
            `Tento chat obsahuje výsledek z připojené aplikace. ${model || 'Tento model'} u ${provider} může trénovat na vašich datech, a proto ho Hermes neodeslal. Zvolte model, který to nedělá, nebo začněte nový chat.`
        },
        content_policy_blocked: {
          title: provider => `${provider} tuto zprávu odmítl`,
          body: provider => `Bezpečnostní filtr ${provider} tuto zprávu odmítl. Upravte ji a odešlete znovu.`
        },
        format_error: {
          title: provider => `${provider} tento požadavek odmítl`,
          body: provider =>
            `${provider} nepřijal strukturu této konverzace. Změňte poskytovatele, nebo pokud se to opakuje, spusťte nový chat.`
        },
        truncated: {
          title: 'Odpověď byla zkrácena',
          body: (_provider, model) =>
            `${model ? model : 'Model'} skončil před dokončením odpovědi. Pokračujte, odkud přestal.`
        },
        invalid_response: {
          title: 'Odpověď se nepodařilo přečíst',
          body: provider => `${provider} vrátil prázdnou nebo poškozenou odpověď. Za chvíli to zkuste znovu.`
        },
        empty_response: {
          title: 'Odpověď nepřišla',
          body: provider => `${provider} na tuto zprávu nic nevrátil. Za chvíli akci opakujte.`
        },
        loop_error: {
          title: 'Hermes nemohl tento krok dokončit',
          body: 'Při zpracování odpovědi se něco pokazilo. Zkuste to znovu; pokud se to opakuje, odešlete diagnostiku z podrobností.'
        },
        SESSION_OWNER_BUSY: {
          title: 'Hermes je v tomto chatu zaneprázdněn',
          body: 'V tomto chatu právě běží jiný tah a vaše zpráva se do jeho fronty nevešla. Nic se neodeslalo. Zkuste to znovu, až tah skončí.'
        },
        cron_session_read_only: {
          title: 'Tento chat patří naplánované úloze',
          body: 'Spouští jen tuto úlohu, takže se vaše zpráva nespustila. Pošlete ji v novém chatu.'
        },
        session_read_only: {
          title: 'Tento chat je jen pro čtení',
          body: 'Je to uložená historie, kterou Hermes umí zobrazit, ale ne pokračovat v ní, proto se vaše zpráva nespustila. Odešlete ji v novém chatu.'
        },
        workspace_unavailable: {
          title: 'Složka tohoto chatu už neexistuje',
          body: 'Složka, ve které tento chat pracuje, byla přesunuta nebo smazána, proto se vaše zpráva nespustila. Složku obnovte, nebo chatu přiřaďte jinou pomocí Přesunout do projektu a zkuste to znovu.'
        },
        launch_credentials_unavailable: {
          title: 'API klíč tohoto chatu se změnil',
          body: 'Tento chat se spustil s API klíčem, který se mezitím změnil nebo byl odebrán, proto se vaše zpráva neodeslala. Otevřený chat nikdy sám nepřejde na jiný klíč. Spusťte novou relaci, aby se použil váš aktuální klíč.'
        },
        local_runtime_unavailable: {
          title: 'Lokální server modelu není dostupný',
          body: 'Lokální server modelu zatím neodpovídá: možná se ještě spouští. Zkuste to za chvíli znovu, nebo přepněte na jiný model.',
          bodyNoRetry:
            'Lokální server modelu je vypnutý. Spusťte ho v aplikaci Hermes pro počítač nebo příkazem `hermes model` v terminálu, případně přepněte na jiný model.'
        },
        SESSION_OWNER_UNCONFIRMED: {
          title: 'Vaše zpráva už může být ve frontě',
          body: 'Brána včas nepotvrdila vaši zprávu. Pokud se zařadila do fronty, spustí se, jakmile předchozí tah skončí nebo se vyřeší. Než ji pošlete znovu, zkontrolujte chat.'
        },
        agent_init_failed: {
          title: 'Chat se nepodařilo spustit',
          body: provider =>
            `Hermes se k ${provider} pro tento chat nepřipojil. Zkuste to znovu; pokud se to opakuje, zkontrolujte poskytovatele v Nastavení.`
        },
        SESSION_NOT_OWNED: {
          title: 'Chat je otevřen jinde',
          body: 'Tento chat je otevřený v jiném okně nebo terminálu Hermesu. Spusťte zde nový chat, nebo jej tam nejdřív zavřete.'
        },
        disk_full: {
          title: 'Disk je plný',
          body: 'Hermes nemohl tuto konverzaci uložit. Uvolněte místo a zkuste to znovu.'
        },
        free_tier_disabled: {
          title: 'Přihlaste se a pokračujte v chatu',
          body: 'Chcete-li pokračovat, přihlaste se bezplatným účtem Nous.'
        },
        free_tier_rate_limited: {
          title: 'Bezplatný limit vyčerpán',
          body: 'Limit se brzy obnoví. Bezplatným přihlášením k Nous získáte vyšší limit.'
        },
        free_tier_at_capacity: {
          title: 'Bezplatný tarif je vytížený',
          body: 'Bezplatným přihlášením přeskočíte frontu, případně to zkuste za chvíli.'
        },
        free_tier_model_not_free: {
          title: 'Tento model vyžaduje přihlášení',
          body: 'Hermes zatím používá bezplatný model. Přihlášením k Nous zdarma získáte další modely.'
        },
        free_tier_route: {
          title: 'Bezplatný model není dostupný',
          body: 'Přihlaste se bezplatným účtem Nous nebo zkontrolujte nastavení NOUS_INFERENCE_BASE_URL.'
        },
        free_tier_outage: {
          title: 'Bezplatný model má potíže',
          body: 'Za minutu zkuste zprávu odeslat znovu.'
        },
        free_tier_refused: {
          title: 'Přihlaste se a pokračujte v chatu',
          body: 'Přihlášení účtem Nous je zdarma.'
        },
        usage_window: {
          title: 'Zahrnuté využití je vyčerpané',
          body: 'Zahrnuté využití vašeho tarifu je vyčerpané do obnovení limitu. Chcete-li pokračovat, přidejte kredity v /billing topup.'
        }
      },
      errorAuthKinds: {
        api_key: {
          title: provider => `${provider} odmítl váš API klíč`,
          body: () => 'Uložený klíč API je neplatný nebo byl zrušen. Aktualizujte ho a zprávu odešlete znovu.'
        },
        oauth: { title: provider => `Přihlaste se znovu k ${provider}` }
      },
      errorDetails: 'Zobrazit podrobnosti chyby',
      errorHideDetails: 'Skrýt podrobnosti chyby',
      errorDetailsCopy: 'Kopírovat podrobnosti',
      errorCopyRaw: 'Kopírovat chybu',
      errorContinue: 'Pokračovat',
      errorOpenProviderSettings: provider => `Otevřít nastavení ${provider}`,
      errorOpenSetupGuide: 'Otevřít návod k nastavení',
      errorSetupGuideLink: 'Návod k nastavení',
      errorOpenModelSettings: 'Otevřít nastavení modelů',
      errorStartNewChatLink: 'Spustit nový chat',
      errorChooseModelLink: 'Vybrat jiný model',
      errorRetryAtResetShort: time => `Zkusit znovu ${time}`,
      errorRateLimitResetBody: (provider, time) => `Dosáhli jste limitu ${provider}. Obnoví se ${time}.`,
      errorRateLimitQuotaTitle: provider => `Dosažen limit využití ${provider}`,
      errorRateLimitQuotaResetBody: provider => `Limit využití ${provider} se obnovil. Zkuste to odeslat znovu.`,
      errorResolvedNote: title => `${title} · Vyřešeno, pozdější odpověď prošla.`,
      errorGenericProvider: 'Služba AI',
      errorToastTitle: 'Hermes nemohl dokončit odpověď',
      errorRetry: 'Zkusit znovu',
      errorRetryScheduled: (time, wait) => `Další pokus v ${time} — za ${wait}`,
      errorRetryScheduledCancel: 'Zrušit',
      errorStartNewSession: 'Spustit novou relaci',
      errorSwitchProvider: 'Přepnout poskytovatele',
      errorChooseModel: 'Vybrat model',
      errorSwitchToModel: (model, note) => (note ? `Přepnout na ${model} (${note})` : `Přepnout na ${model}`),
      errorSwitchModelFailed: 'Model se nepodařilo přepnout',
      errorUseCredits: 'Zapnout Pokračovat z kreditů',
      errorUseCreditsFailed: 'Pokračovat z kreditů se nepodařilo zapnout',
      errorAddCredits: 'Přidat kredity',
      errorOpenBillingSettings: 'Otevřít nastavení fakturace',
      errorCompressConversation: 'Komprimovat konverzaci',
      errorCompressFailed: 'Konverzaci se nepodařilo komprimovat',
      errorOpenHermesFolder: 'Otevřít složku Hermesu',
      errorOpenHermesFolderFailed: 'Složku Hermesu se nepodařilo otevřít',
      errorUpdateApiKey: 'Aktualizovat API klíč',
      errorSignInAgain: provider => `Znovu se přihlásit k ${provider}`,
      errorSignInFreeTier: 'Přihlásit se účtem Nous',
      errorConnectProvider: 'Použijte jiného poskytovatele',
      errorOauthExpired: provider =>
        `Platnost přihlášení k ${provider} vypršela nebo bylo zrušeno. Přihlaste se znovu, ať můžete pokračovat v chatu.`,
      errorOpenLogs: 'Otevřít protokoly',
      errorOpenLogsFailed: 'Nelze otevřít složku záznamů',
      errorOpenDesktopLogs: 'Otevřít protokoly aplikace Desktop',
      errorSendDiagnostics: 'Odeslat diagnostiku',
      filesChanged: count => (count === 1 ? 'Změněn 1 soubor' : `Změněné soubory: ${count}`),
      reviewChanges: 'Zkontrolovat',
      readAloudFailed: 'Předčítání se nezdařilo',
      saidAloud: 'Vysloveno nahlas',
      youSaid: 'Vaše zpráva:',
      preparingAudio: 'Příprava zvuku…',
      stopReading: 'Ukončit předčítání',
      readAloud: 'Přečíst nahlas',
      copyFullResponse: 'Kopírovat celou odpověď',
      readAloudFullResponseHint: 'Shift+klik: přečíst celou odpověď',
      editMessage: 'Upravit zprávu',
      expandMessage: 'Rozbalit zprávu',
      pinPrompts: 'Připnout prompty',
      unpinPrompts: 'Zrušit připnutí promptů',
      scrollToBottom: 'Přejít dolů',
      stop: 'Zastavit',
      restorePrevious: 'Obnovit předchozí kontrolní bod',
      restoreCheckpoint: 'Obnovit kontrolní bod',
      restoreFromHere: 'Obnovit kontrolní bod a znovu spustit od tohoto zadání',
      restoreTitle: 'Obnovit tento kontrolní bod?',
      restoreBody: 'Vše za tímto zadáním se z konverzace odstraní a zadání se od tohoto místa spustí znovu.',
      restoreConfirm: 'Obnovit a spustit znovu',
      restoreNext: 'Obnovit další kontrolní bod',
      goForward: 'Přejít vpřed',
      sendEdited: 'Odeslat upravenou zprávu',
      attachingFile: 'Připojování…',
      errorProviderMissing: {
        action: 'Připojit poskytovatele',
        body: 'Připojte poskytovatele a pak zprávu odešlete znovu.',
        title: 'Zatím není připojen žádný poskytovatel AI'
      },
      finishingUp: 'Dokončuji'
    },
    approval: {
      gatewayDisconnected:
        'Hermes je nyní offline. Příkaz stále čeká na vaše rozhodnutí až do vypršení časového limitu schválení. Znovu se připojte a odpověď odešlete.',
      sendFailed: 'Odpověď se nepodařilo odeslat',
      reconnect: 'Znovu připojit',
      timedOutSystemLine:
        'Vypršel časový limit schválení — příkaz nebyl spuštěn. Požádejte Hermes o nový pokus nebo zvyšte limit v Nastavení → Bezpečnost → Časový limit schválení.',
      openSafetySettings: 'Otevřít nastavení bezpečnosti',
      run: 'Spustit',
      command: 'Příkaz',
      commandDetails: 'Podrobnosti příkazu',
      moreOptions: 'Další možnosti schválení',
      allowSession: 'Povolit pro tuto relaci',
      alwaysAllowMenu: 'Vždy povolit…',
      jumpToApproval: 'Je vyžadováno schválení',
      reject: 'Odmítnout',
      alwaysTitle: 'Vždy povolit tento příkaz?',
      alwaysDescription: pattern =>
        `Vzor „${pattern}“ se přidá do trvalého seznamu povolených příkazů (~/.hermes/config.yaml). Hermes se už nebude ptát na podobné příkazy — ani v této, ani v žádné budoucí relaci.`,
      alwaysAllow: 'Vždy povolit',
      deny: 'Zamítnout',
      allow: 'Povolit',
      allowHint: 'Dokud nebude sandbox vypnutý',
      denyReason: 'Důvod zamítnutí',
      denyReasonPlaceholder: 'Sdělte Hermesovi důvod (nepovinné)',
      access: {
        title: 'Přístup ke složce',
        readOnly: 'Pouze pro čtení',
        readWrite: 'Čtení i zápis',
        timedOut: folder =>
          `Požadavek vypršel — přístup ke složce ${folder} nebyl udělen. Požádejte Hermes o nový pokus.`,
        alwaysTitle: 'Vždy povolit tuto složku?',
        alwaysDescription: 'Složka se přidá do sandboxu tohoto profilu. Hermes se na ni už v žádném chatu nebude ptát.'
      },
      network: {
        title: 'Přístup k webu',
        timedOut: site => `Požadavek vypršel — přístup k ${site} nebyl udělen. Požádejte Hermes o nový pokus.`,
        alwaysTitle: 'Vždy povolit tento web?',
        alwaysDescription:
          'Web se přidá do povolených webů tohoto profilu. Hermes se na něj už v žádném chatu nebude ptát.'
      },
      effect: {
        sendsTo: 'Odesílá na',
        draftFor: 'Návrh pro',
        draftNotSent: 'Uloženo jako návrh. Nic se neodešle.',
        deletesIn: 'Maže v',
        actsAs: 'Jedná jako',
        accountUnknown: 'přihlášený účet (známý až po prvním volání této aplikace)',
        undoable: 'Lze vrátit zpět.',
        notUndoable: 'Nelze vrátit zpět.',
        recipientsUnread: 'příjemce Hermes nečte',
        undoUnknown: 'Hermes nedokáže říct, jestli to lze vrátit zpět.',
        unread: 'Hermes nečte'
      },
      device: {
        badge: 'Váš počítač',
        badgeHint: 'Toto běželo na vašem počítači, ne tam, kde běží agent.',
        askTitle: (agent, machine) => `Může ${agent} na ${machine} používat tento počítač?`,
        askBody:
          'Může zde spouštět příkazy, upravovat soubory a používat aplikace, přes vaše obvyklé schvalování příkazů. „Nepovolit“ to pro daného agenta vypne; zapnout to zase můžete na jeho stránce.',
        allow: 'Povolit',
        deny: 'Nepovolit',
        askFailed: 'Vaši odpověď se nepodařilo uložit',
        askBodyUnsaved:
          'Na tomto zařízení může spouštět příkazy, upravovat soubory a používat aplikace. Příkazy budete schvalovat jako obvykle. Vaše volba se neuloží: „Povolit“ platí pro tento chat, „Nepovolit“ jen pro tuto žádost.'
      },
      fileEdit: {
        title: 'Povolit tuto změnu souboru?',
        partial: 'Změna je příliš dlouhá, proto se její prostřední část nezobrazuje.'
      },
      schedule: {
        title: 'Naplánovat tuto úlohu?',
        allowSession: 'Povolit pro tento chat',
        alwaysAllowMenu: 'Vždy povolit nové úlohy…',
        alwaysTitle: 'Vždy povolit nové úlohy?',
        alwaysDescription:
          'Úlohy, které Hermes navrhne a které posílají zprávy jen vám, se uloží bez předchozího dotazu. Úlohy, které zveřejňují kamkoli jinam, a každá změna úlohy se stále nejprve zeptá. Chcete-li být znovu dotazováni, odeberte cron_create ze seznamu command_allowlist v config.yaml.',
        timedOutSystemLine:
          'Vypršel časový limit schválení — úloha nebyla vytvořena. Požádejte Hermes o nový pokus nebo zvyšte limit v Nastavení → Bezpečnost → Časový limit schválení.',
        editTitle: 'Změnit tuto úlohu?',
        editTimedOutSystemLine:
          'Vypršel časový limit schválení — úloha nebyla změněna. Požádejte Hermes o nový pokus nebo zvyšte limit v Nastavení → Bezpečnost → Časový limit schválení.',
        batchTitle: 'Naplánovat tyto úlohy?',
        batchSelected: (kept, total) => `${kept} z ${total} vybráno`,
        batchNone: 'Vyberte alespoň jednu úlohu, kterou chcete povolit',
        savedJob: name => `Uloženo „${name}“`,
        undo: 'Zpět',
        undone: 'Odebráno',
        undoFailed: 'Nepodařilo se odebrat'
      },
      runsOn: {
        device: 'Běží na vašem počítači',
        deviceHint:
          'Přes tuto aplikaci, mimo počítač nebo sandbox, kde běží agent. Schvalte jen to, co chcete na tomto počítači udělat.',
        ssh: 'Běží na SSH hostiteli agenta',
        docker: 'Běží v Docker kontejneru agenta',
        sandbox: 'Běží v cloudovém sandboxu agenta',
        other: name => `Běží v prostředí agenta ${name}`,
        agentHint: 'Připojené soubory mohou být ovlivněny.'
      },
      boundary: {
        hostLabel: 'Kde',
        toolHost: 'Hostitel nástrojů agenta',
        device: 'Váš počítač',
        availabilityLabel: 'Dostupné',
        availability: {
          verified: 'Právě ověřeno',
          configured: 'Nastaveno, zatím neověřeno',
          unavailable: 'Nedostupné',
          unknown: 'Neznámé'
        },
        unavailableNotice: 'Teď není dostupné. Tento příkaz se nespustí a Hermes ho nespustí ani nikde jinde.',
        filesLabel: 'Soubory',
        files: {
          host: 'Celý ten hostitel',
          device: 'Celý váš počítač',
          unknown: 'Nenahlášeno'
        },
        filesNone: 'Žádné složky nejsou připojené',
        filesMore: count => `+${count} dalších`,
        hostAccess: 'přístup k hostiteli zapnut',
        networkLabel: 'Síť',
        network: {
          unrestricted: 'Bez limitu sandboxu',
          on: 'Zapnuto',
          off: 'Vypnuto',
          unknown: 'Nenahlášeno'
        },
        source: {
          verified: 'ověřeno',
          configured: 'nastaveno',
          unknown: 'neznámé'
        }
      },
      alreadyAnswered: 'Na žádost už někdo odpověděl. Vaše volba nebyla potvrzena.',
      permanentUnconfirmed: 'Na žádost už někdo odpověděl. Trvalý přístup nebyl potvrzen.',
      spend: {
        timedOutSystemLine:
          'Čas na schválení vypršel. Vytváření videa se nespustilo a nic se vám neúčtovalo. Pokud o video stále stojíte, požádejte Hermes o nový pokus.',
        title: 'Vytvořit toto video za poplatek?'
      }
    },
    clarify: {
      notReady: 'Požadavek na upřesnění ještě není připraven',
      gatewayDisconnected: 'Hermes je nyní offline. Znovu se připojte a odpověď odešlete.',
      sendFailed: 'Odpověď se nepodařilo odeslat',
      loadingQuestion: 'Načítání otázky…',
      other: 'Jiná odpověď (napište vlastní)',
      placeholder: 'Napište odpověď…',
      skip: 'Přeskočit',
      skipped: 'Přeskočeno',
      noAnswer: 'Žádná odpověď',
      confirmAndContinueLabel: 'Potvrdit a pokračovat',
      singleSelectHint: 'Vyberte jednu',
      multiSelectHint: 'Vyberte vše, co platí',
      oneQuestion: '1 otázka',
      questionProgress: (answered, total) => `Zodpovězeno ${answered} z ${total}`,
      notDelivered:
        'Tato otázka se do aplikace nedostala, takže na ni zde nelze odpovědět. Stiskněte Zastavit pro ukončení tahu a odpovězte v chatu.',
      alreadyClosed:
        'Otázka už byla uzavřená, takže Hermes možná vaši odpověď nezohlednil. Pokud je stále důležitá, pošlete ji jako zprávu.'
    },
    themePicker: {
      accent: 'Barva zvýraznění',
      layout: 'Rozvržení',
      mode: 'Vzhled',
      customColor: 'Vlastní barva',
      themeAccent: 'Výchozí motiv',
      basic: 'Základní',
      basicDetail: 'Na povídání s Hermes.',
      elite: 'Elitní',
      eliteDetail: 'Pro vývojáře: terminál, soubory, diffy.',
      noPick: 'Nevybráno'
    },
    catalogInstall: {
      preparing: 'Příprava instalace…',
      install: 'Nainstalovat',
      advanced: 'Pokročilé',
      skip: 'Přeskočit',
      installing: 'Instalování…',
      installed: 'Nainstalované',
      notInstalled: 'Nenainstalováno',
      failed: 'Selhalo',
      showNames: 'zobrazit názvy',
      hideNames: 'skrýt názvy',
      skill: name => `dovednost ${name}`,
      kind: { plugin: 'plugin', skill: 'dovednost' },
      tier: {
        official: 'oficiální',
        verified: 'Ověřeno',
        community: 'komunita'
      },
      targetProfile: profile => `Nainstaluje se do profilu ${profile}`,
      sendFailed: 'Odpověď se nepodařilo odeslat. Zkuste to znovu.',
      commitLabel: 'Commit',
      subdirLabel: 'Složka',
      securityHeading: 'Zabezpečení',
      scan: {
        passed: 'Kontrola prošla',
        warnings: 'Kontrola našla varování',
        failed: 'Kontrola selhala'
      },
      requirementsLabel: 'Vyžaduje',
      requiresHermes: range => `Hermes ${range}`,
      envVar: name => `proměnná prostředí ${name}`,
      credentialsHeading: 'Přihlašovací údaje',
      phase: {
        downloading: 'Stahování…',
        python_packages: 'Instalace balíčků Pythonu…',
        loading_tools: 'Načítání jejích nástrojů…'
      },
      serverNotConnected: (server, reason) => `MCP server ${server} není připojen${reason ? `: ${reason}` : ''}`,
      notEnabled: 'Nainstalováno, ale není zapnuto',
      missingEnv: names => `Pro dokončení nastavení vyplňte ${names}`,
      alreadyInstalled: 'Už je nainstalováno; ponecháno beze změny'
    },
    mcpSetup: {
      signInGatewayOld:
        'Na druhém počítači běží příliš stará verze Hermesu, takže odtud nelze přihlášení dokončit. Aktualizujte ji a zkuste to znovu.',
      signInNoAddress:
        'Počítač, na kterém běží Hermes, nemá veřejnou webovou adresu. Přihlašovací stránka vás proto nemůže přesměrovat zpět do tohoto prohlížeče. Nastavte na daném počítači webapp.public_url nebo se přihlaste v aplikaci Hermes Desktop.',
      signInDeclined: 'Přihlášení bylo v prohlížeči zamítnuto.',
      signInTimedOut: 'Čas na dokončení přihlášení vypršel.',
      installTitle: 'Přidat servery MCP',
      updateTitle: 'Aktualizace MCP serverů',
      enableTitle: 'Povolit servery MCP',
      disableTitle: 'Vypnutí MCP serverů',
      removeTitle: 'Odebrání MCP serverů',
      authorizeTitle: 'Autorizovat servery MCP',
      installAction: 'Nainstalovat',
      updateAction: 'Aktualizovat',
      enableAction: 'Povolit',
      disableAction: 'Vypnout',
      removeAction: 'Odebrat',
      authorizeAction: 'Autorizovat',
      installed: server => `${server} byl nainstalován`,
      updated: server => `Aktualizováno: ${server}`,
      enabled: server => `${server} byl povolen`,
      disabled: server => `Vypnuto: ${server}`,
      removed: server => `Odebráno: ${server}`,
      authorized: server => `${server} byl autorizován`,
      failed: server => `Nastavení serveru ${server} se nezdařilo`,
      toolCount: count => `${count} ${count === 1 ? 'nástroj' : count >= 2 && count <= 4 ? 'nástroje' : 'nástrojů'}`,
      launchCommand: target => `Spouští: ${target}`,
      launchRemote: target => `Připojuje se k: ${target}`,
      launchPrevious: target => `Dříve: ${target}`,
      launchEnv: keys => `Env: ${keys}`,
      launchCwd: dir => `Pracovní adresář: ${dir}`,
      envRequired: 'Nejprve vyplňte požadované údaje',
      sendFailed: 'Nelze odeslat odpověď nastavení MCP',
      reloadFailed: 'Server byl uložen, ale opětovné načtení nástrojů MCP se nezdařilo. Načtou se v příští relaci.',
      gatewayDisconnected: 'Hermes je nyní offline. Znovu se připojte a odpověď odešlete.'
    },
    tool: {
      copyCode: 'Kopírovat kód',
      renderingImage: 'Vykreslování obrázku',
      copyOutput: 'Kopírovat výstup',
      copyCommand: 'Kopírovat příkaz',
      copyContent: 'Kopírovat obsah',
      copyUrl: 'Kopírovat URL',
      copyResults: 'Kopírovat výsledky',
      copyQuery: 'Kopírovat dotaz',
      copyFile: 'Kopírovat soubor',
      copyPath: 'Kopírovat cestu',
      failedCalls: count => (count === 1 ? `Selhalo ${count} volání nástroje` : `Neúspěšná volání nástrojů: ${count}`),
      notRecordedCalls: count =>
        count === 1
          ? `Ještě 1 volání nástroje nebylo zaznamenáno`
          : `Ještě ${count} ${count >= 2 && count <= 4 ? 'volání nástrojů se nezaznamenala' : 'volání nástrojů se nezaznamenalo'}`,
      skillActivity: {
        loading: 'Načítání dovednosti',
        loaded: 'Dovednost načtena',
        loadFailed: 'Dovednost se nepodařilo načíst',
        readingResource: 'Čtení zdroje dovednosti',
        readResource: 'Zdroj dovednosti přečten',
        resourceFailed: 'Zdroj dovednosti se nepodařilo přečíst',
        listing: 'Vypisování dovedností',
        listed: 'Dovednosti vypsány',
        listFailed: 'Dovednosti se nepodařilo vypsat',
        unavailable: 'Výsledek dovednosti není dostupný'
      },
      outputAlt: 'Výstup nástroje',
      rawResponse: 'Nezpracovaná odpověď',
      copyActivity: 'Kopírovat činnost',
      recoveredOne: 'Obnoveno po 1 neúspěšném kroku',
      recoveredMany: count => `Obnoveno po ${count} neúspěšných krocích`,
      failedOne: '1 krok selhal',
      failedMany: count => `Počet neúspěšných kroků: ${count}`,
      statusRunning: 'Probíhá',
      delegateDone: (done, total) => `${done} z ${total} hotovo`,
      delegateRunning: count => `${count} běží`,
      delegateWaiting: count => `${count} čeká`,
      delegateCancelled: count => `${count} zrušeno`,
      statusError: 'Chyba',
      statusRecovered: 'Obnoveno',
      statusDone: 'Hotovo',
      resultUnavailable: 'Výsledek není dostupný',
      resultInterrupted: 'Přerušeno',
      connectorOutcome: {
        unknown: 'Výsledek neznámý',
        unknownDetail:
          'Nepřišla žádná odpověď, takže k tomu v aplikaci už mohlo dojít. Pokud to tam něco změní, před dalším pokusem to zkontrolujte.'
      },
      memoryWriteNoted: 'Zápis paměti zaznamenán',
      previewSummary: size => `Zobrazen náhled (celkem ${size})`,
      previewSummaryUnknown: 'Zobrazen náhled',
      showAllOutput: 'Zobrazit vše',
      loadingFullOutput: 'Načítání…',
      loadFullOutputFailed: 'Úplný výstup se nepodařilo načíst',
      retryLoadFullOutput: 'Zkusit znovu',
      actions: {
        read: 'Přečteno',
        reading: 'Čtení',
        opened: 'Otevřeno',
        opening: 'Otevření',
        failedToOpen: 'Nepodařilo se otevřít',
        searched: 'Prohledáno',
        searching: 'Vyhledávání',
        ran: 'Spuštěno',
        running: 'Probíhá',
        ranCode: 'Kód byl spuštěn',
        runningCode: 'Spouštění kódu',
        blocked: 'Zablokováno'
      },
      prefixes: { browser: 'Prohlížeč', web: 'Web' },
      titleTemplates: {
        actionCommand: (action, command) => `${action} ${command}`,
        actionQuoted: (action, value) => `${action} “${value}”`,
        actionTarget: (action, target) => `${action} ${target}`,
        prefixedDone: (prefix, action) => `${prefix} ${action}`,
        runningPrefixedTool: (prefix, action) => `${prefix} – ${action.toLowerCase()} probíhá`,
        runningTool: action => `${action} – probíhá`
      },
      cronRow: {
        savedNotScheduled: 'Uloženo, ale nenaplánováno',
        running: 'Plánuje se úloha',
        leftOut: name => `Vynecháno „${name}“`,
        leftOutUnnamed: 'Vynechána úloha',
        proposed: name => `Navrženo „${name}“`,
        proposedUnnamed: 'Navržena úloha',
        done: {
          create: name => `Naplánováno „${name}“`,
          update: name => `Aktualizováno „${name}“`,
          remove: name => `Odebráno „${name}“`,
          pause: name => `Pozastaveno „${name}“`,
          resume: name => `Obnoveno „${name}“`
        },
        unnamed: {
          create: 'Naplánována úloha',
          update: 'Aktualizována úloha',
          remove: 'Odebrána úloha',
          pause: 'Pozastavena úloha',
          resume: 'Obnovena úloha'
        }
      },
      titles: {
        browser_click: {
          done: 'Kliknuto na prvek stránky',
          pending: 'Kliknutí na prvek stránky',
          pendingAction: 'Kliknutí'
        },
        browser_fill: {
          done: 'Pole formuláře bylo vyplněno',
          pending: 'Vyplňování pole formuláře',
          pendingAction: 'Vyplňování'
        },
        browser_navigate: {
          done: 'Stránka otevřena',
          pending: 'Otevírání stránky',
          pendingAction: 'Otevírání'
        },
        browser_snapshot: {
          done: 'Snímek stránky pořízen',
          pending: 'Pořizování snímku stránky',
          pendingAction: 'Pořizování'
        },
        browser_take_screenshot: {
          done: 'Snímek obrazovky pořízen',
          pending: 'Pořizování snímku obrazovky',
          pendingAction: 'Pořizování'
        },
        browser_type: {
          done: 'Text zadán na stránce',
          pending: 'Zadávání textu na stránce',
          pendingAction: 'Psaní'
        },
        clarify: {
          done: 'Položil otázku',
          pending: 'Položit otázku',
          pendingAction: 'Ptám se'
        },
        cronjob: {
          done: 'Naplánovaná úloha',
          pending: 'Plánování úlohy',
          pendingAction: 'Plánování'
        },
        edit_file: {
          done: 'Soubor upraven',
          pending: 'Editace souboru',
          pendingAction: 'Úprava'
        },
        execute_code: {
          done: 'Kód byl spuštěn',
          pending: 'Spouštění kódu',
          pendingAction: 'Spouštění'
        },
        image_generate: {
          done: 'Generovaný obrázek',
          failed: 'Obrázek se nepodařilo vygenerovat',
          pending: 'Generování obrazu',
          pendingAction: 'Generování'
        },
        list_files: {
          done: 'Vypsané soubory',
          pending: 'Vypisování souborů',
          pendingAction: 'Seznam'
        },
        memory: {
          done: 'Uloženo do paměti',
          pending: 'Ukládání do paměti',
          pendingAction: 'Ukládání'
        },
        patch: {
          done: 'Soubor upraven',
          pending: 'Úprava souboru',
          pendingAction: 'Úprava'
        },
        read_file: {
          done: 'Soubor přečten',
          pending: 'Čtení souboru',
          pendingAction: 'Čtení'
        },
        search_files: {
          done: 'Prohledané soubory',
          pending: 'Vyhledávání souborů',
          pendingAction: 'Hledám'
        },
        session_search_recall: {
          done: 'Historie relace prohledána',
          pending: 'Prohledávání historie relace',
          pendingAction: 'Vyhledávání'
        },
        terminal: {
          done: 'Příkaz spuštěn',
          pending: 'Spouštění příkazu',
          pendingAction: 'Spouštění'
        },
        todo: {
          done: 'Aktualizované úkoly',
          pending: 'Aktualizace úkolů',
          pendingAction: 'Aktualizace'
        },
        vision_analyze: {
          done: 'Analyzovaný obrázek',
          pending: 'Analýza obrazu',
          pendingAction: 'Analýza'
        },
        web_extract: {
          done: 'Webová stránka přečtena',
          pending: 'Čtení webové stránky',
          pendingAction: 'Čtení'
        },
        web_search: {
          done: 'Web prohledán',
          pending: 'Hledám web',
          pendingAction: 'Hledám'
        },
        write_file: {
          done: 'Soubor upraven',
          pending: 'Editace souboru',
          pendingAction: 'Úprava'
        }
      },
      copyInput: 'Kopírovat vstup',
      drafting: {
        browser: 'Připravuji akci v prohlížeči…',
        command: 'Píšu příkaz…',
        delegate: 'Připravuji úlohu…',
        edit: 'Připravuji úpravu…',
        lookup: 'Připravuji vyhledání souboru…',
        other: 'Připravuji volání nástroje…',
        page: 'Připravuji otevření stránky…',
        search: 'Připravuji vyhledávání…'
      },
      inputLabel: 'Vstup',
      inputTruncated: (shown, total) =>
        `… (zobrazeno ${shown} z ${total} znaků – celý obsah získáte volbou „Kopírovat vstup“)`,
      noOutput: 'Bez výstupu.',
      outputLabel: 'Výstup',
      usedIntegration: service => `Použito: ${service}`,
      usedIntegrationsMore: (first, second, extra) => `Použito: ${first}, ${second} a další (${extra})`,
      usedIntegrationsTwo: (first, second) => `Použito: ${first} a ${second}`,
      usingIntegration: service => `Používám ${service}`,
      nativeTitles: {
        delegate_task: {
          done: 'Úloha předána',
          pending: 'Předávám úlohu'
        },
        desktop_project: {
          done: 'Pracovní prostor aktualizován',
          pending: 'Aktualizuji pracovní prostor'
        },
        kanban_attach: {
          done: 'Soubor přiložen k úloze',
          pending: 'Přikládám soubor k úloze'
        },
        kanban_attach_url: {
          done: 'Odkaz přiložen k úloze',
          pending: 'Přikládám odkaz k úloze'
        },
        kanban_attachments: {
          done: 'Přílohy úlohy zkontrolovány',
          pending: 'Kontroluji přílohy úlohy'
        },
        kanban_block: {
          done: 'Úloha zablokována',
          pending: 'Blokuji úlohu'
        },
        kanban_comment: {
          done: 'Komentář k úloze přidán',
          pending: 'Přidávám komentář k úloze'
        },
        kanban_complete: {
          done: 'Úloha dokončena',
          pending: 'Dokončuji úlohu'
        },
        kanban_create: {
          done: 'Úloha vytvořena',
          pending: 'Vytvářím úlohu'
        },
        kanban_heartbeat: {
          done: 'Průběh úlohy aktualizován',
          pending: 'Aktualizuji průběh úlohy'
        },
        kanban_link: {
          done: 'Úlohy propojeny',
          pending: 'Propojuji úlohy'
        },
        kanban_list: {
          done: 'Úlohy zkontrolovány',
          pending: 'Kontroluji úlohy'
        },
        kanban_request_changes: {
          done: 'Vyžádány změny úlohy',
          pending: 'Žádám o změny úlohy'
        },
        kanban_request_review: {
          done: 'Vyžádána kontrola úlohy',
          pending: 'Žádám o kontrolu úlohy'
        },
        kanban_schedule: {
          done: 'Úloha naplánována',
          pending: 'Plánuji úlohu'
        },
        kanban_show: {
          done: 'Úloha otevřena',
          pending: 'Otevírám úlohu'
        },
        kanban_unblock: {
          done: 'Úloha odblokována',
          pending: 'Odblokovávám úlohu'
        },
        manage_connections: {
          done: 'Připojení zkontrolována',
          pending: 'Kontroluji připojení'
        },
        session_search: {
          done: 'Dřívější chaty prohledány',
          pending: 'Prohledávám dřívější chaty'
        },
        skill_manage: {
          done: 'Dovednost aktualizována',
          pending: 'Aktualizuji dovednost'
        },
        skill_view: {
          done: 'Dovednost načtena',
          pending: 'Načítám dovednost'
        },
        skills_list: {
          done: 'Dovednosti zkontrolovány',
          pending: 'Kontroluji dovednosti'
        }
      }
    }
  },
  prompts: {
    gatewayDisconnected: 'Hermes je nyní offline. Znovu jej připojte a zprávu odešlete.',
    reconnect: 'Znovu připojit',
    sudoSendFailed: 'Nelze poslat heslo sudo',
    sudoRequestClosed: 'Příkaz přestal čekat na heslo. Spusťte jej znovu.',
    secretSendFailed: 'Nelze poslat tajemství',
    sudoTitle: 'Heslo správce',
    sudoDesc:
      'Před zadáním hesla sudo příkaz zkontrolujte. Heslo se odešle agentovi, který příkaz spouští, a pro tuto relaci se uloží do mezipaměti.',
    sudoCommandUnavailable: 'Agent příkaz neposkytl. Pokud jej nemůžete ověřit v konverzaci, akci zrušte.',
    sudoInstallDesc:
      'Hermes potřebuje vaše heslo sudo k instalaci balíčků obrazovky bota (TigerVNC + Xfce) na hostiteli brány. Heslo se odešle pouze tomuto hostiteli.',
    sudoPlaceholder: 'heslo sudo',
    secretTitle: 'Potřebné tajemství',
    secretDesc: 'K pokračování potřebuje Hermes přihlašovací údaje.',
    secretPlaceholder: 'tajná hodnota',
    vaultUnlockSendFailed: 'Hlavní heslo se nepodařilo odeslat',
    vaultUnlockTitle: name => `Odemknout ${name}`,
    vaultUnlockDesc: name =>
      `Agent se chce přihlásit pomocí údajů uložených ve správci ${name}. Zadáním hlavního hesla jej odemknete pro tuto relaci — heslo putuje přímo do ${name} v tomto počítači, nikdy se neukládá ani nezobrazuje agentovi.`,
    vaultUnlockPlaceholder: 'Hlavní heslo',
    vaultUnlockKeepLocked: 'Ponechat zamčené',
    vaultUnlockConfirm: 'Odemknout',
    vaultSaveSendFailed: 'Přihlášení se nepodařilo uložit',
    vaultSaveTitle: site => `Uložit přihlášení pro ${site}?`,
    vaultSaveDesc: origin =>
      `Hermes otevřel přihlašovací stránku ${origin}, ale nemá pro ni uložené údaje. Zadejte je zde jednou; v tomto počítači se zašifrují a vyplní se do stránky, aniž by model kdy viděl heslo.`,
    vaultSaveIdentifierLabel: 'E-mail nebo uživatelské jméno',
    vaultSaveIdentifierPlaceholder: 'vy@example.com',
    vaultSavePasswordPlaceholder: 'Heslo',
    vaultSaveFootnote: 'Uložená přihlášení spravujete v Nastavení → Hesla a přihlášení.',
    vaultSaveDecline: 'Neukládat',
    vaultSaveConfirm: 'Uložit a přihlásit se',
    vaultCodeSendFailed: 'Kód se nepodařilo odeslat',
    vaultCodeTitle: site => `Ověřovací kód pro ${site}`,
    vaultCodeDesc: site =>
      `${site} požaduje jednorázový kód (SMS, e-mail nebo aplikace autentizátoru). Zadejte jej zde a Hermes jej vyplní do stránky; model jej nikdy neuvidí.`,
    vaultCodeLabel: 'Kód',
    vaultCodeFootnote:
      'Tip: uložte k tomuto přihlášení klíč autentizátoru v Nastavení → Hesla a přihlášení a Hermes bude kódy zadávat za vás.',
    vaultCodeSkip: 'Přeskočit',
    vaultCodeConfirm: 'Zadat kód'
  },
  desktop: {
    audioReadFailed: 'Nelze přečíst nahraný zvuk',
    sessionOpenFailed: 'Tuto relaci nelze otevřít',
    sessionUnavailable: 'Relace není dostupná',
    sessionOwnerConflictTitle: 'Tento chat nelze otevřít',
    sessionOwnerConflictBody:
      'Jiný chat se stejným ID je už otevřený. Nejprve ho zavřete, nebo tento chat otevřete v novém okně.',
    createSessionFailed: 'Nelze vytvořit novou relaci',
    promptFailed: 'Odeslání zadání se nezdařilo',
    providerCredentialRequired: 'Před odesláním první zprávy přidejte přihlašovací údaje poskytovatele.',
    emptySlashCommand: 'prázdný lomítkový příkaz',
    slashCommandIgnoredTitle: 'Přílohy neodeslány',
    slashCommandIgnoredBody: 'Tento příkaz neodeslal vaše přílohy. Stále zůstávají v editoru.',
    desktopCommands: 'Příkazy Desktopu',
    skillCommandsAvailable: count => `Dostupné příkazy dovedností: ${count}.`,
    warningLine: message => `varování: ${message}`,
    yoloArmed: 'YOLO je pro tento chat aktivní',
    yoloOff: 'YOLO je vypnuto',
    yoloSystem: active => `YOLO ${active ? 'zapnuto' : 'vypnuto'} pro tuto relaci`,
    yoloTitle: 'YOLO',
    yoloToggleFailed: 'Nelze přepnout YOLO',
    profileStatus: current =>
      `Profil: ${current}. Chcete-li zahájit chat v jiném profilu, použijte /profile <name> nebo výběr „Nová relace“.`,
    unknownProfile: 'Neznámý profil',
    noProfileNamed: (target, available) => `Žádný profil se nejmenuje "${target}". Dostupné: ${available}`,
    newChatsProfile: name => `Nové chaty budou používat profil ${name}.`,
    setProfileFailed: 'Nastavení profilu se nezdařilo',
    sttDisabled: 'Převod řeči na text je v nastavení vypnutý.',
    sttCheckFailed: 'Nepodařilo se ověřit, jestli je přepis řeči na text pro tohoto agenta zapnutý. Zkuste to znovu.',
    stopFailed: 'Zastavení se nezdařilo',
    stopRetry: 'Zkusit znovu',
    stopHoldNotStored:
      'Zastaveno, ale pozastavení fronty se nepodařilo uložit: restart Hermesu by odeslal zprávy ve frontě.',
    regenerateFailed: 'Opětovné vygenerování se nezdařilo',
    editFailed: 'Úprava se nezdařila',
    editTurnUnavailable: 'Tento tah již není v historii serveru; mohl být odstraněn kvůli omezení délky historie.',
    resumeFailed: 'Obnovení se nezdařilo',
    readOnlyTranscriptTitle: 'Otevřeno pouze pro čtení',
    readOnlyTranscriptBody:
      'Tento starší chat momentálně nemá připojený backend, proto se otevřel jako přepis pouze pro čtení. Historie zůstala zachovaná; odesílání bude vypnuté, dokud se k chatu nepřihlásí backend.',
    readOnlyTranscriptSendBlocked: 'Tento chat je otevřen jako přepis pouze pro čtení; odesílání je vypnuté.',
    machineUnreachable: machine => (machine ? `Počítač ${machine} není dostupný` : 'Počítač není dostupný'),
    chatUpdatesPaused: 'Aktualizace i odesílání pozastaveny',
    chatReconnecting: 'Znovu se připojuji k tomuto chatu…',
    sessionReconnectFailed: 'K této relaci se nepodařilo znovu připojit',
    resumeStrandedTitle: 'Tuto relaci se nepodařilo načíst',
    resumeStrandedBody:
      'Připojení k této relaci se nezdařilo a automatické opakování bylo ukončeno. Zkontrolujte, zda brána běží, a zkuste to znovu.',
    poolSlotTimeoutBody:
      'V tomto počítači běží více botů, než dovoluje nastavený limit. Zvyšte jej v Nastavení → Pokročilé nebo počkejte na dokončení některého bota a zkuste to znovu.',
    poolSlotTimeoutOpenSettings: 'Otevřít pokročilá nastavení',
    resumeRetry: 'Zkusit znovu',
    nothingToBranch: 'Není co odvětvit',
    branchNeedsChat: 'Před odvětvením zahajte nebo obnovte chat.',
    sessionBusy: 'Relace je zaneprázdněná',
    branchStopCurrent: 'Před odvětvením tohoto chatu zastavte aktuální tah.',
    branchNoText: 'Tato zpráva neobsahuje text, ze kterého by bylo možné vytvořit větev.',
    branchHistoryMissing: 'Tento tah už v uložené historii chatu není, takže z něj nelze odvětvit.',
    branchHistoryTooLarge:
      'Tento chat je příliš velký na to, aby se načetl celý, takže z dřívějšího tahu odvětvit nelze. Odvětvěte novější tah.',
    branchHistoryUnreadable:
      'Uloženou historii chatu se nepodařilo přečíst, proto tento tah nebyl odvětven. Zkuste to znovu.',
    branchTitle: n => `Koncept: Větev č. ${n}`,
    branchFailed: 'Vytvoření větve se nezdařilo',
    deleteFailed: 'Odstranění se nezdařilo',
    archived: 'Archivováno',
    archiveFailed: 'Archiv selhal',
    restored: 'Obnoveno',
    unarchiveFailed: 'Zrušení archivace se nezdařilo',
    cwdChangeFailed: 'Změna adresáře selhala',
    cwdStagedTitle: 'Nastavený pracovní adresář',
    cwdStagedMessage: 'Restartujte desktopový backend, aby se změna pracovní složky použila v aktivní relaci.',
    modelSwitchConfirmBody: 'Toto přepnutí modelu vyžaduje potvrzení.',
    modelSwitchConfirmLabel: 'Přesto přepnout',
    modelSwitchConfirmTitle: model => `Přepnout na ${model}?`,
    modelSwitchConfirmTitleFallback: 'Přepnout model?',
    modelSwitchFailed: 'Přepnutí modelu se nezdařilo',
    modelSwitchKeepLabel: 'Ponechat současný model',
    modelSwitchStaleNotice: 'Výběr se změnil — přepnutí modelu nebylo použito.',
    hydrationSyncing: profile => `Synchronizace ${profile}…`,
    sessionExported: 'Relace byla exportována',
    sessionExportFailed: 'Relaci se nepodařilo exportovat',
    imageSaved: 'Obrázek uložen',
    downloadStarted: 'Stahování zahájeno',
    restartToUseSaveImage: 'Chcete-li použít funkci Uložit obrázek, restartujte Hermes Desktop.',
    restartToSaveImages: 'Restartovat Hermes Desktop pro uložení obrázků',
    imageDownloadFailed: 'Stažení obrázku selhalo',
    openImage: 'Otevřít obrázek',
    downloadImage: 'Stáhnout obrázek',
    savingImage: 'Ukládání obrázku',
    previousImage: 'Předchozí obrázek',
    nextImage: 'Další obrázek',
    zoomIn: 'Přiblížit',
    zoomOut: 'Oddálit',
    resetZoom: 'Obnovit zvětšení',
    imagePreviewFailed: 'Náhled obrázku selhal',
    imageAttach: 'Připojit obrázek',
    imageWriteFailed: 'Nepodařilo se zapsat obrázek na disk.',
    imageAttachFailed: 'Připojit obrázek selhalo',
    attachFailed: 'Připojení se nezdařilo',
    pastedContent: 'Vložený obsah',
    pasteAttachFailed: 'Vložený text se nepodařilo připojit',
    attachImages: 'Připojit obrázky',
    clipboard: 'Schránka',
    noClipboardImage: 'Ve schránce nenalezen žádný obrázek',
    clipboardPasteFailed: 'Vložení ze schránky se nezdařilo',
    dropFiles: 'Přetáhnout soubory',
    dropFilesMore: count =>
      count === 1 ? 'a 1 další' : count >= 2 && count <= 4 ? `a další ${count}` : `a dalších ${count}`,
    handoff: {
      pickPlatform: 'Vyberte cíl',
      success: platform => `Odesláno do ${platform}. Můžete zde kdykoli pokračovat.`,
      systemNote: platform => `↻ Předáno do ${platform} — kdykoli zde můžete pokračovat.`,
      failed: error => `Předání selhalo: ${error}`,
      timedOut:
        'Hermes se nemohl spojit s vaším připojením pro zprávy. Spusťte je v Nastavení → Zprávy a předání zopakujte.',
      startMessaging: 'Spustit zprávy'
    }
  },
  tips: {
    close: 'Příště nezobrazovat',
    items: {
      'new-session': {
        title: 'Začít znovu',
        text: 'Nový chat dostane svůj vlastní kontext, terminál a pracovní adresář.'
      },
      skills: {
        title: 'Naučte Hermes něco jednou',
        text: 'Dovednosti jsou složky s pokyny, které Hermes načte, když je daná práce vyžaduje.'
      },
      messaging: {
        title: 'Hermes i mimo váš počítač',
        text: 'Připojte Telegram, Discord, Slack a další služby — stále jde o stejného agenta se stejnou pamětí.'
      },
      artifacts: {
        title: 'Vše, co Hermes vytvořil',
        text: 'Obrázky, soubory a odkazy ze všech relací najdete na jednom místě.'
      },
      cron: {
        title: 'Úlohy, které se spouštějí samy',
        text: 'Naplánujte je na každou hodinu, na noc nebo pomocí výrazu cron.'
      },
      'command-palette': {
        title: 'Jedna krabice na všechno.',
        text: 'Relace, nastavení, dovednosti a příkazy najdete na jednom místě v paletě příkazů.'
      },
      profiles: {
        title: 'Profily zůstávají oddělené',
        text: 'Každý profil představuje samostatný Hermes s vlastními klíči, pamětí a relacemi.'
      },
      'composer-mentions': {
        title: 'Připojte soubor nebo spusťte příkaz',
        text: 'Napište @ pro vložení souboru do konverzace nebo / pro spuštění příkazu.'
      },
      'local-runtime-update': {
        title: 'Je dostupná aktualizace místního enginu',
        text: 'Aktualizujte engine, který spouští místní modely. Aktivní místní požadavky mohou být přerušeny.',
        action: 'Aktualizovat nyní'
      },
      'right-pane': {
        title: 'Pracovní panel',
        text: 'Soubory, terminál, kontrola a prohlížeč v aplikaci sdílejí pravou část okna.'
      }
    }
  },
  pageDescriptions: {
    library: 'Obrázky, soubory a odkazy, které vaši agenti vytvořili nebo uložili, na jednom místě.',
    agent: 'Co tento agent umí, co zná a kdy pracuje sám.',
    providers: 'Služby AI, které tento agent používá. Přihlaste se ke svému účtu nebo přidejte klíč.',
    toolsKeys: 'Klíče, které vašim agentům umožňují používat externí nástroje, jako je webové hledání nebo hlas.',
    mainModel: 'Model, se kterým začínají nové chaty, záložní modely při selhání a jak důkladně přemýšlí.',
    behavior: 'Jak s vámi vaši agenti mluví a co ukazují v chatu.',
    projectsDiscovery: 'Kde vaši agenti pracují na tomto počítači a které složky Hermes kontroluje kvůli projektům.'
  },
  errors: {
    genericFailure: 'Něco se nezdařilo',
    boundaryTitle: 'V rozhraní došlo k chybě',
    boundaryDesc: 'V zobrazení nastala neočekávaná chyba. Vaše chaty a nastavení jsou v bezpečí.',
    boundaryDetails: 'Podrobnosti',
    sendDiagnostics: 'Odeslat diagnostiku',
    reloadWindow: 'Znovu načíst okno',
    openLogs: 'Otevřít protokoly'
  },
  ui: {
    search: { clear: 'Vymazat hledání' },
    logs: {
      bottom: 'Konec záznamu',
      search: 'Hledat v záznamech…',
      top: 'Začátek záznamu'
    },
    pagination: {
      label: 'stránkování',
      previous: 'Předchozí',
      previousAria: 'Přejít na předchozí stránku',
      next: 'Další',
      nextAria: 'Přejít na další stránku'
    },
    sidebar: {
      title: 'Postranní panel',
      description: 'Zobrazuje postranní panel pro mobilní rozhraní.',
      toggle: open => `${open ? 'Zobrazit' : 'Skrýt'} postranní panel`
    }
  },
  previewDraft: {
    discardBody: label => `V souboru „${label}“ máte neuložené změny. Pokud je zahodíte, nepůjde je obnovit.`,
    discardConfirm: 'Zahodit změny',
    discardTitle: 'Zahodit neuložené změny?'
  }
} satisfies TranslationOverrides

export const cs = defineLocale(csOverrides)
