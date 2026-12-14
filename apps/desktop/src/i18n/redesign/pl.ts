// Polish wording for the redesigned shell. Sparse on purpose: keys the Polish catalog has
// no match for fall back to the English overlay, so the shell never shows classic wording.
import type { RedesignOverlay } from './types'

export const plRedesign: RedesignOverlay = {
  common: {
    bots: 'Agenci'
  },
  promptNotices: {
    desktopCommands: {
      historyHermes: 'Agent'
    }
  },
  keybinds: {
    categories: {
      profiles: 'Agenci',
      session: 'Czat'
    },
    actions: {
      'nav.profiles': 'Otwórz agentów',
      'profile.create': 'Utwórz agenta',
      'session.new': 'Nowy czat'
    }
  },
  settings: {
    nav: {
      gateway: 'Maszyny',
      sessions: 'Czaty'
    },
    gateway: {
      webAccess: {
        restartGateway: 'Uruchom Hermes ponownie'
      }
    },
    sessions: {
      archivedTitle: 'Zarchiwizowane czaty'
    },
    localModels: {
      sideloadAlreadyPresent: 'Już pobrano.'
    }
  },
  skills: {
    plugins: {
      defaultProfile: 'Domyślny agent'
    },
    openAgentSettings: 'Ustawienia agenta'
  },
  commandCenter: {
    restartGateway: 'Uruchom Hermes ponownie',
    newSessionInProject: (project: any) => `Nowy czat w projekcie ${project}`,
    sections: {
      sessions: 'Czaty'
    },
    nav: {
      newChat: {
        title: 'Nowy czat'
      },
      artifacts: {
        title: 'Biblioteka'
      }
    },
    providerSessions: 'Czaty',
    statSessions: 'Czaty'
  },
  webhooks: {
    restartGateway: 'Uruchom Hermes ponownie'
  },
  profiles: {
    close: 'Zamknij agentów',
    title: 'Agenci',
    count: (count: any) => `Agentów: ${count}`,
    allProfiles: 'Wszyscy agenci',
    defaultProfile: 'Domyślny agent',
    createAction: 'Utwórz agenta'
  },
  cron: {
    title: 'Rutyny',
    tabs: {
      jobs: 'Rutyny'
    }
  },
  sidebar: {
    filter: {
      profile: 'Agent'
    },
    nav: {
      cron: 'Rutyny',
      'new-session': 'Nowy czat',
      artifacts: 'Biblioteka'
    },
    cronJobs: 'Rutyny',
    row: {
      untitledPlaceholder: 'Czat bez tytułu'
    },
    sessions: 'Czaty',
    showSessions: 'Pokaż czaty',
    projectEmpty: 'Nie ma jeszcze czatów',
    noSessions: 'Nie ma jeszcze czatów'
  },
  install: {
    remoteUrlPlaceholder: 'https://hermes.example.com'
  },
  shell: {
    gatewayMenu: {
      machineSettings: 'Maszyny'
    },
    statusbar: {
      cron: 'Rutyny'
    }
  },
  desktop: {
    sessionOpenFailed: 'Nie udało się otworzyć tego czatu'
  },
  artifacts: {
    colSession: 'Czat'
  }
}
