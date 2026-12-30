import type { RedesignOverlay } from './types'

// Korean wording for the redesigned shell: only the keys whose text differs from the base catalog.
export const koRedesign: RedesignOverlay = {
  inbox: {
    emptyDesc:
      '이 받은 편지함에는 루틴이 보낸 결과가 표시됩니다. 루틴의 전달 설정과 최근 실행 내역은 루틴에서 확인하세요.',
    newResultsTitle: (count: number) => `새 루틴 결과 ${count}개`
  },
  gatewayAutostart: {
    changeLater: '설정 → 시스템 → 시작에서 언제든지 변경할 수 있습니다.'
  },
  sharedMetrics: {
    collectedReliability:
      '앱 상태: 충돌, 시작 및 응답 속도, 업데이트, 메시징 연결, 유형별로 연결한 기기 수, 로그인 및 시작 방식, 연결 성공 여부',
    collectedMilestones: '설정: 완료한 단계, 공급자 연결, 스킬·플러그인·루틴 수',
    sending:
      '공유하면 Hermes가 이 에이전트의 임의 ID와 함께 하루에 한 번 Nous로 통계를 보냅니다. Hermes가 설치되었다는 1회성 기록을 제외하면, 동의하기 전의 통계는 전송되지 않습니다. 설정에서 언제든지 변경할 수 있습니다.',
    sendDesc:
      '횟수만 이 에이전트의 임의 ID와 함께 하루에 한 번 전송합니다. 메시지, 파일, 경로, 오류 텍스트는 절대 포함되지 않습니다.',
    consentBody:
      'Hermes는 사용 방식을 집계할 수 있습니다. 채팅 길이, 실행된 모델과 도구, 실패가 발생한 시점이 해당됩니다. 메시지, 파일, 경로, 오류 텍스트는 절대 기록하지 않습니다.',
    collectedActivity: '채팅: 길이, 결과, 오류 유형, 하루 활성 시간'
  },
  appTour: {
    capabilities: {
      text: '에이전트가 사용할 수 있는 스킬, 도구, 플러그인입니다. 여기에서 더 추가하세요.'
    },
    messaging: {
      text: 'Telegram, Slack, Discord 등에서 에이전트에게 연락할 수 있습니다.'
    },
    newSession: {
      text: '새 채팅은 고유한 컨텍스트를 갖습니다. 작업마다 채팅 하나를 사용하세요.'
    }
  },
  firstRun: {
    intro: {
      greeting: '안녕하세요, 저는 당신의 에이전트예요.'
    },
    guide: {
      upgradeRequired:
        '이 기기의 Hermes는 채팅 없는 설정을 위해 업데이트가 필요합니다. 해당 기기에서 hermes update를 실행하고 Hermes를 다시 시작한 뒤 다시 시도하세요. 채팅은 그대로 유지됩니다.'
    }
  },
  connectors: {
    disclaimer: '연결은 선택 사항입니다. 에이전트가 사용하길 원하는 앱만 승인하세요.',
    namedAccount: (app: string, alias: string) => `에이전트가 이 ${app} 계정에 ${alias}라는 이름을 붙였습니다.`,
    unavailable: '이 채팅에서는 커넥터를 사용할 수 없습니다.'
  },
  catalog: {
    toolsets: {
      mostUsedBlurb: '이 에이전트가 가장 많이 사용하는 도구 세트입니다.',
      essentialsBlurb: '일상적인 에이전트 작업을 위한 도구입니다.',
      themes: {
        recall: {
          blurb: '에이전트가 기억하는 내용과 검색할 수 있는 스킬, 기록입니다.'
        },
        more: {
          blurb: '이 에이전트가 켤 수 있는 나머지 모든 항목입니다.'
        }
      }
    },
    installDescription: '이 스킬은 새 채팅에서 사용할 수 있게 됩니다. 신뢰하는 소스만 설치하세요.',
    installHint: '설치하기 전에 소스를 검토하세요. 변경 사항은 새 채팅에 적용됩니다.'
  },
  connectorsPage: {
    page: {
      noMatchBody: '일치하는 항목이 없습니다. 에이전트에게 도구를 더 주려면 직접 MCP 서버를 추가하세요.'
    },
    dialog: {
      disconnectBody:
        '이 에이전트뿐 아니라 같은 Nous 계정을 사용하는 모든 에이전트에서 계정 연결이 해제됩니다. 언제든지 다시 연결할 수 있습니다.',
      appSwitch: (name: string) => `에이전트가 ${name} 사용 가능`,
      nousLine: 'Nous 앱은 에이전트가 아니라 계정을 따릅니다.',
      rulesSignIn: '에이전트가 여기서 할 수 있는 작업을 변경하려면 로그인하세요.'
    },
    accounts: {
      removeBody:
        '이 에이전트뿐 아니라 같은 Nous 계정을 사용하는 모든 에이전트에서 연결된 계정이 제거됩니다. 다른 계정은 연결된 상태로 유지됩니다.'
    },
    tools: {
      summaryTitle: (name: string) => `에이전트가 ${name}로 할 수 있는 작업`,
      summaryPreviewTitle: (name: string) => `${name}를 연결하면 에이전트가 할 수 있는 작업`,
      goneBody: '에이전트가 더 이상 호출할 수 없습니다. 아무것도 사라지지 않도록 제거하기 전까지 이 행은 남아 있습니다.'
    }
  },
  common: {
    bots: '에이전트'
  },
  boot: {
    steps: {
      connectingGateway: '기기에 연결하는 중',
      loadingSessions: '최근 채팅을 불러오는 중'
    },
    failure: {
      remoteTitle: '원격 기기 로그인 필요',
      remoteDescription:
        '원격 기기 세션이 만료되었습니다. 다시 로그인하여 재연결하세요. 이 작업으로 채팅이나 설정이 삭제되지는 않습니다.',
      useLocalGateway: '로컬 기기 사용',
      gatewaySettings: '기기 설정',
      remoteSignInHint: signInLabel =>
        `저장된 원격 브라우저 세션에서 로그아웃한 뒤 ${signInLabel}을 엽니다. 번들 백엔드로 전환하려면 이 기기를 사용하세요.`,
      remoteFailureHint: '기기 설정에서 기기 URL과 로그인을 확인하거나 로컬 기기로 전환하세요.',
      cloudDownDescription:
        '연결된 Nous 관리형 클라우드 에이전트가 서버 오류를 반환하고 있습니다. 여기서는 다시 시작할 수 없으니 상태를 확인하거나, 로컬 기기로 전환하거나, 지원을 요청하세요.',
      signedInMessage: '원격 기기에 다시 연결하는 중…',
      signInToRemoteGateway: '원격 기기에 로그인'
    }
  },
  notifications: {
    errors: {
      gatewayAuthFailed:
        '이 Hermes가 저장된 로그인 정보를 더 이상 받아들이지 않습니다. 기기를 열어 다시 로그인하거나(또는 새 액세스 토큰을 붙여넣고) 다시 시도하세요.'
    },
    actions: {
      openGateways: '기기 열기'
    },
    voice: {
      liveDelegationFailed: '요청을 에이전트에게 전달하지 못했습니다',
      couldNotStartSession: '음성 채팅을 시작하지 못했습니다',
      liveEnded: '실시간 음성 채팅이 종료되었습니다',
      liveEndedConnectionLost: '실시간 음성 채팅의 연결이 끊어졌습니다.',
      liveEndedClosed: '서비스에서 실시간 음성 채팅을 종료했습니다.'
    },
    native: {
      inputBody: '에이전트가 응답을 기다리고 있습니다.',
      turnDoneTitle: '에이전트 작업 완료'
    }
  },
  promptNotices: {
    sessionCommands: {
      busy: command =>
        `채팅이 사용 중입니다. 에이전트가 아직 답변하는 중이니 먼저 현재 답변을 중지한 뒤(중지 버튼, 터미널에서는 Ctrl+C) /${command}를 실행하세요.`,
      busyCompressing: command => `채팅이 사용 중입니다. /compress가 실행 중이니 끝난 뒤 /${command}를 실행하세요.`,
      titleSet: (title, queued) => `채팅 제목 설정됨: ${title}${queued ? ' (채팅이 시작되는 동안 대기 중)' : ''}`,
      titleCleared: '채팅 제목을 지웠습니다.'
    },
    desktopCommands: {
      configFooter: '설정에서 변경하거나, Hermes가 실행 중인 기기에서 `hermes config edit`로 config.yaml을 편집하세요.',
      historyHermes: '에이전트',
      saveLegacyRefused:
        '저장되지 않음: 이 기기의 Hermes는 가린 사본, 이름 지정 사본, JSON이 아닌 사본을 내보낼 수 없습니다. Hermes를 업데이트하거나, 옵션 없이 /save를 실행해 해당 기기에 원본 JSON을 기록하세요.',
      savedOnHost: path => `Hermes가 실행 중인 기기에 저장됨: ${path}`,
      exportRemote:
        '/export는 Hermes가 실행 중인 기기에서 에이전트를 패키징하며, 그 기기는 이 컴퓨터가 아닙니다. 해당 기기에서 `hermes profile export`를 실행하세요.',
      importRemote:
        '/import는 Hermes가 실행 중인 기기에 에이전트를 설치하며, 그 기기는 이 컴퓨터가 아닙니다. 해당 기기에서 `hermes profile import <archive>`를 실행하세요.',
      checkpointsDisabled: '이 채팅에서는 체크포인트가 켜져 있지 않습니다(config.yaml에서 checkpoints.enabled 설정).',
      backupUsage: '사용법: /backup export [agent] | /backup import — /backup snapshot은 터미널에서 실행됩니다'
    }
  },
  sendDiagnostics: {
    privacyNotice:
      '디버그 번들을 Nous 내부 저장소(공개 붙여넣기 서비스가 아님)에 업로드합니다. 시스템 정보(OS, 버전, 공급자, 설정된 API 키 종류 — 키 자체는 절대 포함되지 않음)와 에이전트, Hermes 서비스, 데스크톱의 전체 로그(각각 최대 512 KB)가 포함되며, 여기에는 대화 내용, 도구 출력, 파일 경로가 들어 있을 수 있습니다. 비밀 값은 업로드 전에 가려집니다. 번들은 Nous 직원과 허용 목록에 있는 Discord 운영자만 볼 수 있으며 14일 후 자동으로 삭제됩니다.'
  },
  keybinds: {
    categories: {
      profiles: '에이전트',
      session: '채팅'
    },
    actions: {
      'nav.profiles': '에이전트 열기',
      'nav.cron': '루틴 열기',
      'view.toggleProfileRail': '에이전트 레일 전환',
      'profile.default': '기본 에이전트로 전환',
      'profile.switch.1': '에이전트 1로 전환',
      'profile.switch.2': '에이전트 2로 전환',
      'profile.switch.3': '에이전트 3으로 전환',
      'profile.switch.4': '에이전트 4로 전환',
      'profile.switch.5': '에이전트 5로 전환',
      'profile.switch.6': '에이전트 6으로 전환',
      'profile.switch.7': '에이전트 7로 전환',
      'profile.switch.8': '에이전트 8로 전환',
      'profile.switch.9': '에이전트 9로 전환',
      'profile.switch.10': '에이전트 10으로 전환',
      'profile.switch.11': '에이전트 11로 전환',
      'profile.switch.12': '에이전트 12로 전환',
      'profile.switch.13': '에이전트 13으로 전환',
      'profile.switch.14': '에이전트 14로 전환',
      'profile.switch.15': '에이전트 15로 전환',
      'profile.switch.16': '에이전트 16으로 전환',
      'profile.switch.17': '에이전트 17로 전환',
      'profile.switch.18': '에이전트 18로 전환',
      'profile.next': '다음 에이전트',
      'profile.prev': '이전 에이전트',
      'profile.toggleAll': '전체 에이전트 보기 전환',
      'profile.create': '에이전트 만들기',
      'agents.new': '새 에이전트(에이전트 페이지)',
      'nav.artifacts': '라이브러리 열기',
      'session.new': '새 채팅',
      'session.newTab': '새 채팅 탭',
      'session.next': '다음 채팅',
      'session.prev': '이전 채팅',
      'session.slot.1': '최근 채팅 1로 전환',
      'session.slot.2': '최근 채팅 2로 전환',
      'session.slot.3': '최근 채팅 3으로 전환',
      'session.slot.4': '최근 채팅 4로 전환',
      'session.slot.5': '최근 채팅 5로 전환',
      'session.slot.6': '최근 채팅 6으로 전환',
      'session.slot.7': '최근 채팅 7로 전환',
      'session.slot.8': '최근 채팅 8로 전환',
      'session.slot.9': '최근 채팅 9로 전환',
      'session.focusSearch': '채팅 검색',
      'session.togglePin': '현재 채팅 고정/고정 해제',
      'session.archive': '현재 채팅 보관',
      'view.toggleSidebar': '채팅 사이드바 전환',
      'view.cycleSidebarGrouping': '채팅 그룹화 순환'
    }
  },
  settings: {
    subpages: {
      gatewayConnection: '기본 기기'
    },
    nav: {
      gateway: '기기',
      sessions: '채팅'
    },
    plugins: {
      installModal: {
        profileLabel: '에이전트에 설치',
        desktopTargetFromPackage: '위의 패키지에서 이 앱에 로드됨 — 모든 에이전트에 동일'
      }
    },
    backup: {
      pitchPoints: [
        '항상 켜짐: 이 컴퓨터가 절전 상태이거나 꺼져 있어도 에이전트가 계속 작업하고, 응답하고, 루틴을 실행합니다.',
        '모바일 앱에서도 매끄럽게: 대화 기록을 포함해 같은 에이전트와 휴대폰에서 채팅할 수 있습니다.',
        '어디서나 같은 에이전트: 데스크톱, 웹, 모바일이 모두 한곳과 통신합니다.',
        '이 컴퓨터는 그대로: 에이전트를 복사할 뿐, 옮겨 가지 않습니다.'
      ],
      botNote: agent =>
        `메시징 봇(Telegram, Discord 등)은 ${agent}에서 꺼진 상태로, 루틴은 일시 중지된 상태로 넘어오므로 이 컴퓨터가 계속 응답합니다. 로그인 정보는 이 컴퓨터에 남으니 그쪽에서 다시 로그인하세요.`,
      backupHelp: '모든 에이전트, 설정, 메모리, 스킬, 루틴, 채팅 기록, 키를 담은 파일 하나입니다. 비공개로 보관하세요.',
      routinesPaused: (count, agent) =>
        `${agent}에서 루틴 ${count}개가 일시 중지된 상태로 넘어와, 각 루틴은 여전히 여기서만 실행됩니다. 준비되면 루틴 페이지에서 옮기세요. 여기서는 일시 중지하고 그쪽에서 다시 시작하면 됩니다.`
    },
    vault: {
      otpHint: '2단계 인증을 켤 때 사이트에 표시되는 “설정 키”입니다. 저장해 두면 에이전트가 코드를 직접 생성합니다.'
    },
    notifications: {
      kinds: {
        input: {
          description: '에이전트가 질문했거나 비밀번호 또는 비밀 값이 필요합니다.'
        },
        inbox: {
          label: '루틴 결과',
          description: '루틴이 완료되어 결과가 받은 편지함에 있습니다.'
        }
      }
    },
    searchPlaceholder: {
      gateway: '기기 연결...',
      sessions: '보관된 채팅 검색...'
    },
    appearance: {
      reactionsDesc:
        'iMessage 스타일의 이모지 탭백 — 메시지에 반응할 수 있고, 에이전트도 내 메시지에 반응할 수 있습니다.',
      tipsDesc:
        '앱과 에이전트가 가끔 알려 주는 힌트입니다. 각 팁은 한 번만 표시됩니다. 처음 30일이 지나면 자동으로 꺼지며, 다시 켤 수 있습니다.',
      toursDesc:
        '앱을 안내할 때 에이전트가 각 단계를 강조해 보여 주게 합니다. 처음 30일이 지나면 자동으로 꺼지며, 다시 켤 수 있습니다.',
      themeProfileNote: profile => `${profile}에 저장됨 — 각 에이전트가 자신만의 테마를 유지합니다.`,
      pet: {
        intro:
          '앱 위에 떠다니며 에이전트의 작업에 반응하는 애니메이션 petdex 마스코트를 입양하세요. 도구가 실행되는 동안 달리고, 성공하면 기뻐하고, 오류가 나면 시무룩해집니다.'
      },
      sessionDensityTitle: '채팅 목록 밀도',
      sessionDensityDesc: '사이드바의 채팅 제목 아래에 표시할 컨텍스트의 양을 선택하세요.'
    },
    uninstallSection: {
      options: {
        full: {
          description: '앱, 에이전트, 모든 사용자 데이터(설정, 채팅, 루틴, 비밀 값, 로그)를 제거합니다.'
        }
      }
    },
    memoryLayers: {
      noProviderDesc:
        '에이전트는 아래의 기본 제공 계층만 사용합니다. 외부 공급자를 추가하려면 설정 › 메모리 및 컨텍스트에서 선택하세요.',
      builtinDesc:
        'MEMORY.md와 USER.md는 외부 공급자와 별개인 에이전트 자체의 메모리입니다. 둘 다 기본적으로 채팅에 로드되며, 설정 › 메모리 및 컨텍스트의 메모리 및 사용자 프로필 토글로 각각 끌 수 있습니다. 공급자는 이 계층에 더해지며 대체하지 않습니다.',
      selectedDesc: current => `아직 활성화되지 않음: 이 선택을 저장하기 전까지 채팅은 계속 ${current}을 사용합니다.`,
      providerDesc: name => `${name}이 기본 제공 계층에 더해 모든 채팅에 자체 회상 기능을 추가합니다.`
    },
    about: {
      channel: {
        backendTitle: '기기 업데이트 채널',
        heldBody: v =>
          `이 빌드는 릴리스 ${v}보다 최신입니다. 채팅이 이미 ${v}에서 열 수 없는 Hermes 런타임을 사용하고 있어, 더 새로운 릴리스가 나올 때까지 Hermes는 이 빌드를 유지합니다.`
      }
    },
    connections: {
      title: '등록된 기기',
      intro: '이 기기와, 원격·SSH·Cloud 연결을 통해 접근할 수 있는 Hermes 실행 기기를 모두 관리합니다.',
      stagedNote:
        '모든 기기가 연결된 상태로 유지됩니다. 에이전트, 채팅, 메시징, 루틴은 해당 기기에 남아 있으며, 채팅에서 모두 한꺼번에 볼 수 있습니다.',
      launchModeTitle: '시작할 때 마지막으로 사용한 기기의 채팅으로 돌아가기',
      launchModeDesc: '끄면 채팅이 기본 기기에서 열립니다.',
      searchPlaceholder: '기기 검색…',
      noSearchResults: '검색과 일치하는 기기가 없습니다.',
      addConnection: '기기 추가',
      kindRemote: '원격 기기',
      kindRemoteDesc: 'HTTP(S)로 접근할 수 있는 Hermes 실행 기기 — LAN, Tailscale 또는 인터넷.',
      urlTitle: '기기 URL',
      headersTitle: '추가 연결 헤더',
      headersDesc:
        '이 기기로 보내는 모든 HTTP 및 WebSocket 요청과 함께 전송됩니다 — Cloudflare Access(CF-Access-Client-Id / CF-Access-Client-Secret) 같은 액세스 프록시용입니다. 값은 암호화되어 저장됩니다. Hermes가 관리하는 헤더(Authorization, Cookie, Host…)는 무시됩니다.',
      duplicateUrl: (label: string) => `이 기기 URL에 대한 연결이 이미 있습니다(“${label}”).`
    },
    managedUpdates: {
      intro:
        '데스크톱이 관리하는 SSH 설치본을 트랜잭션 방식으로 업데이트합니다. 실행 중인 채팅이 끝나고, 원격 체크아웃이 업데이트되고, 모든 에이전트가 상관 관계 영수증과 함께 복원됩니다.',
      progress: '실행 중인 채팅을 마무리하고, 원격 설치본을 업데이트하고, 에이전트를 복원하는 중…',
      scopesRestored: (profiles: string) => `복원된 에이전트: ${profiles}`,
      scopeNotRestored: (profile: string, error: string) => `에이전트 “${profile}” 복원 안 됨: ${error}`
    },
    gateway: {
      loading: '기기 설정을 불러오는 중...',
      unavailableTitle: '기기 설정을 사용할 수 없음',
      webappHostDesc:
        '웹앱은 항상 이를 제공하는 기기에서 실행됩니다. 아래의 저장된 연결은 이 기기의 목록이며 Hermes Desktop 앱과 공유되고, 다른 기기는 이 기기를 거쳐 접근합니다.',
      webappOauthPaste: {
        description:
          '로그인 탭이 로드되지 않는 주소에서 끝났다면(이 브라우저가 Hermes를 실행 중인 기기에 있지 않은 경우) 그 주소를 여기에 붙여넣으세요.'
      },
      webAccess: {
        pendingOn: '저장되었습니다. Hermes를 다시 시작한 후 웹 앱을 사용할 수 있습니다.',
        pendingOff: '꺼졌습니다. Hermes를 다시 시작할 때까지 웹 앱은 계속 사용할 수 있습니다.',
        unavailableDetail: reason => `Hermes가 웹 앱을 시작하지 못했습니다: ${reason}`,
        restartBusy:
          '저장되었습니다. 채팅이 실행 중이라 Hermes를 다시 시작하지 않았습니다. 채팅이 끝나면 Hermes 다시 시작을 선택하세요.',
        restartFailed: '저장되었지만 Hermes를 다시 시작하지 못했습니다. Hermes 다시 시작을 선택해 다시 시도하세요.',
        restartFailedBecause: reason => `Hermes를 다시 시작하지 못했습니다: ${reason}`,
        startTimedOut: 'Hermes가 90초 안에 웹 앱을 시작하지 않았습니다.',
        stopTimedOut: 'Hermes가 90초 안에 웹 앱을 중지하지 않았습니다.',
        startStages: {
          restarting: '웹 앱을 시작하기 위해 Hermes를 다시 시작하는 중입니다.'
        },
        restartGateway: 'Hermes 다시 시작',
        multiAccount: providers =>
          `${providers}를 통한 로그인은 둘 이상의 계정을 허용할 수 있습니다. 로그인한 모든 사람이 같은 채팅, 메모리, 에이전트, 터미널로 나처럼 행동합니다. 각 사람에게 별도의 에이전트 또는 Hermes 설치본을 제공하세요.`
      },
      title: '기기 연결',
      intro:
        '기본값은 로컬입니다. 이 앱이 다른 곳에서 Hermes를 실행해야 할 때 원격을 사용하세요. 기기를 연결하면 그 기기의 에이전트를 찾을 수 있습니다.',
      localTitle: '로컬 기기',
      localDesc: '이 컴퓨터에서 실행 중인 Hermes입니다.',
      cloudDesc: '대신 호스팅해 드립니다. 설치할 필요가 없습니다.',
      remoteDesc: '직접 운영하는 서버의 Hermes입니다.',
      sshDesc: 'SSH로 기기에 연결합니다.',
      remoteTitle: '원격 기기',
      remoteAuthHint:
        '호스팅 기기는 OAuth 또는 사용자 이름과 비밀번호를 사용하며, 직접 호스팅하는 기기는 세션 토큰을 사용할 수 있습니다.',
      probing: '이 기기의 인증 방식을 확인하는 중…',
      authSignedInPassword:
        '이 기기는 사용자 이름과 비밀번호를 사용합니다. 로그인되어 있으며 세션은 자동으로 갱신됩니다.',
      authSignedInOauth: '이 기기는 OAuth를 사용합니다. 로그인되어 있으며 세션은 자동으로 갱신됩니다.',
      authNeedsPassword: '이 기기는 사용자 이름과 비밀번호를 사용합니다. 이 데스크톱 앱을 승인하려면 로그인하세요.',
      authNeedsOauth: provider =>
        `이 기기는 OAuth를 사용합니다. 이 데스크톱 앱을 승인하려면 ${provider}로 로그인하세요.`,
      plainTextConfirmTitle: '액세스 토큰을 일반 텍스트로 저장할까요?',
      keychainEncryptionDesc:
        '기본값은 꺼짐입니다. 켜면 액세스 토큰과 로그인 자격 증명이 시스템 키체인(Keychain Access, GNOME Keyring 또는 Windows DPAPI)으로 암호화되며, 시스템에서 권한이나 비밀번호를 요청할 수 있습니다. 끄면 사용자 계정만 읽을 수 있는 일반 파일로 저장됩니다.',
      diagnosticsDesc: '파일 관리자에서 desktop.log를 표시합니다 — Hermes가 시작되지 않을 때 유용합니다.',
      incompleteTitle: '원격 기기 설정이 완료되지 않음',
      restartingTitle: '기기 연결을 다시 시작하는 중',
      savedTitle: '기기 설정 저장됨',
      reachableTitle: '원격 기기에 접근할 수 있음',
      signedOutMessage: '원격 기기 세션을 지웠습니다.',
      failedLoad: '기기 설정을 불러오지 못했습니다',
      testFailed: '원격 기기 테스트에 실패했습니다',
      applyFailed: '기기 설정을 적용하지 못했습니다',
      saveFailed: '기기 설정을 저장하지 못했습니다',
      webappHostTitle: 'Hermes 기기'
    },
    profileScope: {
      editsProfile: profile => `이 페이지의 변경 사항은 “${profile}” 에이전트에 적용됩니다.`
    },
    model: {
      tasks: {
        profile_describer: {
          label: '에이전트 설명 생성기',
          hint: '자동 에이전트 설명'
        },
        title_generation: {
          hint: '채팅 제목'
        }
      },
      subagents: {
        routing: {
          modes: {
            profile_routes: {
              label: '에이전트 경로',
              description: '서브에이전트가 내 에이전트 중 하나로 실행되며, 해당 에이전트의 모델, 스킬, 키를 사용합니다.'
            }
          },
          pluginMissing: '모델 경로와 에이전트 경로는 Advanced Delegation 플러그인에서 제공합니다.',
          pluginDisabled: 'Advanced Delegation이 설치되어 있지만 이 에이전트에서는 꺼져 있습니다.',
          blockedDisabled: '이 에이전트에서 Advanced Delegation을 켜기 전까지 서브에이전트가 시작되지 않습니다.',
          profileRoutesTitle: '서브에이전트가 실행될 수 있는 에이전트',
          profileRoutesHint: '선택한 각 에이전트는 자신의 모델, 스킬, 지침, 키를 가져옵니다.',
          profileEmpty: '아직 다른 에이전트가 없습니다. 에이전트 레일에서 만드세요.',
          profileMissing: name => `${name}(더 이상 존재하지 않는 에이전트)`,
          inactiveProfiles: profile =>
            `에이전트 경로는 각 서브에이전트가 실행될 에이전트를 정합니다. 선택하지 않은 서브에이전트는 “${profile}”로 실행됩니다.`,
          inactiveProfilesNoDefault:
            '에이전트 경로는 각 서브에이전트가 실행될 에이전트를 정합니다. 선택하지 않은 서브에이전트는 메인 에이전트의 모델을 사용합니다.'
        }
      },
      appliesDesc: '새 채팅에 적용됩니다. 진행 중인 채팅의 모델을 바로 바꾸려면 입력창의 모델 선택기를 사용하세요.',
      mainAppliedMessage: model => `새 채팅은 ${model}을 사용합니다.`
    },
    billing: {
      errors: {
        remoteSpendingReconnect: who => `${who} 이 기기를 다시 승인하려면 설정 → 기기에서 다시 연결하세요.`,
        sessionRevoked: {
          message: '세션이 로그아웃되었습니다. 설정 → 기기에서 다시 로그인하세요.'
        },
        transport: {
          message: 'Hermes에 도달하기 전에 결제 요청이 실패했습니다.'
        }
      }
    },
    toolsets: {
      browserRealProfile: {
        prompt: {
          body: '에이전트가 브라우저 프로필의 스냅샷으로 탐색하게 하여, 에이전트와 앱 내 브라우저 탭 모두에서 사이트가 로그인된 상태로 열리게 합니다.'
        },
        description:
          '브라우저의 로그인 정보와 쿠키를 에이전트가 탐색에 사용하는 관리형 스냅샷으로 복사하고, 앱 내 브라우저 탭도 같은 정보로 로그인시킵니다. 실제 프로필은 직접 열리지 않습니다. 새 채팅에 적용됩니다.',
        enabledMessage: '새 채팅은 브라우저 프로필의 스냅샷으로 탐색합니다.',
        disabledMessage:
          '프로필 스냅샷이 삭제되고 앱 내 브라우저에서 로그아웃됩니다. 새 채팅은 깨끗한 브라우저를 사용합니다.'
      },
      modelSelectedMessage: model => `${model}이 새 채팅에 적용됩니다.`,
      terminalBackend: {
        selectedMessage: backend => `이제 터미널 명령이 ${backend}를 통해 실행됩니다. 새 채팅에 적용됩니다.`,
        needsSetupConfirmDescription: detail =>
          `${detail} 이 변경 후 시작하는 채팅은 설정이 끝날 때까지 터미널 및 파일 도구를 사용할 수 없습니다.`,
        needsSetupConfirmDescriptionGeneric:
          '이 백엔드는 아직 설정되지 않았습니다. 이 변경 후 시작하는 채팅은 설정이 끝날 때까지 터미널 및 파일 도구를 사용할 수 없습니다.',
        switchedToLocal: '이제 터미널 명령이 로컬에서 실행됩니다. 새 채팅에 적용됩니다.'
      }
    },
    fieldDescriptions: {
      'display.personality': '새 채팅의 기본 어시스턴트 스타일입니다.',
      'memory.memoryEnabled': '앞으로의 채팅에 도움이 될 수 있는 지속형 메모리를 저장합니다.'
    },
    sessions: {
      loading: '보관된 채팅을 불러오는 중…',
      archivedTitle: '보관된 채팅',
      defaultDirDesc:
        '다른 폴더를 고르지 않으면 새 채팅이 이 폴더에서 시작됩니다. 설정하지 않으면 홈 디렉터리를 사용합니다.',
      failedLoad: '보관된 채팅을 불러오지 못했습니다'
    },
    localModels: {
      sideloadAlreadyPresent: '이미 다운로드되어 있습니다.'
    }
  },
  skills: {
    plugins: {
      agentBlurb: '선택한 에이전트에 도구, 훅, 공급자를 추가합니다. 변경 사항은 Hermes를 다시 시작한 후 적용됩니다.',
      halfDesktopHint: '이 앱, 모든 에이전트에 동일',
      halfAgentIn: (profile: string) => `에이전트: ${profile}`,
      defaultProfile: '기본 에이전트',
      installAgentHereNoOrigin:
        '이 에이전트에는 에이전트 쪽이 설치되어 있지 않고, 이 패키지는 직접 복사해 넣은 것이라(카탈로그 항목이나 git 원격 없음) 여기서 설치할 수 없습니다. 해당 폴더를 에이전트의 디렉터리에 복사하거나 Git에서 다시 설치하세요.',
      empty: '이 에이전트에 설치된 플러그인이 없습니다.',
      alreadyInstalled: (name: string) => `${name}은 이 에이전트에 이미 설치되어 있습니다.`,
      updated: (name: string) =>
        `${name}을 현재 카탈로그 고정 버전으로 업데이트했습니다. 적용하려면 Hermes를 다시 시작하세요.`,
      autoUpdateTip: hours =>
        `Hermes가 확인할 때(${hours}시간마다) 플러그인 업데이트를 자동으로 적용합니다. 업데이트된 코드는 새 채팅에서 로드됩니다.`,
      uninstallConfirmBody: (name: string, profile: string) =>
        `${profile} 에이전트에서 플러그인 파일을 삭제합니다. 함께 제공된 데스크톱 쪽도 같이 제거됩니다. 언제든지 카탈로그 또는 Git에서 다시 설치할 수 있습니다.`,
      uninstalled: (name: string) => `${name}을 제거했습니다. 언로드하려면 Hermes를 다시 시작하세요.`,
      settingsForm: {
        secretStoredAs: (env: string) =>
          `에이전트의 .env에 ${env}로 저장되며 config.yaml에는 저장되지 않습니다. 현재 값을 유지하려면 비워 두세요.`
      }
    },
    remotePluginHint:
      '플러그인을 관리하려면 해당 기기에서 이 에이전트를 여세요. 플러그인 설치는 연결된 기기를 사용합니다.',
    openAgentSettings: '에이전트 설정',
    appliesToNewSessions: name => `${name}은 새 채팅에 적용됩니다.`,
    bulkUpdated: count => `새 채팅용으로 ${count}개 항목을 업데이트했습니다.`,
    changesApplyNewSessions: '변경 사항은 새 채팅에 적용됩니다.',
    openToolLibrary: '도구 카탈로그 둘러보기'
  },
  starmap: {
    emptyDesc: '에이전트가 작업을 위해 스킬과 메모리를 쌓으면 여기에 나타납니다.'
  },
  gatewayGroupOpen: {
    lookupFailed: '기기에서 이 그룹을 찾지 못했습니다. 다시 시도하세요.'
  },
  commandCenter: {
    sectionEntries: {
      system: {
        detail: '기기 상태, 로그, 진단'
      },
      sessions: {
        title: '채팅 패널',
        detail: '채팅 검색, 고정, 관리'
      }
    },
    gatewayRunning: '메시징 실행 중',
    gatewayStopped: '메시징 중지됨',
    restartGateway: 'Hermes 다시 시작',
    gatewayRestartFailed: 'Hermes를 다시 시작하지 못했습니다.',
    sharedGatewayRestartTitle: '모든 에이전트에서 Hermes를 다시 시작할까요?',
    sharedGatewayRestartDescription: bots => `이 기기의 모든 에이전트가 다시 연결됩니다: ${bots}`,
    sharedGatewayRestarted: count => `Hermes를 다시 시작했습니다(에이전트 ${count}개)`,
    searchPlaceholder: '채팅, 보기, 작업 검색',
    goToSession: '채팅으로 이동',
    newSessionInProject: project => `${project}에서 새 채팅`,
    sections: {
      sessions: '채팅'
    },
    nav: {
      newChat: {
        title: '새 채팅',
        detail: '새 채팅 시작'
      },
      artifacts: {
        title: '라이브러리'
      }
    },
    providerSessions: '채팅',
    pinSession: '채팅 고정',
    unpinSession: '채팅 고정 해제',
    exportSession: '채팅 내보내기',
    deleteSession: '채팅 삭제',
    noSessions: '아직 채팅이 없습니다.',
    hermesActiveSessions: (version, count) => `Hermes ${version} · 활성 채팅 ${count}개`,
    statSessions: '채팅',
    maintenance: {
      backupDesc: '설정, 메모리, 스킬, 채팅을 zip으로 압축',
      resetUser: '사용자 프로필 초기화'
    }
  },
  messaging: {
    states: {
      gateway_stopped: '메시징 중지됨'
    },
    hintPendingRestart: '이 변경 사항을 적용하려면 상태 표시줄에서 Hermes를 다시 시작하세요.',
    sharedListenerUrl: '접속 주소',
    hintGatewayStopped: '연결하려면 상태 표시줄에서 Hermes를 시작하세요.',
    gatewayStopped: '메시징 중지됨',
    restartToApply: '이 변경 사항은 Hermes를 다시 시작한 후 적용됩니다.',
    restartToReconnect: '새 자격 증명은 Hermes를 다시 시작한 후 적용됩니다.',
    appliedLive: 'Hermes를 다시 시작하지 않고 적용되었습니다.',
    connectingLive: '새 자격 증명으로 연결하는 중입니다.',
    restartNeeded: '저장되었습니다. 메시징 설정을 적용하려면 Hermes를 다시 시작하세요.',
    relayLink: {
      managedNote: (platform: string) =>
        `이 배포에서는 Team Gateway가 메시징을 전달하므로, Hermes는 시작할 때마다 ${platform} 직접 연결을 끕니다. 릴레이와 함께 실행하려면 Hermes 서비스 환경에 GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS=true를 설정하세요(직접 연결은 인스턴스가 0으로 축소되는 것을 막고 메시지가 두 번 전달될 수 있습니다).`
    },
    telegramQr: {
      savedRestarting: 'Telegram이 저장되었습니다. Hermes를 다시 시작하는 중…',
      savedRestartFailed: detail => `Telegram이 저장되었지만 Hermes를 다시 시작하지 못했습니다${detail}`
    },
    fieldCopy: {
      DISCORD_HOME_CHANNEL: {
        help: '봇이 선제적 메시지(루틴 결과, 알림)를 보내는 채널입니다.'
      },
      QQBOT_HOME_CHANNEL: {
        help: '루틴 결과를 보낼 기본 채널 또는 그룹입니다.'
      }
    }
  },
  webhooks: {
    disabledBody:
      '웹훅은 채팅 채널과 독립적으로 작동합니다. 들어오는 HTTP 이벤트를 받으려면 여기서 켜세요. 채팅 채널은 구독이 Telegram, Discord, Slack 또는 다른 채널로 전달될 때만 필요합니다.',
    restarting: 'Hermes를 다시 시작하는 중...',
    restartNeeded: '웹훅이 켜졌습니다. 이벤트 수신을 시작하려면 Hermes를 다시 시작하세요.',
    restartGateway: 'Hermes 다시 시작',
    restartFailed: (detail: string) => `Hermes를 다시 시작하지 못했습니다${detail}`,
    enabledRestarting: '웹훅이 켜졌습니다. Hermes를 다시 시작하는 중...'
  },
  profiles: {
    close: '에이전트 닫기',
    title: '에이전트',
    count: count => `에이전트 ${count}개`,
    search: '에이전트 검색...',
    loading: '에이전트를 불러오는 중...',
    newProfile: '새 에이전트',
    importProfile: '에이전트 가져오기…',
    exportProfile: '에이전트 내보내기…',
    imported: '에이전트를 가져왔습니다',
    exported: '에이전트를 내보냈습니다',
    failedImport: '에이전트를 가져오지 못했습니다',
    failedExport: '에이전트를 내보내지 못했습니다',
    exportNeedsHost: name =>
      `브라우저에서는 에이전트 아카이브를 저장할 수 없습니다. Hermes가 실행 중인 기기에서 다음을 실행하세요: hermes profile export ${name}`,
    allProfiles: '모든 에이전트',
    showAllProfiles: '모든 에이전트 표시',
    manageProfiles: '에이전트 관리…',
    connectGateway: '기기 관리…',
    fleet: {
      allOnGateway: '이 기기의 모든 에이전트',
      gateway: gateway => `${gateway}의 에이전트`,
      localDevice: '이 기기(로컬 백엔드 — Hermes가 없으면 설치하고, 있으면 새 채팅을 엽니다)',
      installDeviceDesc:
        'Hermes를 로컬에 설치한 뒤 이 컴퓨터에서 새 채팅을 엽니다. 확인하기 전에는 아무것도 설치되지 않습니다.'
    },
    remoteOverride: {
      description: '이 에이전트의 채팅은 이 컴퓨터가 아니라 선택한 원격 Hermes에서 실행됩니다.',
      collisionWarning: (label: string) =>
        `설정에 이름이 “${label}”인 기기가 이미 있습니다. 이 에이전트 연결은 별개이며 그 기기를 변경하지 않습니다.`,
      confirmTitle: '이 에이전트를 원격 기기에 연결할까요?',
      savedTitle: '에이전트 연결됨',
      menuItem: '원격 기기에 연결…',
      title: profile => `${profile}를 원격 기기에 연결`,
      confirmNote: (profile, host) =>
        `${profile}의 새 채팅은 ${host}에서 실행됩니다. 명령 실행과 파일 읽기는 이 컴퓨터가 아니라 그 컴퓨터에서 이루어집니다. 신뢰하는 기기에만 연결하세요.`,
      authFailedTitle: '원격 기기가 저장된 토큰을 거부했습니다'
    },
    defaultProfile: '기본 에이전트',
    defaultDescription: 'Hermes를 열 때와 새 채팅에 사용됩니다. 기존 채팅은 원래의 에이전트에 남습니다.',
    failedSetDefault: '기본 에이전트를 설정하지 못했습니다',
    noProfiles: '아직 에이전트가 없습니다.',
    selectPrompt: '세부 정보를 보려면 에이전트를 선택하세요.',
    refresh: '에이전트 새로고침',
    refreshing: '에이전트 새로고침 중',
    soulDesc: '이 에이전트의 동작을 안내하는 지침입니다.',
    soulMissing:
      '이 에이전트에는 아직 SOUL.md가 없습니다. 아래에 지침을 추가하고 저장하면 만들어집니다. config.yaml의 성격 프리셋은 별도로 관리됩니다.',
    soulPlaceholder: mode => `이 에이전트에 대한 지침입니다.\n비워 두면 ${mode} 기본값을 유지합니다.`,
    deleteTitle: '에이전트를 삭제할까요?',
    createDesc: '각 에이전트는 자신만의 지침, 설정, 스킬, 채팅을 갖습니다.',
    cloneFromDesc: '선택한 에이전트의 설정, 스킬, SOUL.md 지침을 복사합니다.',
    cloneFromDefaultDesc: '기본 에이전트의 설정, 스킬, SOUL.md 지침을 복사합니다.',
    createAction: '에이전트 만들기',
    renameTitle: '에이전트 이름 변경',
    renameDescPrefix: '이름을 변경하면 에이전트의 디렉터리와 다음 위치의 래퍼 스크립트가 업데이트됩니다: ',
    displayNameDesc: '앱 전체에 표시되는 표시 이름을 설정합니다. 내부 ID는 "default"로 유지됩니다.',
    created: '에이전트를 만들었습니다',
    renamed: '에이전트 이름을 변경했습니다',
    deleted: '에이전트를 삭제했습니다',
    failedLoad: '에이전트를 불러오지 못했습니다',
    failedDelete: '에이전트를 삭제하지 못했습니다',
    failedCreate: '에이전트를 만들지 못했습니다',
    failedRename: '에이전트 이름을 변경하지 못했습니다',
    status: {
      unread: count => (count === 1 ? '읽지 않은 채팅 1개' : `읽지 않은 채팅 ${count}개`),
      needsInput: count => (count === 1 ? '답변이 필요한 채팅 1개' : `답변이 필요한 채팅 ${count}개`),
      working: count => (count === 1 ? '실행 중인 채팅 1개' : `실행 중인 채팅 ${count}개`)
    }
  },
  cron: {
    close: '루틴 닫기',
    title: '루틴',
    count: count => `루틴 ${count}개`,
    search: '루틴 검색...',
    loading: '루틴을 불러오는 중...',
    editJob: '루틴 편집',
    newCron: '새 루틴',
    emptyDescNew: '선택한 시간에 프롬프트를 자동으로 실행하고 결과를 원하는 대상으로 보냅니다.',
    emptyTitleNew: '아직 루틴이 없습니다',
    actionsTitle: '루틴 작업',
    resume: '루틴 다시 시작',
    pause: '루틴 일시 중지',
    edit: '루틴 편집',
    deleteTitle: '루틴을 삭제할까요?',
    deleteDescSuffix: '을 영구적으로 삭제합니다. 더 이상 실행이 시작되지 않습니다.',
    resumed: '루틴을 다시 시작했습니다',
    paused: '루틴을 일시 중지했습니다',
    triggered: '루틴을 실행했습니다',
    deleted: '루틴을 삭제했습니다',
    created: '루틴을 만들었습니다',
    updated: '루틴을 업데이트했습니다',
    failedLoad: '루틴을 불러오지 못했습니다',
    failedUpdate: '루틴을 업데이트하지 못했습니다',
    failedTrigger: '루틴을 실행하지 못했습니다',
    failedDelete: '루틴을 삭제하지 못했습니다',
    failedSave: '루틴을 저장하지 못했습니다',
    editTitle: '루틴 편집',
    createTitle: '새 루틴',
    createDesc:
      '일정에 따라 프롬프트를 자동으로 실행합니다. cron 구문이나 "every 15 minutes" 같은 자연어 표현을 사용하세요.',
    scriptOnlyEditHint: '이 루틴은 AI 프롬프트가 아니라 스크립트를 실행합니다. 루틴 ID:',
    createAction: '루틴 만들기',
    tabs: {
      jobs: '루틴'
    },
    blueprints: {
      dialogDesc: '세부 정보를 입력하고 실행 시점을 설정하세요.',
      scheduled: '블루프린트로 루틴을 만들었습니다'
    }
  },
  sidebar: {
    hidePinnedDetails: '에이전트와 머신 숨기기',
    showPinnedDetails: '에이전트와 머신 표시',
    filter: {
      profile: '에이전트'
    },
    gatewayGroups: {
      grouping: '기기 및 에이전트',
      aliasHint: '표시 이름만 바뀌며 기기와 에이전트의 이름은 그대로입니다.'
    },
    profileRail: '에이전트 레일',
    nav: {
      cron: '루틴',
      'new-session': '새 채팅',
      artifacts: '라이브러리'
    },
    cronJobs: '루틴',
    storageCorrupt: {
      action: '이 에이전트의 Hermes를 종료한 뒤 파일을 변경하지 말고 확인하거나, 스냅샷을 복원하세요:',
      title: '채팅 데이터베이스가 손상되었습니다',
      body: profiles =>
        `Hermes가 ${profiles}의 채팅 기록을 모두 읽을 수 없습니다. 이 목록에 없는 채팅은 삭제된 것이 아니라, 저장된 파일이 손상된 것입니다.`
    },
    projects: {
      createdInPreviousContext:
        '이전 연결 또는 에이전트에서 만든 프로젝트입니다. 찾으려면 다시 전환하세요. IDEA.md는 작성되지 않았습니다.',
      showAllSessions: '모든 채팅 표시',
      moveFailed: '채팅을 이동하지 못했습니다',
      toggle: (label, open) => `${label} 채팅 ${open ? '표시' : '숨기기'}`,
      showAllCount: count => `채팅 ${count}개 모두 표시`
    },
    row: {
      ownedByProfile: profile => `에이전트: ${profile}`,
      copyIdFailed: '채팅 ID를 복사하지 못했습니다',
      pinFailed: '채팅을 고정하지 못했습니다',
      unpinFailed: '채팅 고정을 해제하지 못했습니다',
      sessionActions: '채팅 작업',
      sessionRunning: '채팅 실행 중',
      renameTitle: '채팅 이름 변경',
      untitledPlaceholder: '제목 없는 채팅',
      deleteTitle: '채팅을 삭제할까요?',
      deleted: '채팅을 삭제했습니다'
    },
    searchAria: '채팅 검색',
    searchPlaceholder: '채팅 검색…',
    noMatch: query => `“${query}”와 일치하는 채팅이 없습니다.`,
    sessions: '채팅',
    groupAriaGrouped: '채팅을 단일 목록으로 표시',
    groupAriaUngrouped: '작업 공간별로 채팅 그룹화',
    showSessions: '채팅 표시',
    groupTitleGrouped: '채팅 그룹 해제',
    projectEmpty: '아직 채팅이 없습니다',
    projectLoadFailed: '채팅을 불러오지 못했습니다',
    noSessions: '아직 채팅이 없습니다',
    noFilterMatches: '이 필터와 일치하는 채팅이 없습니다',
    newSessionIn: label => `${label}에서 새 채팅`
  },
  composer: {
    voiceEngineGeminiLive: 'Gemini Live(전이중, 에이전트에 위임)',
    voiceEngineGrokLive: 'Grok Voice(전이중, 에이전트에 위임)',
    voiceEngineElevenLabsLive: 'ElevenLabs Realtime(전이중, 에이전트에 위임)',
    portalPlaceholders: [
      agent => `${agent}에게 무엇이든 물어보세요`,
      agent => `${agent}에게 작업을 맡겨 보세요`,
      agent => `${agent}와 함께 루틴을 만들어 보세요`
    ],
    voiceEngineChained: '음성 인식 + 에이전트 음성',
    voiceEngineLive: 'GPT-Live(전이중, 에이전트에게 위임)',
    commandDescs: {
      '/export': '에이전트(설정, 스킬, 테마)를 공유 가능한 아카이브로 내보내기',
      '/import': '에이전트 아카이브를 새 에이전트로 가져오기',
      '/goal': '달성될 때까지 여러 턴에 걸쳐 에이전트가 작업할 지속 목표 설정',
      '/profile': '활성 에이전트 전환',
      '/platform': '실패한 메시징 연결을 일시 중지, 재개하거나 나열',
      '/clear': '새 채팅 시작',
      '/resume': '저장된 채팅 다시 시작',
      '/topic': 'Telegram DM 토픽 채팅 켜기 또는 확인',
      '/title': '현재 채팅 이름 변경',
      '/handoff': '이 채팅을 메시징 플랫폼으로 넘기기',
      '/bg': '별도의 백그라운드 채팅에서 프롬프트 실행',
      '/heartbeat': '유휴 상태일 때 이 채팅에 다시 들어오는 반복 프롬프트 설정',
      '/loop': '이 채팅에서 반복 간격으로 프롬프트 다시 실행',
      '/status': '현재 채팅 상태 표시',
      '/model': '이 채팅의 모델 전환'
    },
    attachUrlDesc: '에이전트가 해당 페이지를 가져와 이번 턴의 컨텍스트로 포함합니다.',
    queueLostDiscardTip:
      'Hermes가 턴 도중에 다시 시작되어 이 턴을 끝낼 수 없습니다. 뒤에 대기 중인 턴이 실행되도록 이 턴을 버리세요.',
    newSessionPlaceholders: [
      '무엇을 만들까요?',
      '에이전트에게 작업을 맡겨 보세요',
      '무슨 생각을 하고 계세요?',
      '필요한 것을 설명해 주세요',
      '무엇부터 해결할까요?',
      '무엇이든 물어보세요',
      '목표로 시작해 보세요'
    ],
    queueDroppedBody:
      '반복된 시도 후에도 채팅을 다시 시작할 수 없어 이 백그라운드 대기열 항목이 제외되었습니다. 대기열의 다른 항목은 영향을 받지 않았습니다.',
    browseAllSessions: '모든 채팅 둘러보기…',
    sessionControls: '채팅 제어'
  },
  statusStack: {
    coding: {
      agentShip: '에이전트에게 PR을 열도록 요청'
    },
    control: {
      waitSession: target => `채팅 ${target}을 기다리는 중`,
      loopDeferredNotice: '현재 활성 목표가 채팅을 제어하고 있습니다.',
      continuationBusy:
        '목표를 다시 시작했습니다 — 채팅이 사용 중이니 계속하려면 먼저 현재 답변을 중지하세요(중지 버튼 또는 Esc)',
      controlUnavailable: msg => `채팅 제어를 사용할 수 없음: ${msg}`
    }
  },
  install: {
    setupChoiceDesc: '이 앱을 이미 Hermes가 실행 중인 기기에 연결하거나, 이 컴퓨터에 Hermes를 로컬로 설치하세요.',
    setupChoiceDescLocal: '이 컴퓨터에 Hermes를 설치하거나, 이미 Hermes가 실행 중인 기기에 연결하세요.',
    remoteSetupDesc: '기기 URL을 입력하세요. Hermes Desktop이 토큰이 필요한지 브라우저 로그인이 필요한지 감지합니다.',
    remoteUrlTitle: '기기 URL',
    remoteUrlDesc: '기기에 있는 Hermes의 기본 URL을 사용하세요. 원격이면 https://를 포함하세요.',
    probing: '기기 인증 방식을 감지하는 중...',
    authNeedsOauth: provider => `이 기기를 테스트하기 전에 ${provider}로 로그인하세요.`,
    enterUrlFirst: '먼저 기기 URL을 입력하세요.',
    tokenDesc: '원격 기기의 Hermes .env 파일에 있는 세션 토큰을 붙여넣으세요.',
    incompleteSignInTest: 'OAuth를 사용하는 이 기기를 테스트하기 전에 로그인하세요.',
    incompleteTokenTest: '이 기기를 테스트하기 전에 세션 토큰을 입력하세요.',
    connectExistingDesc: '세션 토큰이나 브라우저 로그인으로 원격 기기를 사용합니다. 로컬 설치는 시작되지 않습니다.',
    remoteUrlPlaceholder: 'https://hermes.example.com'
  },
  onboarding: {
    headerTitle: '에이전트를 설정해 볼까요'
  },
  shell: {
    gatewayMenu: {
      gateway: '기기',
      reconnectGateway: '기기 다시 연결',
      machineSettings: '기기',
      restartTitle: '이 기기에서 Hermes를 다시 시작할까요?',
      switchToMachine: '이 기기로 전환',
      restartBody: '이 기기에서 실행 중인 턴이 중지됩니다. 몇 초 후에 다시 올라오며 자동으로 다시 연결됩니다.'
    },
    approvalMode: {
      perProfile: '에이전트별',
      perProfileDescription: '승인 모드는 에이전트별로 설정됩니다. 모드를 변경하려면 에이전트를 여세요.'
    },
    statusbar: {
      gateway: '기기',
      gatewayTitle: '기기',
      cron: '루틴',
      openCron: '루틴 열기',
      toggleSessionTimer: '채팅 타이머',
      cacheHitRateTitle: '이 채팅의 프롬프트 캐시 적중률 — 캐시된 토큰은 비용이 적으므로 높을수록 저렴합니다'
    }
  },
  rightSidebar: {
    terminalGatewayRemoved: '제거된 기기',
    terminalGatewayRemovedBody: '이 터미널이 실행되던 기기가 제거되어 다시 열 수 없습니다. 이 탭을 닫으세요.',
    terminalGatewayNoShellBody: '이 기기에는 셸 접근 권한이 없어 이 터미널을 다시 열 수 없습니다. 이 탭을 닫으세요.',
    terminalGatewayTooOldBody:
      '이 기기의 Hermes가 너무 오래되어 원격 터미널을 지원하지 않습니다. 그곳에서 Hermes를 업데이트한 뒤 새 터미널을 여세요.',
    terminalGatewayUnresolvedBody:
      '데스크톱이 저장된 기기를 불러오지 못해 이 터미널을 아직 열 수 없습니다. 기기를 불러오면 열립니다.'
  },
  preview: {
    saveScopeChanged: '이 초안을 저장하려면 원래의 연결과 에이전트로 다시 전환하세요.',
    web: {
      restarting: '에이전트가 서버를 다시 시작하는 중...',
      askRestart: '에이전트에게 서버를 다시 시작하도록 요청',
      lookingRestart: taskId => `에이전트가 다시 시작할 미리보기 서버를 찾는 중(${taskId})`,
      restartingMessage: '에이전트가 백그라운드에서 작업 중입니다. 진행 상황은 미리보기 콘솔에서 확인하세요.',
      blankPageBody: '위에 주소를 입력해 탐색하거나, 에이전트에게 페이지를 열도록 요청하세요.',
      finishedRestarting: message => `에이전트가 미리보기 서버를 다시 시작했습니다${message ? `: ${message}` : ''}`,
      restartFailedMessage: '에이전트가 서버를 다시 시작하지 못했습니다.',
      stillWorking:
        '에이전트가 아직 작업 중이지만 다시 시작 결과는 아직 도착하지 않았습니다. 서버 명령이 포그라운드에서 실행 중일 수 있습니다.'
    }
  },
  interfaceMode: {
    hint: '표시되는 내용을 바꿀 뿐, 에이전트가 할 수 있는 일은 바뀌지 않습니다.',
    simple: {
      description: '에이전트와 대화하기 위한 모드입니다. 사이드바와 채팅만 있고 터미널, 파일, diff 창은 없습니다.'
    }
  },
  assistant: {
    thread: {
      loadingResponse: '에이전트가 응답을 불러오는 중',
      errorLayers: {
        generic: '에이전트가 이 답변을 끝내지 못했습니다',
        runtime: '에이전트에 문제가 발생했습니다'
      },
      errorLayerBodies: {
        generic: '에이전트가 답변하는 동안 문제가 발생했습니다. 다시 시도하거나, 계속되면 세부 정보를 복사하세요.'
      },
      errorCodes: {
        no_reply: {
          body: '에이전트가 이 턴을 마쳤지만 이 창에 답변이 도착하지 않았습니다. 다시 시도해 답변을 다시 받으세요.'
        },
        loop_error: {
          title: '에이전트가 이 단계를 끝내지 못했습니다'
        },
        SESSION_OWNER_BUSY: {
          title: '에이전트가 이 채팅에서 작업 중입니다'
        },
        cron_session_read_only: {
          title: '이 채팅은 루틴에 속해 있습니다',
          body: '이 채팅은 루틴만 실행합니다. 보낸 메시지는 실행되지 않았습니다. 새 채팅을 시작해 보내세요.'
        },
        SESSION_OWNER_UNCONFIRMED: {
          body: 'Hermes가 제때 메시지를 확인하지 못했습니다. 대기열에 들어갔다면 이전 턴이 끝나거나 해결된 뒤에 실행됩니다. 다시 보내기 전에 채팅을 확인하세요.'
        },
        launch_credentials_unavailable: {
          body: '이 채팅은 이후에 변경되었거나 제거된 API 키로 시작되어 메시지가 전송되지 않았습니다. 열려 있는 채팅은 스스로 다른 키로 바뀌지 않습니다. 현재 키를 사용하려면 새 채팅을 시작하세요.'
        }
      },
      errorToastTitle: '에이전트가 답변을 끝내지 못했습니다',
      loadingSession: '채팅을 불러오는 중',
      errorStartNewSession: '새 채팅 시작'
    },
    approval: {
      access: {
        alwaysDescription:
          '이 폴더가 이 에이전트의 샌드박스에 추가됩니다. Hermes는 어떤 채팅에서도 이 폴더에 대해 다시 묻지 않습니다.'
      },
      network: {
        alwaysDescription:
          '이 사이트가 이 에이전트의 허용 사이트에 추가됩니다. Hermes는 어떤 채팅에서도 이 사이트에 대해 다시 묻지 않습니다.'
      },
      timedOutSystemLine:
        '승인 시간이 초과되어 명령이 실행되지 않았습니다. 에이전트에게 다시 시도하도록 요청하거나, 설정 → 안전 → 승인 제한 시간에서 제한을 늘리세요.',
      alwaysDescription: pattern =>
        `“${pattern}” 패턴이 영구 허용 목록(~/.hermes/config.yaml)에 추가됩니다. 에이전트는 이 채팅과 이후의 모든 채팅에서 이와 같은 명령에 대해 다시 묻지 않습니다.`,
      allowSession: '이 채팅에서 허용'
    },
    themePicker: {
      basicDetail: '에이전트와 대화하기 위한 모드입니다.'
    },
    catalogInstall: {
      targetProfile: profile => `${profile} 에이전트에 설치됩니다`
    },
    tool: {
      cronRow: {
        running: '루틴 설정 중',
        leftOutUnnamed: '루틴 하나를 제외함',
        done: {
          create: name => `"${name}" 설정함`
        },
        unnamed: {
          create: '루틴을 설정함',
          update: '루틴을 업데이트함',
          remove: '루틴을 제거함',
          pause: '루틴을 일시 중지함',
          resume: '루틴을 다시 시작함'
        }
      },
      titles: {
        cronjob: {
          done: '루틴',
          pending: '루틴 설정 중',
          pendingAction: '설정 중'
        },
        session_search_recall: {
          done: '채팅 기록 검색함',
          pending: '채팅 기록 검색 중'
        }
      }
    },
    mcpSetup: {
      reloadFailed: '서버는 저장되었지만 MCP 도구를 다시 불러오지 못했습니다 — 다음 채팅에서 로드됩니다'
    }
  },
  prompts: {
    sudoInstallDesc:
      '에이전트가 해당 기기에 Agent Screen 패키지(TigerVNC + Xfce)를 설치하려면 sudo 비밀번호가 필요합니다. 비밀번호는 그 기기로만 전송됩니다.',
    secretDesc: '에이전트가 계속하려면 자격 증명이 필요합니다.',
    vaultSaveDesc: origin =>
      `에이전트가 ${origin}의 로그인 페이지에 도달했지만 해당 로그인 정보가 없습니다. 여기에 한 번 입력하세요. 이 기기에서 암호화되며, 모델이 비밀번호를 보지 못한 채 페이지에 입력됩니다.`,
    vaultCodeDesc: site =>
      `${site}에서 일회용 코드(문자 메시지, 이메일 또는 인증 앱)를 요청하고 있습니다. 여기에 입력하면 에이전트가 페이지에 입력하며, 모델은 코드를 보지 못합니다.`,
    vaultCodeFootnote:
      '팁: 설정 → 비밀번호 및 로그인에서 인증 키를 이 로그인 정보와 함께 저장하면 에이전트가 코드를 대신 입력합니다.',
    sudoDesc:
      'sudo 비밀번호를 입력하기 전에 명령을 확인하세요. 비밀번호는 명령을 실행하는 에이전트에게 전송되며 이 채팅 동안 캐시됩니다.'
  },
  desktop: {
    profileStatus: current =>
      `에이전트: ${current}. 다른 에이전트와 채팅을 시작하려면 /profile <name> 또는 "새 채팅" 선택기를 사용하세요.`,
    unknownProfile: '알 수 없는 에이전트',
    noProfileNamed: (target, available) => `"${target}"라는 에이전트가 없습니다. 사용 가능: ${available}`,
    newChatsProfile: name => `새 채팅은 에이전트 ${name}을 사용합니다.`,
    setProfileFailed: '에이전트를 설정하지 못했습니다',
    resumeStrandedBody:
      '이 채팅과의 연결이 실패했고 자동 재시도도 중단되었습니다. 기기에서 Hermes가 실행 중인지 확인한 뒤 다시 시도하세요.',
    poolSlotTimeoutBody:
      '이 컴퓨터의 제한에 비해 동시에 실행 중인 에이전트가 너무 많습니다. 설정 → 고급에서 제한을 늘리거나, 하나가 끝날 때까지 기다린 뒤 다시 시도하세요.',
    sessionUnavailable: '채팅을 사용할 수 없음',
    createSessionFailed: '새 채팅을 만들지 못했습니다',
    yoloSystem: active => `이 채팅의 YOLO ${active ? '켜짐' : '꺼짐'}`,
    resumeStrandedTitle: '이 채팅을 불러오지 못했습니다',
    sessionBusy: '채팅 사용 중',
    cwdStagedMessage: '이 활성 채팅에 cwd 변경 사항을 적용하려면 데스크톱 백엔드를 다시 시작하세요.',
    sessionExported: '채팅을 내보냈습니다',
    sessionExportFailed: '채팅을 내보내지 못했습니다',
    sessionOpenFailed: '이 채팅을 열지 못했습니다',
    sessionReconnectFailed: '이 채팅에 다시 연결하지 못했습니다'
  },
  tips: {
    items: {
      skills: {
        text: '스킬은 작업에 필요할 때 에이전트가 불러오는 지침 폴더입니다.'
      },
      messaging: {
        title: '자리를 비워도 함께하는 에이전트'
      },
      artifacts: {
        title: '에이전트가 만든 모든 것',
        text: '모든 채팅의 이미지, 파일, 링크가 라이브러리에 모입니다.'
      },
      cron: {
        text: '루틴은 매시간, 매일 밤 또는 cron 표현식에 따라 프롬프트를 실행합니다.'
      },
      profiles: {
        title: '에이전트는 서로 독립적입니다',
        text: '각 에이전트는 자신만의 지침, 설정, 메모리, 채팅을 갖습니다.'
      },
      'command-palette': {
        text: '채팅, 설정, 스킬, 명령 모두 팔레트에서 찾을 수 있습니다.'
      }
    }
  },
  sessionImport: {
    action: '채팅 가져오기',
    search: '불러온 채팅 검색',
    scanError: '채팅을 찾지 못했습니다',
    emptyHelp: '이 기기의 Claude Code 및 Codex 채팅이 여기에 표시됩니다.',
    searchHelp: '다른 제목이나 폴더를 시도하거나 채팅을 더 불러오세요.',
    more: '채팅 더 불러오기',
    chooseHelp: 'Hermes로 가져오기 전에 기록을 읽어 볼 채팅을 선택하세요.'
  },
  titlebar: {
    searchTitle: '채팅, 보기, 작업 검색',
    unreadSessions: count => (count === 1 ? '읽지 않은 채팅 1개' : `읽지 않은 채팅 ${count}개`)
  },
  skillDeepLink: {
    installDescription: '이 스킬은 새 채팅에서 사용할 수 있게 됩니다. 신뢰하는 소스만 설치하세요.'
  },
  artifacts: {
    search: '라이브러리 검색...',
    refresh: '라이브러리 새로고침',
    refreshing: '라이브러리 새로고침 중',
    indexing: '최근 채팅 출력을 색인하는 중',
    noArtifactsTitle: '라이브러리에 아직 아무것도 없습니다',
    noArtifactsDesc: '채팅에서 생성된 이미지와 파일 출력이 여기에 표시됩니다.',
    failedLoad: '라이브러리를 불러오지 못했습니다',
    colSession: '채팅'
  },
  artifactPreview: {
    missingTitle: '항목을 사용할 수 없음',
    missingBody: '이 항목은 더 이상 라이브러리에 없습니다.'
  },
  updates: {
    applyStatus: {
      noReturn:
        '백엔드가 다시 온라인 상태가 되지 않았습니다. 업데이트가 완료되지 않았을 수 있으니 Hermes가 실행 중인 기기를 확인하세요.'
    }
  },
  freeTier: {
    busyBody: wait =>
      `Nous 서비스가 바빠서 Hermes가 로그인을 완료하지 못했습니다. ${wait} 후에 다시 시도하세요. 그동안 채팅은 그대로 남아 있습니다.`,
    unreachableBody:
      'Hermes가 Nous 서비스에 연결하지 못해 로그인을 완료하지 못했습니다. 인터넷 연결을 확인하고 다시 시도하세요. 채팅은 그대로 남아 있습니다.',
    setupFailed: {
      locked: '이 채팅은 로그인하지 않으면 계속할 수 없습니다. 계속하려면 로그인하거나 무료 Nous 계정을 만드세요.'
    }
  },
  zones: {
    closeRunningBody:
      '이 채팅은 아직 작업 중이거나 입력을 기다리고 있습니다. 탭을 닫으면 숨겨지며, 채팅은 진행 상황을 유지하고 사이드바에서 다시 열 수 있습니다.',
    newSessionTab: '새 채팅 탭'
  }
}
