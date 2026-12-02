import type { TranslationOverrides } from './define-locale'
import { zhHantDesktopCommands } from './zh-hant_desktop_commands'
import { zhHantSessionCommands } from './zh-hant_session_commands'

export const zhHantBoot = {
  boot: {
    ready: 'Hermes Desktop 已就緒',
    desktopBootFailedWithMessage: message => `桌面啟動失敗：${message}`,
    steps: {
      connectingGateway: '正在連線桌面閘道',
      loadingSettings: '正在載入 Hermes 設定',
      loadingSessions: '正在載入最近工作階段',
      retryingRemoteBackend: '正在重新連線遠端 Hermes 後端…',
      startingDesktopConnection: '正在啟動桌面連線',
      startingHermesDesktop: '正在啟動 Hermes Desktop…'
    },
    // Webapp 的啟動文字：瀏覽器分頁不稱作桌面應用程式（lib/boot-copy）。
    webapp: {
      ready: 'Hermes 已就緒',
      steps: {
        startingConnection: '正在啟動連線',
        startingHermes: '正在啟動 Hermes…'
      }
    },
    errors: {
      backgroundExited: 'Hermes 背景程序已結束。',
      backgroundExitedDuringStartup: 'Hermes 背景程序在啟動期間結束。',
      backendStopped: '後端已停止',
      desktopBootFailed: '桌面啟動失敗',
      gatewayConnectionLost: '與閘道的連線已中斷',
      gatewayConnectionLostDetail:
        'Still retrying in the background. You can keep reading and drafting — open Gateway settings if this persists.',
      gatewaySignInRequired: '需要閘道登入',
      ipcBridgeUnavailable: '桌面 IPC 橋接器不可用。'
    },
    failure: {
      title: 'Hermes 無法啟動',
      description: '背景閘道未啟動。請嘗試下面的復原步驟。這裡的操作不會刪除您的聊天或設定。',
      remoteTitle: '需要重新登入遠端閘道',
      remoteDescription: '您的遠端閘道工作階段已過期。請重新登入以重新連線。這裡的操作不會刪除您的聊天或設定。',
      retry: '重試',
      repairInstall: '修復安裝',
      useLocalGateway: '使用本機閘道',
      gatewaySettings: '閘道設定',
      back: '返回',
      openLogs: '開啟記錄',
      repairHint: '修復會重新執行安裝程式，在新機器上可能需要幾分鐘。',
      remoteSignInHint: signInLabel =>
        `先登出已儲存的遠端瀏覽器工作階段，然後開啟${signInLabel}。使用本機閘道可切換至內建後端。`,
      signOutAndSignIn: '登出並重新登入',
      remoteFailureHint: '在「閘道設定」中檢查閘道 URL 與登入，或切換至本機閘道。',
      cloudDownTitle: 'Nous Cloud 代理已停機',
      cloudDownDescription:
        '此閘道連線的 Nous 託管雲端代理正在回傳伺服器錯誤。無法在此處重新啟動——請檢查其狀態、切換至本機閘道，或取得支援。',
      cloudDownHint: '使用下方按鈕開啟 Nous Portal（檢視執行個體狀態與操作）或加入 Discord 取得支援。',
      cloudDownCheckPortal: '查看 Portal 狀態',
      cloudDownDiscord: '在 Discord 取得協助',
      hideRecentLogs: '隱藏最近記錄',
      showRecentLogs: '顯示最近記錄',
      signedInTitle: '已登入',
      signedInMessage: '正在重新連線至遠端閘道…',
      signInIncompleteTitle: '登入未完成',
      signInIncompleteMessage: '登入視窗在驗證完成前關閉。',
      signInFailed: '登入失敗',
      signInToRemoteGateway: '登入遠端閘道',
      signInWithProvider: provider => `使用 ${provider} 登入`,
      identityProvider: '您的身分提供方'
    }
  },

  keepAwakeOffer: {
    title: '電腦在 Hermes 工作時進入了睡眠',
    message: 'Hermes 可以在工作執行時保持電腦喚醒。螢幕仍會照常關閉，使用電池時電腦仍可能進入睡眠。',
    action: '執行期間保持喚醒'
  },
  remoteDisplayBanner: {
    message: reason => `軟體繪圖已啟用 — 偵測到遠端顯示（${reason}）。為防止畫面閃爍，已停用 GPU 加速。`
  },
  butterbar: {
    goTo: (index, total) => `顯示第 ${index} 則通知，共 ${total} 則`,
    legal: {
      before: '使用 Hermes Agent 即表示受我們的',
      terms: '服務條款',
      between: '和',
      privacy: '隱私權政策',
      after: '約束。'
    }
  },
  promptNotices: {
    legacySendUnconfirmed: '此伺服器無法確認這則訊息先前的傳送，它可能已經執行過。再次傳送前請先查看對話。',
    restoredDraftAttachmentsDropped: '未傳送訊息中的附件沒有還原。傳送前請重新附加。',
    mcpReloadDeferred: '此對話正忙：MCP 變更會在目前輪次結束並再次重新載入 MCP 後生效，或在重新開啟對話時生效',
    mcpReloadUnavailable: servers => `未能連線：${servers}`,
    compactedTurnUnavailable: '這則訊息在壓縮對話時已被摘要，無法再還原或編輯。',
    staleTurnUnavailable: '這則訊息已不在此對話的歷史記錄中。',
    sessionCommands: zhHantSessionCommands,
    desktopCommands: zhHantDesktopCommands
  },

  updates: {
    discontinuedTitle: '此版本的 Hermes 已停止支援',
    discontinuedBody: '此版本的 Hermes 已停止支援，可能無法正常運作——請解除安裝。您的資料仍保留在磁碟上。',
    channels: { stable: '穩定版', canary: '預覽版' },
    bundleSwapPending: '重新啟動以完成更新',
    bundleSwapPendingDesc:
      '更新後的應用程式已安裝完成，只需重新啟動 Hermes 即可載入新版本。聊天記錄和設定不會受到影響。',
    bundleSwapPendingAction: '重新啟動 Hermes',
    stages: {
      idle: '準備中…',
      prepare: '準備中…',
      fetch: '下載中…',
      pull: '快完成了…',
      pydeps: '收尾中…',
      update: '正在更新 Hermes…',
      rebuild: '正在重新建置桌面應用程式…',
      restart: '正在重新啟動 Hermes…',
      done: '更新完成',
      manual: '從終端機更新',
      guiSkew: '請更新桌面應用程式',
      error: '更新已暫停'
    },
    checking: '正在檢查更新…',
    checkFailedTitle: '無法檢查更新',
    tryAgain: '重試',
    notAvailableTitle: '更新不可用',
    unsupportedMessage: '此版本的 Hermes 無法在應用程式內自行更新。',
    connectionRetry: '請檢查網路連線後重試。',
    gitUnusable: 'Hermes 無法在這台電腦上執行 Git，因此無法檢查更新。',
    latestBody: '您正在執行最新版本。',
    versionDetailsDistributionStore: 'Microsoft Store',
    versionDetailsClient: '本裝置',
    versionDetailsBackend: '已連線的後端',
    latestBodyBackend: '後端正在執行最新版本。',
    allSetTitle: '已是最新版本',
    availableTitle: '有可用更新',
    availableBody: '新版 Hermes 已可安裝。',
    availableTitleBackend: '後端有可用更新',
    availableBodyBackend: '已連接的 Hermes 後端有新版本可安裝。',
    availableBodyNoChangelog: '已有新版本可用。此安裝方式無法顯示更新日誌。',
    updateNow: '立即更新',
    maybeLater: '稍後再說',
    moreChanges: count => `另有 ${count} 項變更。`,
    copyFullLog: '複製完整更新日誌',
    manualTitle: '從終端機更新',
    manualUnavailableTitle: '無法從這裡更新',
    manualBody: '您是從命令列安裝的 Hermes，因此更新也需要在那裡執行。請將此指令貼到終端機：',
    manualBodyBackend: 'Hermes 後端由本應用程式之外管理。請在託管它的伺服器上執行此指令：',
    manualPickedUp: '下次啟動 Hermes 時會使用新版本。',
    manualPickedUpBackend: '後端會在更新完成後載入新版本。',
    guiSkewTitle: '請更新桌面應用程式',
    guiSkewBody:
      '後端已更新，但此桌面應用程式套件未變更。請更新或重新安裝 Hermes 桌面應用程式（你的 AppImage / .deb / .rpm）以保持一致。',
    copy: '複製',
    copied: '已複製',
    done: '完成',
    applyingBody:
      'Hermes 更新程式會在自己的視窗中接管，並在完成後自動重新開啟 Hermes。更新期間請勿自行重新開啟 Hermes。',
    applyingBodyBackend: '遠端後端正在套用更新並將重新啟動。恢復後 Hermes 會自動重新連線。',
    applyingClose: '此視窗會在更新期間關閉，隨後 Hermes 會自動重新開啟。',
    errorTitle: '更新未完成',
    errorBody: '沒有資料遺失。您可以現在重試。',
    blockerTitle: '關閉本機預覽以更新 Hermes？',
    blockerBody: 'Hermes 需要在更新前停止這些本機預覽。這不會修改或刪除您的檔案。',
    foreignBlockerTitle: '關閉其他處理程序以更新 Hermes',
    foreignBlockerBody:
      'Hermes 無法安全地自動關閉這些處理程序。請關閉擁有這些處理程序的應用程式、終端機或服務，然後重試更新。',
    mixedBlockerBody: 'Hermes 可以關閉下方列出的本機預覽。其他處理程序必須手動關閉，更新才能繼續。',
    closePreviewsAndUpdate: '關閉預覽並更新',
    closePreviewsAndCheckAgain: '關閉預覽並重新檢查',
    localPreview: '本機預覽',
    portLabel: port => `連接埠 ${port}`,
    pidLabel: pid => `PID ${pid}`,
    technicalDetails: '技術詳細資料',
    notNow: '暫不',
    clientAlsoBehindTitle: '桌面應用版本落後',
    clientAlsoBehindMessage: '後端已是最新，但此桌面應用仍是舊版本。請更新以取得最新修復。',
    clientAlsoBehindAction: '更新桌面應用',
    everythingDispatched: '更新已派送',
    everythingSkipped: '已略過',
    everythingRowFailed: '更新失敗',
    everythingFanoutFailedTitle: '無法更新其他執行個體',
    changeLogNew: '新增功能',
    changeLogFixed: '修復',
    changeLogFaster: '更快',
    changeLogImproved: '改進',
    changeLogOther: '其他改進',
    changeLogFallbackLabel: '本次更新',
    changeLogFallbackItem: '改進與修復',
    applyStatus: {
      preparing: '正在更新後端…',
      pulling: '後端更新中…',
      restarting: '後端正在重新啟動以載入更新…',
      notAvailable: '此後端無法更新。',
      failed: '後端更新失敗。',
      noReturn: '後端未恢復連線。更新可能未完成——請檢查後端主機。'
    },
    // Restored About-card strings (moved from `settings.about.*` to `updates.*`).
    version: value => `版本 ${value}`,
    versionUnavailable: '版本不可用',
    checkNow: '立即檢查',
    seeWhatsNew: '查看新增內容',
    releaseNotes: '發行說明',
    onLatest: '你已是最新版本。',
    installing: '正在安裝更新。',
    cantReach: '無法連線到更新伺服器。',
    tapCheck: '點選「立即檢查」以尋找更新。',
    updateReady: count => `新更新已就緒（包含 ${count} 項變更）。`,
    updateReadyUnknown: '新更新已就緒。',
    lastChecked: age => `上次檢查：${age}`,
    never: '從未',
    justNow: '剛剛',
    minAgo: count => `${count} 分鐘前`,
    hoursAgo: count => `${count} 小時前`,
    daysAgo: count => `${count} 天前`,
    justNowSuffix: ' · 剛剛',
    bundleOutOfSync: '應用程式建置版本過舊',
    bundleOutOfSyncDesc:
      'Hermes 執行環境已更新,但桌面應用程式本身仍是舊建置——在應用程式更新之前,新的介面功能(如 Bot Mode)不會顯示。請執行下方的更新以重新建置應用程式。如果此警告仍未消除,請從最新的桌面安裝程式重新安裝。',
    bundleOutOfSyncAction: '取得安裝程式',
    checkingShort: '檢查中…'
  },

  install: {
    stageStates: {
      pending: '等待中',
      running: '安裝中',
      succeeded: '完成',
      skipped: '已略過',
      failed: '失敗'
    },
    oneTimeTitle: 'Hermes 需要一次性安裝',
    unsupportedDesc: platform =>
      `${platform} 暫不支援自動首次啟動安裝。請開啟終端機並執行下面的指令，然後重新啟動此應用程式。之後啟動會略過此步驟。`,
    installCommand: '安裝指令',
    copyCommand: '複製指令',
    viewDocs: '檢視安裝文件',
    installTo: '將安裝至',
    retryAfterRun: '我已執行 -- 重試',
    setupChoiceTitle: '設定 Hermes Desktop',
    setupChoiceDesc: '將此應用程式連線到您已執行的 Hermes 閘道，或在這台電腦上本機安裝 Hermes。',
    connectExistingTitle: '連線到現有 Hermes',
    connectExistingShort: '連線現有環境',
    connectExistingDesc: '使用工作階段權杖或瀏覽器登入連線遠端後端。不會啟動本機安裝。',
    installLocalTitle: '本機安裝 Hermes',
    installLocalDesc: '下載 Hermes、建立 Python 環境，並在這台電腦上執行後端。',
    localStartUnavailable: '無法啟動本機安裝。請重新啟動 Hermes Desktop 後再試一次。',
    remoteSetupTitle: '連線到現有 Hermes',
    remoteSetupDesc: '輸入閘道 URL。Hermes Desktop 會偵測需要權杖還是瀏覽器登入。',
    remoteUrlTitle: '閘道 URL',
    remoteUrlDesc: '使用 Hermes 閘道的基礎 URL；遠端位址請包含 https://。',
    remoteUrlPlaceholder: 'https://gateway.example.com/hermes',
    probing: '正在偵測閘道驗證方式...',
    probeError: '無法連線到該 Hermes 閘道。',
    identityProvider: '您的身分提供者',
    authTitle: '驗證',
    authNeedsOauth: provider => `測試此閘道前請先使用 ${provider} 登入。`,
    authSignedIn: '瀏覽器登入已完成。',
    connected: '已連線',
    signIn: '登入',
    signInWith: provider => `使用 ${provider} 登入`,
    enterUrlFirst: '請先輸入閘道 URL。',
    signInIncomplete: '驗證完成前登入視窗已關閉。',
    tokenTitle: '工作階段權杖',
    tokenDesc: '貼上遠端閘道 .env 檔案中的工作階段權杖。',
    pasteSessionToken: '貼上工作階段權杖',
    incompleteSignInTest: '測試此受 OAuth 保護的閘道前請先登入。',
    incompleteTokenTest: '測試此閘道前請輸入工作階段權杖。',
    testConnection: '測試連線',
    testSucceeded: (baseUrl, version) => `已連線到 ${baseUrl}${version ? ` (${version})` : ''}。`,
    applyRemote: '套用並重新連線',
    backToSetup: '返回',
    failedTitle: '安裝失敗',
    settingUpTitle: '正在設定 Hermes Agent',
    finishingTitle: '正在收尾',
    failedDesc:
      '某個安裝步驟失敗。在 Windows 上，如果另一個 Hermes CLI 或桌面執行個體正在執行，可能會出現這種情況。請停止正在執行的 Hermes 執行個體後重試。可查看下方的詳細資訊或 desktop 記錄中的完整記錄。',
    activeDesc: '這是一次性設定。Hermes 安裝程式正在下載相依套件並設定您的電腦。之後啟動會略過此步驟。',
    progress: (completed, total) => `${completed}/${total} 個步驟已完成`,
    currentStage: stage => ` -- 目前：${stage}`,
    fetchingManifest: '正在取得安裝程式 manifest...',
    error: '錯誤',
    hideOutput: '隱藏安裝程式輸出',
    showOutput: '顯示安裝程式輸出',
    lines: count => `${count} 行`,
    noOutput: '暫無輸出。',
    cancelling: '取消中...',
    cancelInstall: '取消安裝',
    transcriptSaved: '完整記錄已儲存至',
    copiedOutput: '已複製！',
    copyOutput: '複製輸出',
    reloadRetry: '重新載入並重試'
  },

  onboarding: {
    headerTitle: '開始設定 Hermes Agent',
    headerDesc: '連線模型提供方即可開始聊天。大多數選項只需一次點擊。',
    preparingInstall: 'Hermes 正在完成安裝。首次執行通常不到一分鐘。',
    starting: '正在啟動 Hermes…',
    lookingUpProviders: '正在查詢提供方...',
    collapse: '收合',
    otherProviders: '其他提供方',
    haveApiKey: '我有 API 金鑰',
    chooseLater: '稍後再選擇提供方',
    recommended: '建議',
    connected: '已連線',
    featuredPitch: '一個訂閱，300+ 前沿模型 — 執行 Hermes 的建議方式',
    fireworksPitch: '直接模型 API — Fireworks 託管的前沿模型',
    localModelsTitle: '本地執行模型',
    localModelsPitch: '無需帳號——下載模型，在本機執行',
    openRouterPitch: '一個金鑰，數百個模型 — 穩定的預設選擇',
    apiKeyOptions: {
      fireworks: { short: '直接模型 API', description: '直接存取 Fireworks AI 託管的模型。' },
      openrouter: { short: '一個金鑰，多個模型', description: '用一個金鑰存取數百個模型。適合新安裝的預設選擇。' },
      openai: { short: 'GPT 等級模型', description: '直接存取 OpenAI 模型。' },
      gemini: { short: 'Gemini 模型', description: '直接存取 Google Gemini 模型。' },
      xai: { short: 'Grok 模型', description: '直接存取 xAI Grok 模型。' },
      local: {
        short: '自託管',
        description: '將 Hermes 指向本機或自託管的 OpenAI 相容端點（vLLM、llama.cpp、Ollama 等）。'
      }
    },
    backToSignIn: '返回登入',
    getKey: '取得金鑰',
    replaceCurrent: '取代目前值',
    pasteApiKey: '貼上 API 金鑰',
    couldNotSave: '無法儲存憑證。',
    connecting: '連線中',
    update: '更新',
    flowSubtitles: {
      pkce: '開啟瀏覽器登入，然後回到這裡繼續',
      device_code: '在瀏覽器中開啟驗證頁面 — Hermes 會自動連線',
      external: '先在終端機登入一次，然後回來繼續聊天'
    },
    startingSignIn: provider => `正在為 ${provider} 啟動登入...`,
    verifyingCode: provider => `正在透過 ${provider} 驗證您的代碼...`,
    connectedProvider: provider => `${provider} 已連線`,
    connectedPicking: provider => `${provider} 已連線。正在選擇預設模型...`,
    signInFailed: '登入失敗，請重試。',
    signInExpired:
      '等待授權逾時。通常是因為登入頁面在開啟的分頁中卡住（伺服器端問題）——請在該頁面完成登入後重試。若仍失敗，請改用 API 金鑰或 CLI 方式。',
    pickDifferentProvider: '選擇其他提供方',
    signInWith: provider => `使用 ${provider} 登入`,
    openedBrowser: provider => `已在瀏覽器中開啟 ${provider}。`,
    authorizeThere: '請在那裡授權 Hermes。',
    copyAuthCode: '複製授權碼並貼到下方。',
    pasteAuthCode: '貼上授權碼',
    reopenAuthPage: '重新開啟授權頁面',
    waitingAuthorize: '等待您授權...',
    externalPending: provider => `${provider} 透過自己的 CLI 登入。請在終端機執行此指令，然後回來選擇「我已登入」：`,
    qwenOAuthDiscontinued:
      'Qwen OAuth 登入已停用。請在終端機執行此指令，選擇使用 API 金鑰的 Qwen 提供者，然後回來選擇「我已登入」：',
    signedIn: '我已登入',
    deviceCodeOpened: provider => `已在瀏覽器中開啟 ${provider}。請在那裡輸入此代碼：`,
    reopenVerification: '重新開啟驗證頁面',
    copy: '複製',
    defaultModel: '預設模型',
    freeTier: '免費層',
    pro: 'Pro',
    free: '免費',
    price: (input, output) => `${input} 輸入 / ${output} 輸出 每 Mtok`,
    change: '變更',
    startChatting: '開始',
    docs: provider => `${provider} 文件`,
    setupSlowTitle: '設定花費的時間比平常久。',
    setupSlowBody: 'Hermes 仍在背景中啟動。',
    continueWithoutSetup: '略過設定並繼續'
  },
  sessionPins: {
    pinFailed: '無法釘選工作階段',
    unpinFailed: '無法取消釘選工作階段'
  }
} satisfies Pick<
  TranslationOverrides,
  | 'boot'
  | 'remoteDisplayBanner'
  | 'butterbar'
  | 'promptNotices'
  | 'keepAwakeOffer'
  | 'updates'
  | 'install'
  | 'onboarding'
  | 'sessionPins'
>
