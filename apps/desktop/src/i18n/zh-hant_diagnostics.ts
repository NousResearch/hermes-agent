import type { TranslationOverrides } from './define-locale'

export const zhHantDiagnostics = {
  notifications: {
    region: '通知',
    providerAuth: {
      signInExpired: provider => `${provider} 登入已過期。請重新登入。`
    },
    hide: '隱藏',
    show: '顯示',
    more: count => `另外 ${count} 則通知`,
    clearAll: '全部清除',
    dismiss: '關閉通知',
    details: '詳細資訊',
    copyDetail: '複製詳情',
    copyDetailFailed: '無法複製通知詳情',
    backendOutOfDateTitle: '後端版本過舊',
    backendOutOfDateMessage: '您的 Hermes 後端早於目前的桌面版本，可能無法正常運作。請更新以保持一致。',
    desktopOutOfDateTitle: '應用程式版本過舊',
    desktopOutOfDateMessage: '此 Hermes 應用程式早於所連接的後端，可能無法正常運作。請更新應用程式以保持一致。',
    updateDesktopApp: '更新應用程式',
    installMethodUnsupportedTitle: '不受支援的安裝方式',
    updateHermes: '更新 Hermes',
    updateReadyTitle: '有可用更新',
    updateReadyMessage: count => `有 ${count} 項新變更可用。`,
    updateReadyMessageUnknown: '有新更新可用。',
    seeWhatsNew: '查看新增內容',
    mcp: {
      needsAuthTitle: 'MCP 伺服器需要重新驗證',
      needsAuthMessage: name => `${name} MCP 需要重新驗證。`,
      errorTitle: 'MCP 伺服器無法連線',
      errorMessage: name => `${name} MCP 健康檢查失敗。`,
      signIn: '登入',
      view: '檢視',
      disable: '停用',
      disabledMessage: name => `已停用 ${name} MCP。可隨時在「功能 → MCP」重新啟用。`,
      disableFailed: name => `無法停用 ${name} MCP。`
    },
    configIssues: {
      title: 'config.yaml 有問題',
      message: (count: number) => `Hermes 在 config.yaml 中發現 ${count} 個問題。修正前這些設定可能會被忽略。`
    },
    errors: {
      elevenLabsNeedsKey: 'ElevenLabs STT 需要 ELEVENLABS_API_KEY。',
      noSttProvider: '此智慧體沒有可用的語音轉文字供應商。請在 設定 → 語音 中選擇一個。',
      elevenLabsRejectedKey: 'ElevenLabs 拒絕了該 API 金鑰 (401)。',
      diskFull: '磁碟已滿 — 請騰出一些空間後再試。',
      gatewayAuthFailed: '閘道認證失敗 — 請檢查你的 API_SERVER_KEY。',
      methodNotAllowed: '桌面後端拒絕了該請求 (405 Method Not Allowed)。請嘗試重新啟動 Hermes Desktop。',
      microphonePermission: '麥克風權限已被拒絕。',
      tooLarge: '錯誤訊息過大，無法顯示。',
      errorPage: (status: null | number) =>
        status === null ? '伺服器傳回了錯誤。請再試一次。' : `伺服器傳回了錯誤 (${status})。請再試一次。`,
      openaiRejectedApiKey: 'OpenAI 拒絕了該 API 金鑰。',
      openaiTtsNeedsKey: 'OpenAI TTS 需要 VOICE_TOOLS_OPENAI_KEY 或 OPENAI_API_KEY。',
      codeSkewRestartRequired: '更新後此後端仍在執行舊程式碼。請重新啟動以載入新程式碼。',
      gatewayNoReply: 'Hermes 回應時間過長，可能正忙。請稍後再試。',
      gatewayDisconnected: '與 Hermes 的連線已中斷。它會自動重新連線；請稍後再試。',
      gatewayConnectionChanged: '處理過程中 Hermes 重新連線了。請再試一次。',
      gatewayNotConnected: 'Hermes 尚未連線。請稍後再試。',
      gatewayUnreachable: '無法連線到 Hermes。請確認它正在執行，然後再試一次。',
      gatewayRestarting: 'Hermes 正在重新啟動。請稍後再試。'
    },
    voice: {
      configureSpeechToText: '設定語音轉文字後即可使用語音模式。',
      couldNotStartSession: '無法啟動語音工作階段',
      autoFallback: (engine, vendor, next) =>
        `${engine} 無法使用你的 ${vendor} 帳戶啟動，因此這次通話自動改用${next}。`,
      authFallbackQuota: (engine, account, vendor) =>
        `你的 ${account} 語音額度已用完，因此這次 ${engine} 通話使用你的 ${vendor} API 金鑰（按分鐘計費）。`,
      authFallbackRefused: (engine, account, vendor) =>
        `你的 ${account} 方案拒絕了 ${engine}，因此這次通話使用你的 ${vendor} API 金鑰（按分鐘計費）。`,
      authFallbackToNous: (engine, account, vendor, fromKey) =>
        fromKey
          ? `你的 ${vendor} API 金鑰無法接通這次 ${engine} 通話，因此改用你的 Nous 額度（按秒計費）。`
          : `你的 ${account} 方案無法接通這次 ${engine} 通話，因此改用你的 Nous 額度（按秒計費）。`,
      subscriptionRefused: (engine, account, vendor, hasKey) =>
        hasKey
          ? `${engine} 無法使用你的 ${account} 方案啟動：語音額度已用完或方案不含語音。將 ${engine} 切換到你的 ${vendor} API 金鑰即可繼續。`
          : `${engine} 無法使用你的 ${account} 方案啟動：語音額度已用完或方案不含語音。新增 ${vendor} API 金鑰即可繼續。`,
      useApiKey: vendor => `使用 ${vendor} API 金鑰`,
      microphoneAccessDenied: '麥克風存取被拒絕。',
      microphoneConstraintsUnsupported: '此裝置不支援目前的麥克風限制條件。',
      microphoneFailed: '麥克風發生錯誤',
      microphoneInUse: '麥克風正被其他應用程式使用中。',
      microphoneNeedsHttps: '麥克風需要安全連線。請透過 HTTPS 或到 127.0.0.1 的 SSH 通道開啟 Webapp 後使用。',
      microphonePermissionDenied: '麥克風權限被拒絕。',
      microphoneBlockedByWindows:
        'Windows 正在封鎖麥克風。請在 Windows 設定 > 隱私權與安全性 > 麥克風中開啟 Hermes Agent（或傳統型應用程式），然後再試一次。',
      microphoneStartFailed: '無法開始麥克風錄音。',
      microphoneUnsupported: '目前執行環境不支援麥克風錄音。',
      noMicrophone: '找不到麥克風。',
      chosenMicrophoneMissing: name => `「${name}」未連接，正在使用預設麥克風。`,
      noSpeechDetected: '未偵測到語音',
      playbackFailed: '語音播放失敗',
      ackCode: '正在處理。',
      ackDefault: '請稍等。',
      ackSteer: '好的，我加上。',
      ackWeb: '我這就查一下。',
      promptApproval: what => `Hermes 想要${what}。要繼續嗎？請說是或否。`,
      promptChoices: list => `選項：${list}。`,
      promptNotChosen: '我還沒有選擇任何選項。',
      fullAnswerInChat: '完整回答在聊天裡。',
      progressCode: '還在處理，正在看細節。',
      progressCodeLater: '還在處理，正在整理到一起。',
      progressDefault: '還在處理。',
      progressDefaultLater: '還在處理，這個需要一點時間。',
      progressRead: '還在研究，正在讀詳細內容。',
      progressReadLater: '還在閱讀，正在挑出重點。',
      progressSearch: '還在研究，正在查看資料來源。',
      progressSearchLater: '還在研究，正在比較找到的內容。',
      speechFailed: p => `無法朗讀回覆：${p} 發生錯誤。回覆仍保留在聊天中；請檢查 設定 > 語音。`,
      speechKeyRejected: p => `無法朗讀回覆：${p} 拒絕了金鑰。請在 設定 > 語音 中修復。`,
      speechProviderUnknown: '語音服務商',
      speechUnavailable: '無法朗讀回覆：此代理程式未設定語音。回覆會保留在聊天中。',
      recordingFailed: '語音錄製失敗',
      sayStopToEnd: phrase => `說「${phrase}」即可結束語音對話。`,
      transcriptionFailed: '語音轉寫失敗',
      transcriptionUnavailable: '語音轉寫暫不可用。',
      tryRecordingAgain: '請再錄製一次。',
      unavailable: '語音不可用',
      liveEnded: '即時語音工作階段已結束',
      liveEndedConnectionLost: '即時語音工作階段的連線已中斷。',
      liveEndedClosed: '服務已關閉即時語音工作階段。',
      liveEndedSessionLimit: '即時語音通話已達到服務的 10 分鐘上限。',
      liveCallAgain: '重新通話',
      liveError: '即時語音',
      liveDelegationFailed: '無法將請求交給 Hermes',
      liveUnavailable: reason => `即時語音對話無法使用：${reason}。已改用語音轉文字。`
    },
    native: {
      approvalTitle: '需要核准',
      approvalTitleNamed: session => `需要核准 — ${session}`,
      approveAction: '核准',
      rejectAction: '拒絕',
      accessTitle: '需要資料夾存取權',
      accessTitleNamed: session => `需要資料夾存取權 — ${session}`,
      accessReadBody: folder => `唯讀：${folder}`,
      accessReadWriteBody: folder => `讀寫：${folder}`,
      networkTitle: '需要網站存取權',
      networkTitleNamed: session => `需要網站存取權 — ${session}`,
      scheduleTitle: 'Hermes 想要排定一項工作',
      scheduleTitleNamed: session => `Hermes 想要排定一項工作 — ${session}`,
      scheduleEditTitle: 'Hermes 想要修改一項排程工作',
      scheduleEditTitleNamed: session => `Hermes 想要修改一項排程工作 — ${session}`,
      spendTitle: 'Hermes 想要開始產生一部付費影片',
      spendTitleNamed: session => `Hermes 想要開始產生一部付費影片 — ${session}`,
      allowAction: '允許',
      denyAction: '拒絕',
      inputTitle: '需要輸入',
      inputTitleNamed: session => `需要輸入 — ${session}`,
      inputBody: 'Hermes 正在等待你的回應。',
      turnDoneTitle: 'Hermes 已完成',
      turnDoneBody: '訊息已完成。',
      turnErrorTitle: '本輪失敗',
      backgroundDoneTitle: '背景工作已完成',
      backgroundFailedTitle: '背景工作失敗',
      creditsTitle: '額度'
    }
  },

  sendDiagnostics: {
    title: '向 Nous 傳送診斷資訊',
    privacyNotice:
      '這會將偵錯套件上傳到 Nous 內部儲存空間（並非公開貼上板）。內容包括系統資訊（作業系統、版本、服務商、已設定的 API 金鑰種類 — 絕不包含金鑰本身）以及完整的 agent、gateway 與桌面端日誌（每個最多 512 KB，很可能包含對話內容、工具輸出與檔案路徑）。上傳前會先遮罩機密資訊。僅 Nous 員工與獲准的 Discord 版主可檢視，14 天後自動刪除。',
    upload: '上傳',
    uploading: '上傳中…',
    cancel: '取消',
    close: '關閉',
    copyLink: '複製連結',
    uploadIdFallback: id => `未回傳檢視連結 — 請向支援人員提供上傳 ID ${id}`,
    doneTitle: '診斷資訊已傳送',
    doneDescription: '偵錯套件已私密上傳。在您的支援討論串中分享以下連結，團隊即可檢視您的日誌。',
    failedTitle: '上傳失敗',
    failedHint:
      '您也可以在終端機執行 `hermes debug share --nous`，或執行 `hermes debug share --local` 在不上傳的情況下檢視報告。',
    handoffLead: '在以下位置繼續討論:',
    links: {
      github: 'GitHub Issues',
      portal: 'Nous Portal 支援',
      discord: 'Discord'
    }
  },

  errors: {
    genericFailure: '發生錯誤',
    boundaryTitle: '介面出現問題',
    boundaryDesc: '此檢視遇到意外錯誤。您的聊天和設定是安全的。',
    reloadWindow: '重新載入視窗',
    openLogs: '開啟記錄'
  }
} satisfies Pick<TranslationOverrides, 'notifications' | 'sendDiagnostics' | 'errors'>
