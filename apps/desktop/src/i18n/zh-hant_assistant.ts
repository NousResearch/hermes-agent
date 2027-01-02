import type { TranslationOverrides } from './define-locale'
import { zhHantThemePicker } from './zh-hant_theme_picker'

export const zhHantAssistant = {
  assistant: {
    mcpSetup: {
      signInGatewayOld: '另一台機器上的 Hermes 版本過舊，無法從這裡完成登入。請更新後再試一次。',
      signInNoAddress: '執行 Hermes 的機器沒有公開網址，登入頁面無法返回此瀏覽器。請在該機器上設定 webapp.public_url，或從 Hermes Desktop 登入。',
      signInDeclined: '登入在瀏覽器中遭到拒絕。',
      signInTimedOut: '登入未在時限內完成。',
      launchCommand: target => `將執行：${target}`,
      launchRemote: target => `將連線：${target}`,
      updateTitle: '更新 MCP 伺服器',
      updated: server => `已更新 ${server}`,
      disableTitle: '停用 MCP 伺服器',
      removeTitle: '移除 MCP 伺服器',
      updateAction: '更新',
      disableAction: '停用',
      removeAction: '移除',
      disabled: server => `已停用 ${server}`,
      removed: server => `已移除 ${server}`,
      launchPrevious: target => `先前：${target}`,
      launchEnv: keys => `環境變數：${keys}`,
      launchCwd: dir => `工作目錄：${dir}`
    },
    catalogInstall: {
      preparing: '正在準備安裝…',
      install: '安裝',
      advanced: '進階',
      skip: '略過',
      installing: '正在安裝…',
      installed: '已安裝',
      notInstalled: '未安裝',
      failed: '失敗',
      showNames: '顯示名稱',
      hideNames: '隱藏名稱',
      skill: name => `技能 ${name}`,
      kind: { plugin: '外掛', skill: '技能' },
      tier: { official: '官方', verified: '已驗證', community: '社群' },
      targetProfile: profile => `安裝到你的 ${profile} 設定檔`,
      sendFailed: '無法傳送你的回覆，請再試一次。',
      commitLabel: '提交',
      subdirLabel: '資料夾',
      securityHeading: '安全性',
      scan: { passed: '掃描通過', warnings: '掃描發現警告', failed: '掃描未通過' },
      requirementsLabel: '需求',
      credentialsHeading: '憑證'
    },
    thread: {
      loadingSession: '正在載入工作階段',
      showEarlier: '顯示較早的訊息',
      showNewer: '顯示較新的訊息',
      loadingResponse: 'Hermes 正在載入回覆',
      waitingForModel: model => `正在等待 ${model}`,
      waitingForResponse: '正在等待回覆',
      responseStopped: '回覆已停止',
      responseStoppedBy: (cause: string) => `回覆已停止：${cause}`,
      stoppedByUserNoReply: '你在收到回覆前停止了本輪。',
      stoppedUnknownReason: '本輪在記錄原因之前已停止。',
      waitingForNetwork: host => `正在等待網路：無法連線到 ${host}。恢復後 Hermes 會自動繼續。按「停止」可結束。`,
      waitingSlowModel: model => `正在等待 ${model} · 耗時較平時更長`,
      waitingSlowResponse: '耗時較平時更長',
      stillThinking: '仍在思考',
      reviewingToolOutput: '正在檢視工具輸出',
      continuingWithModel: model => `正在使用 ${model} 繼續`,
      finishingUp: '正在收尾',
      resumeWhenBackgroundDone: count =>
        count === 1 ? '背景工作完成後將自動繼續' : `${count} 個背景工作完成後將自動繼續`,
      thinking: '思考中',
      thought: '已思考',
      thoughtBriefly: '思考了片刻',
      thoughtFor: duration => `思考了 ${duration}`,
      worked: '已工作',
      workedFor: duration => `工作了 ${duration}`,
      turnDuration: duration => `本輪耗時 ${duration}`,
      reviewGroup: count => `${count} 次自我改進回顧`,
      today: time => `今天，${time}`,
      yesterday: time => `昨天，${time}`,
      copy: '複製',
      refresh: '重新整理',
      moreActions: '更多動作',
      branchNewChat: '在新聊天中分支',
      react: '回應',
      reply: '回覆',
      replyingTo: author => `正在回覆 ${author}`,
      replyTargetUser: '你',
      replyTargetAgent: 'Hermes',
      cancelReply: '取消回覆',
      dismissError: '關閉錯誤',
      errorGenericProvider: 'AI 服務',
      errorAuthKinds: {
        api_key: {
          title: provider => `${provider} 拒絕了你的 API 金鑰`,
          body: () => '已儲存的金鑰無效或已被撤銷。請更新金鑰，然後重新傳送訊息。'
        },
        oauth: {
          title: provider => `請重新登入 ${provider}`
        }
      },
      errorDetails: '檢視錯誤詳細資訊',
      errorHideDetails: '隱藏錯誤詳細資訊',
      errorDetailsCopy: '複製詳細資訊',
      errorCopyRaw: '複製錯誤',
      errorContinue: '繼續',
      errorOpenProviderSettings: provider => `開啟 ${provider} 設定`,
      errorOpenSetupGuide: '開啟設定指南',
      errorSetupGuideLink: '設定指南',
      errorOpenModelSettings: '開啟模型設定',
      errorStartNewChatLink: '開始新的聊天',
      errorChooseModelLink: '選擇其他模型',
      errorRetryAtResetShort: time => `${time} 重試`,
      errorRateLimitResetBody: (provider, time) => `你已達到 ${provider} 的速率限制，將於 ${time} 重設。`,
      errorRateLimitQuotaTitle: provider => `已達到 ${provider} 使用上限`,
      errorRateLimitQuotaResetBody: provider =>
        `你的 ${provider} 使用上限已重設。重試即可再次傳送。`,
      errorResolvedNote: title => `${title} · 已解決，後續回覆已成功送達。`,
      errorLayerBodies: {
        generic: 'Hermes 回覆時發生問題。請重試；若問題持續，請複製錯誤詳細資訊。',
        provider: 'AI 服務無法完成此請求。請稍後重試或切換服務商。',
        endpoint: 'Hermes 無法連線至你的自訂模型伺服器。請確認它正在執行，然後重新傳送訊息。',
        streaming: '回覆完成前連線已中斷。請重試以重新傳送。'
      },
      errorCodes: {
        compression_deferred: {
          title: '需要先為此對話產生摘要',
          body: '對話較長時，Hermes 需要先縮短內容才能回覆。內容不會遺失。請稍後再傳送一次訊息。',
          bodyNoRetry: '部分工具可能已執行。請先檢查執行結果，再繼續。'
        },
        auth: {
          title: provider => `${provider} 拒絕了你的 API 金鑰`,
          body: () => '已儲存的金鑰無效或已被撤銷。請更新金鑰，然後重新傳送訊息。'
        },
        auth_permanent: {
          title: provider => `${provider} 拒絕了你的 API 金鑰`,
          body: () => '已儲存的金鑰無效或已被撤銷。請更新金鑰，然後重新傳送訊息。'
        },
        billing: {
          title: provider => `${provider} 額度已用完`,
          body: provider => `請新增額度，以繼續在 ${provider} 上使用付費模型。`
        },
        rate_limit: {
          title: provider => `${provider} 目前忙碌中`,
          body: provider => `你已達到 ${provider} 的速率限制。請稍候片刻後重試。`
        },
        upstream_rate_limit: {
          title: (_provider, model) => `${model || '此模型'}目前忙碌中`,
          body: (provider, model) =>
            `${model || '此模型'}在 ${provider} 的上游受到速率限制，並非你的帳戶問題。請稍後重試。`
        },
        overloaded: {
          title: provider => `${provider} 目前忙碌中`,
          body: provider => `${provider} 負載過高，無法處理此請求。請稍後重試。`
        },
        server_error: {
          title: provider => `${provider} 發生問題`,
          body: provider => `${provider} 傳回了伺服器錯誤。請稍後重試。`
        },
        timeout: {
          title: provider => `無法連線到 ${provider}`,
          body: provider => `Hermes 無法連線到 ${provider}。請檢查網路連線後重試。`
        },
        stream_drop: {
          title: '回覆被中斷',
          body: '回覆完成前連線已中斷。請重試以重新傳送。'
        },
        no_reply: {
          title: '未收到回覆',
          body: 'Hermes 已完成本輪，但回覆沒有送達此視窗。請重試以重新傳送。'
        },
        upstream_blocked: {
          title: provider => `${provider} 封鎖了此請求`,
          body: provider =>
            `${provider} 前端的防火牆在請求送達模型前就拒絕了它。請切換服務商，或為其設定自訂 User-Agent。`
        },
        ssl_cert_verification: {
          title: provider => `無法驗證 ${provider} 的連線`,
          body: provider => `代理伺服器或過時的憑證存放區阻擋了與 ${provider} 的安全連線。設定指南會說明修正方法。`
        },
        context_overflow: {
          title: '此聊天過長',
          body: (_provider, model) => `對話已超出${model ? ` ${model} ` : '模型'}的上下文視窗。請壓縮對話以繼續。`
        },
        payload_too_large: {
          title: '此訊息過大',
          body: provider => `此請求（含附件）超出 ${provider} 的大小上限。請壓縮對話或移除附件。`
        },
        model_not_found: {
          title: (_provider, model) => `${model || '此模型'}無法使用`,
          body: (provider, model) => `${provider} 未在你的帳戶上提供${model ? ` ${model}` : '此模型'}。請選擇其他模型。`
        },
        data_policy_denied: {
          title: '此聊天需要不使用你的資料訓練的模型',
          body: (provider, model) =>
            `此聊天包含來自已連接應用程式的結果。${provider} 上的${model ? ` ${model}` : '此模型'}可能會用你的資料進行訓練，因此 Hermes 沒有傳送。請選擇不訓練的模型，或開始新的聊天。`
        },
        provider_policy_blocked: {
          title: (provider, model) => `${provider} 設定封鎖了${model ? ` ${model}` : '此模型'}`,
          body: provider =>
            `你的 ${provider} 隱私設定排除了此模型的所有端點。請在 ${provider} 上變更設定，或選擇其他模型。`
        },
        content_policy_blocked: {
          title: provider => `${provider} 拒絕了這則訊息`,
          body: provider => `${provider} 的安全篩選器拒絕了它。請修改訊息後重新傳送。`
        },
        format_error: {
          title: provider => `${provider} 拒絕了此請求`,
          body: provider => `${provider} 無法接受此對話的結構。請切換服務商；若問題持續，請開始新的聊天。`
        },
        truncated: {
          title: '回覆被截斷',
          body: (_provider, model) =>
            `${model || '模型'}的回覆在完成前中斷了。按「繼續」即可從中斷處接續。`
        },
        invalid_response: {
          title: '無法讀取回覆',
          body: provider => `${provider} 傳回了空白或損壞的回覆。請稍後重試。`
        },
        empty_response: {
          title: '未取得回覆',
          body: provider => `${provider} 沒有為此訊息傳回內容。請稍後重試。`
        },
        loop_error: {
          title: 'Hermes 無法完成此步驟',
          body: '處理回覆時發生問題。請重試；若再次發生，請從詳細資訊中傳送診斷資訊。'
        },
        agent_init_failed: {
          title: '無法開始此聊天',
          body: provider => `Hermes 無法為此聊天連線到 ${provider}。請重試；若持續失敗，請在設定中檢查服務商。`
        },
        SESSION_NOT_OWNED: {
          title: '聊天已在別處開啟',
          body: '此聊天已在另一個 Hermes 視窗或終端機中開啟。請在這裡開始新的聊天，或先在那裡關閉它。'
        },
        disk_full: {
          title: '你的磁碟已滿',
          body: 'Hermes 無法儲存此對話。請釋放空間後重試。'
        },
        free_tier_disabled: {
          title: '登入以繼續聊天',
          body: '使用 Nous 帳戶登入即可繼續聊天，完全免費。'
        },
        free_tier_rate_limited: {
          title: '免費額度已用完',
          body: '登入或註冊 Nous Portal 以繼續，或連接其他服務商。'
        },
        free_tier_at_capacity: {
          title: '免費方案忙碌中',
          body: '登入即可免排隊，完全免費；或稍後再試。'
        },
        free_tier_model_not_free: {
          title: '此模型需要登入',
          body: 'Hermes 目前改用免費模型。使用 Nous 帳戶登入即可使用更多模型，完全免費。'
        },
        free_tier_route: {
          title: '無法連線到免費模型',
          body: '請使用 Nous 帳戶登入（完全免費），或檢查 NOUS_INFERENCE_BASE_URL 設定。'
        },
        free_tier_outage: {
          title: '免費模型發生問題',
          body: '請稍候一分鐘再重新傳送訊息。'
        },
        free_tier_refused: {
          title: '登入以繼續聊天',
          body: '使用 Nous 帳戶登入完全免費。'
        },
        cron_session_read_only: {
          title: '此聊天屬於一個排程工作',
          body: '它只會執行該工作，因此你的訊息未被執行。請開始新的聊天後再傳送。'
        },
        session_read_only: {
          title: '此聊天為唯讀',
          body: '它是 Hermes 只能顯示、無法繼續的已儲存歷史記錄，因此你的訊息未被執行。請開始新的聊天後再傳送。'
        },
        usage_window: {
          title: '包含用量已用完',
          body: '你的方案包含的用量已用完，將在重設後恢復。在 /billing topup 中新增額度即可繼續。'
        },
        workspace_unavailable: {
          title: '此聊天的資料夾已不存在',
          body: '此聊天使用的資料夾已被移動或刪除，因此你的訊息未被執行。請重新建立該資料夾，或使用「Move to project」為聊天指定其他資料夾，然後重試。'
        },
        launch_credentials_unavailable: {
          title: '此聊天的 API 金鑰已變更',
          body: '此聊天開始時使用的 API 金鑰後來已被變更或刪除，因此你的訊息未送出。開啟中的聊天不會自行切換到其他金鑰。請使用「開始新工作階段」以使用目前的金鑰。'
        },
        local_model_not_found: {
          title: (_provider, model) => `在這台電腦上找不到 ${model || '該本機模型'}`,
          body: '它可能已被刪除，或名稱輸入有誤。你的訊息沒有傳送給任何模型。請選擇其他模型。'
        },
        local_pick_pending: {
          title: '尚未完成切換到本機模型',
          body: '你的訊息沒有傳送給任何模型。請重試以完成切換並依提示確認，或選擇其他模型。'
        },
        local_runtime_unavailable: {
          title: '無法連線到本機模型伺服器',
          body: '本機模型伺服器尚未執行：它可能仍在啟動中。請稍後重試，或切換到其他模型。',
          bodyNoRetry:
            '在 Hermes 桌面應用程式中選擇「安裝執行環境」，若已安裝，請選擇「開啟」。也可以在終端機中執行 `hermes model` 或切換模型。'
        }
      },
      errorLayers: {
        auth: '認證錯誤',
        billing: '額度不足',
        disk: '磁碟已滿',
        endpoint: '自訂端點錯誤',
        gateway: '無法傳送你的訊息',
        generic: '本輪失敗',
        provider: '模型服務商錯誤',
        runtime: '本機執行環境錯誤',
        streaming: '串流連線錯誤'
      },
      errorRetry: '重試',
      errorSwitchToModel: (model, note) => (note ? `切換到 ${model}（${note}）` : `切換到 ${model}`),
      errorSwitchModelFailed: '無法切換模型',
      errorUseCredits: '開啟用額度繼續',
      errorUseCreditsFailed: '無法開啟用額度繼續',
      errorAddCredits: '新增額度',
      errorOpenBillingSettings: '開啟帳單設定',
      errorRetryScheduled: (time, wait) => `將於 ${time} 重試 — 還剩 ${wait}`,
      errorRetryScheduledCancel: '取消',
      errorStartNewSession: '開始新工作階段',
      errorSwitchProvider: '切換服務商',
      errorUpgradePlan: '升級方案',
      errorChooseCompressionModel: '選擇壓縮模型',
      errorDataPolicyFreeModel: {
        title: '免費模型無法讀取此聊天',
        body: '此聊天包含來自已連接應用程式的結果，而免費模型可能會用你的資料進行訓練。升級方案後即可使用不訓練的模型，或開始一個不含該結果的新聊天。'
      },
      errorProviderMissing: {
        title: '尚未連接 AI 供應商',
        body: '請先連接一個，然後重新傳送訊息。',
        action: '連接供應商'
      },
      errorConnectProvider: '使用其他服務商',
      errorSignInAgain: provider => `重新登入 ${provider}`,
      errorOauthExpired: provider => `你的 ${provider} 登入已過期或被撤銷。請重新登入以繼續聊天。`,
      errorOpenLogs: '開啟日誌',
      errorOpenLogsFailed: '無法開啟日誌資料夾',
      errorOpenDesktopLogs: '開啟桌面端日誌',
      errorSendDiagnostics: '傳送診斷資訊',
      filesChanged: count => `${count} 個檔案已變更`,
      reviewChanges: '檢視',
      readAloudFailed: '朗讀失敗',
      saidAloud: '語音說出',
      youSaid: '你說：',
      preparingAudio: '正在準備音訊...',
      stopReading: '停止朗讀',
      readAloud: '朗讀',
      copyFullResponse: '複製完整回覆',
      readAloudFullResponseHint: '按住 Shift 點擊：朗讀完整回覆',
      contentRefusedNotice: '此訊息被模型的安全篩選器拒絕 — 請改用其他問題重試。',
      failedTurnRetry: {
        before: '你的請求未被處理。',
        action: '再次傳送',
        after: '，如果你仍希望我執行它。'
      },
      editMessage: '編輯訊息',
      pinPrompts: '固定提示',
      unpinPrompts: '取消固定提示',
      stop: '停止',
      restorePrevious: '還原至上一個檢查點',
      restoreCheckpoint: '還原檢查點',
      restoreFromHere: '還原檢查點 — 從此提示重新執行',
      restoreTitle: '還原至此檢查點？',
      restoreBody: '此提示之後的所有訊息將從對話中移除，並從此處重新執行該提示。',
      restoreConfirm: '還原並重新執行',
      restoreNext: '還原至下一個檢查點',
      goForward: '前進',
      sendEdited: '傳送編輯後的訊息',
      attachingFile: '正在附加…'
    },
    approval: {
      gatewayDisconnected: 'Hermes 閘道未連線',
      sendFailed: '無法傳送核准回應',
      alreadyAnswered: '此要求已有回覆，無法確認這次的選擇是否生效。',
      permanentUnconfirmed: '此要求已有回覆，無法確認永久授權是否生效。',
      timedOutSystemLine:
        '審核已逾時 — 指令未執行。請讓 Hermes 再試一次，或在 設定 → 安全 → 審核逾時 中提高上限。',
      run: '執行',
      command: '指令',
      moreOptions: '更多核准選項',
      allowSession: '允許本工作階段',
      alwaysAllowMenu: '一律允許…',
      jumpToApproval: '需要核准',
      reject: '拒絕',
      alwaysTitle: '一律允許此指令？',
      alwaysDescription: pattern =>
        `這會將「${pattern}」模式加入永久允許清單（~/.hermes/config.yaml）。Hermes 對類似指令將不再詢問，包括目前工作階段和未來工作階段。`,
      alwaysAllow: '一律允許',
      deny: '拒絕',
      allow: '允許',
      allowHint: '直到關閉沙箱',
      denyReason: '拒絕原因',
      denyReasonPlaceholder: '告訴 Hermes 原因（選填）',
      access: {
        title: '資料夾存取',
        readOnly: '唯讀',
        readWrite: '讀寫',
        timedOut: folder => `要求已逾時 — 未授予資料夾 ${folder} 的存取權。請讓 Hermes 重試。`,
        alwaysTitle: '一律允許此資料夾？',
        alwaysDescription: '此資料夾將加入此設定檔的沙箱。Hermes 在任何對話中都不會再詢問。'
      },
      network: {
        title: '網站存取',
        timedOut: site => `要求已逾時 — 未授予 ${site} 的存取權。請讓 Hermes 重試。`,
        alwaysTitle: '一律允許此網站？',
        alwaysDescription: '此網站將加入此設定檔的允許網站。Hermes 在任何對話中都不會再詢問。'
      },
      spoken: {
        asksCommand: who => `${who} 要求執行指令`,
        asksAccess: who => `${who} 要求存取資料夾`,
        asksNetwork: who => `${who} 要求存取網站`,
        position: (index, total) => `第 ${index} 個，共 ${total} 個`,
        needed: card => `需要核准：${card}`,
        runLasts: run => `「${run}」僅允許這一次。`,
        allowLasts: (allow, until) => `「${allow}」：${until}。`,
        approvedOnce: target => `已核准一次：${target}`,
        allowed: target => `已允許：${target}`,
        allowedSession: target => `本工作階段已允許：${target}`,
        alwaysAllowed: target => `一律允許：${target}`,
        rejected: target => `已拒絕：${target}`,
        denied: target => `已拒絕：${target}`
      },
      device: {
        badge: '你的電腦',
        badgeHint: '此操作在你的電腦上執行，而不是在代理的機器上。',
        askTitle: (agent, machine) => `允許 ${machine} 上的 ${agent} 使用這台電腦嗎？`,
        askBody:
          '它可以在這裡執行命令、編輯檔案和使用應用程式，仍需經過你平常的命令核准。選擇「不允許」會為該代理關閉此功能；之後可在它的頁面重新開啟。',
        askBodyUnsaved:
          '它可以在這裡執行命令、編輯檔案和使用應用程式，仍需經過你平常的命令核准。你的回答不會儲存：「允許」適用於此聊天，「不允許」僅適用於本次請求。',
        allow: '允許',
        deny: '不允許',
        askFailed: '無法儲存你的選擇'
      },
      fileEdit: {
        title: '允許此檔案變更？',
        partial: '此變更過長，無法完整顯示：中間部分已省略。'
      },
      spend: {
        title: '開始產生這部付費影片嗎？',
        timedOutSystemLine:
          '核准逾時——影片未開始，也未扣款。如果仍需要，請讓 Hermes 重試。'
      },
      schedule: {
        title: '排定此工作？',
        allowSession: '在此對話中允許',
        alwaysAllowMenu: '一律允許新工作…',
        alwaysTitle: '一律允許新的排程工作？',
        alwaysDescription:
          'Hermes 將不經詢問直接建立排程工作。從 config.yaml 的 command_allowlist 移除 cron_create 即可重新開啟詢問。',
        timedOutSystemLine:
          '審核已逾時 — 工作未建立。請讓 Hermes 再試一次，或在 設定 → 安全 → 審核逾時 中提高上限。',
        editTitle: '修改此工作？',
        editTimedOutSystemLine:
          '審核已逾時 — 工作未修改。請讓 Hermes 再試一次，或在 設定 → 安全 → 審核逾時 中提高上限。',
        batchTitle: '排定這些工作？',
        batchSelected: (kept: number, total: number) => `已選 ${kept}/${total}`,
        batchNone: '至少選擇一個工作才能允許',
        savedJob: (name: string) => `已儲存「${name}」`,
        undo: '復原',
        undone: '已刪除',
        undoFailed: '無法刪除'
      },
      runsOn: {
        device: '在你的電腦上執行',
        deviceHint: '透過此應用程式執行，在代理自己的機器或沙盒之外。只核准你希望在這台電腦上執行的操作。',
        ssh: '在代理的 SSH 主機上執行',
        docker: '在代理的 Docker 容器中執行',
        sandbox: '在代理的雲端沙盒中執行',
        other: name => `在代理的 ${name} 環境中執行`,
        agentHint: '可能影響掛載的檔案。'
      },
      boundary: {
        hostLabel: '位置',
        toolHost: '代理的工具主機',
        device: '你的電腦',
        availabilityLabel: '可用性',
        availability: { verified: '剛剛已驗證', configured: '已設定，尚未檢查', unavailable: '無法使用', unknown: '未知' },
        unavailableNotice: '目前無法使用。此命令不會執行，Hermes 也不會改在其他地方執行它。',
        filesLabel: '檔案',
        files: { host: '那台機器的全部', device: '你的整台電腦', unknown: '未回報' },
        filesNone: '未掛載資料夾',
        filesMore: count => `另有 ${count} 個`,
        hostAccess: '已啟用主機存取',
        networkLabel: '網路',
        network: { unrestricted: '無沙盒限制', on: '開啟', off: '關閉', unknown: '未回報' },
        source: { verified: '已驗證', configured: '已設定', unknown: '未知' }
      }
    },
    clarify: {
      notReady: '澄清請求尚未就緒',
      gatewayDisconnected: 'Hermes 閘道未連線',
      sendFailed: '無法傳送澄清回應',
      alreadyClosed: '此問題已關閉，Hermes 可能沒有使用您的回答。如果仍然需要，請以訊息傳送。',
      loadingQuestion: '正在載入問題…',
      other: '其他（輸入您的答案）',
      placeholder: '輸入您的答案…',
      skip: '略過',
      skipped: '已略過',
      noAnswer: '未回答',
      confirmAndContinueLabel: '確認並繼續',
      singleSelectHint: '選一個',
      oneQuestion: '1 個問題',
      multiSelectHint: '可多選',
      questionProgress: (answered, total) => `已回答 ${answered}/${total}`,
      notDelivered: '此問題未送達應用程式，無法在此回答。請按停止結束本輪，然後在聊天中回覆。'
    },
    themePicker: zhHantThemePicker,
    tool: {
      copyCode: '複製程式碼',
      renderingImage: '正在渲染圖片',
      copyOutput: '複製輸出',
      copyCommand: '複製指令',
      copyContent: '複製內容',
      copyUrl: '複製 URL',
      copyResults: '複製結果',
      copyQuery: '複製查詢',
      copyFile: '複製檔案',
      copyPath: '複製路徑',
      failedCalls: (count: number) => `${count} 次工具呼叫失敗`,
      notRecordedCalls: (count: number) => `另有 ${count} 次工具呼叫未記錄`,
      drafting: {
        browser: '正在準備瀏覽器操作…',
        command: '正在撰寫命令…',
        delegate: '正在準備任務…',
        edit: '正在準備編輯…',
        lookup: '正在準備查找檔案…',
        other: '正在準備工具呼叫…',
        page: '正在準備開啟頁面…',
        search: '正在準備搜尋…'
      },
      skillActivity: {
        loading: '正在載入技能',
        loaded: '已載入技能',
        loadFailed: '技能載入失敗',
        readingResource: '正在讀取技能資源',
        readResource: '已讀取技能資源',
        resourceFailed: '技能資源讀取失敗',
        listing: '正在列出技能',
        listed: '已列出技能',
        listFailed: '技能清單取得失敗',
        unavailable: '技能結果無法使用'
      },
      outputAlt: '工具輸出',
      rawResponse: '原始回應',
      copyActivity: '複製活動',
      recoveredOne: '在 1 個失敗步驟後已復原',
      recoveredMany: count => `在 ${count} 個失敗步驟後已復原`,
      failedOne: '1 個步驟失敗',
      failedMany: count => `${count} 個步驟失敗`,
      statusRunning: '執行中',
      delegateDone: (done, total) => `已完成 ${done}/${total}`,
      delegateRunning: count => `${count} 個執行中`,
      delegateWaiting: count => `${count} 個等待中`,
      delegateCancelled: count => `${count} 個已取消`,
      statusError: '錯誤',
      statusRecovered: '已復原',
      statusDone: '完成',
      resultUnavailable: '結果無法使用',
      resultInterrupted: '已中斷',
      connectorOutcome: {
        unknown: '結果不明',
        unknownDetail: '沒有收到回應，因此此動作可能已在應用程式中完成。如果它會變更應用程式中的內容，請先在應用程式中確認，再重試。'
      },
      memoryWriteNoted: '已記下記憶寫入',
      previewSummary: size => `目前為預覽（共 ${size}）`,
      previewSummaryUnknown: '目前為預覽',
      showAllOutput: '顯示全部',
      loadingFullOutput: '載入中…',
      loadFullOutputFailed: '無法載入完整輸出',
      retryLoadFullOutput: '重試',
      inputLabel: '輸入',
      outputLabel: '輸出',
      noOutput: '無輸出。',
      copyInput: '複製輸入',
      inputTruncated: (shown, total) => `…（已顯示 ${shown}/${total} 個字元 — 使用「複製輸入」取得完整值）`,
      usingIntegration: service => `正在使用 ${service}`,
      usedIntegration: service => `已使用 ${service}`,
      usedIntegrationsTwo: (first, second) => `已使用 ${first} 和 ${second}`,
      usedIntegrationsMore: (first, second, extra) => `已使用 ${first}、${second} 及另外 ${extra} 項`,
      nativeTitles: {
        delegate_task: { done: '已委派任務', pending: '正在委派任務' },
        desktop_project: { done: '已更新工作區', pending: '正在更新工作區' },
        kanban_attach: { done: '已將檔案附加至任務', pending: '正在將檔案附加至任務' },
        kanban_attach_url: { done: '已將連結附加至任務', pending: '正在將連結附加至任務' },
        kanban_attachments: { done: '已查看任務附件', pending: '正在查看任務附件' },
        kanban_block: { done: '已封鎖任務', pending: '正在封鎖任務' },
        kanban_comment: { done: '已留言於任務', pending: '正在留言於任務' },
        kanban_complete: { done: '已完成任務', pending: '正在完成任務' },
        kanban_create: { done: '已建立任務', pending: '正在建立任務' },
        kanban_heartbeat: { done: '已更新任務進度', pending: '正在更新任務進度' },
        kanban_link: { done: '已關聯任務', pending: '正在關聯任務' },
        kanban_list: { done: '已查看任務', pending: '正在查看任務' },
        kanban_request_changes: { done: '已請求變更任務', pending: '正在請求變更任務' },
        kanban_request_review: { done: '已請求審閱任務', pending: '正在請求審閱任務' },
        kanban_schedule: { done: '已排程任務', pending: '正在排程任務' },
        kanban_show: { done: '已開啟任務', pending: '正在開啟任務' },
        kanban_unblock: { done: '已解除任務封鎖', pending: '正在解除任務封鎖' },
        manage_connections: { done: '已檢查連線', pending: '正在檢查連線' },
        session_search: { done: '已搜尋歷史對話', pending: '正在搜尋歷史對話' },
        skill_manage: { done: '已更新技能', pending: '正在更新技能' },
        skill_view: { done: '已載入技能', pending: '正在載入技能' },
        skills_list: { done: '已查看技能', pending: '正在查看技能' },
        text_to_speech: { done: '已產生語音', pending: '正在產生語音' }
      },
      actions: {
        read: '已讀取',
        reading: '正在讀取',
        opened: '已開啟',
        opening: '正在開啟',
        failedToOpen: '開啟失敗',
        searched: '已搜尋',
        searching: '正在搜尋',
        ran: '已執行',
        running: '正在執行',
        ranCode: '已執行程式碼',
        runningCode: '正在撰寫腳本',
        blocked: '已阻擋'
      },
      prefixes: {
        browser: '瀏覽器',
        web: '網頁'
      },
      titleTemplates: {
        actionCommand: (action, command) => `${action} ${command}`,
        actionQuoted: (action, value) => `${action}「${value}」`,
        actionTarget: (action, target) => `${action} ${target}`,
        prefixedDone: (prefix, action) => `${prefix}${action}`,
        runningPrefixedTool: (prefix, action) => `正在執行${prefix}${action}`,
        runningTool: action => `正在執行 ${action}`
      },
      cronRow: {
        savedNotScheduled: '已儲存，但未排程',
        running: '正在安排工作',
        leftOut: name => `未選取「${name}」`,
        leftOutUnnamed: '未選取工作',
        proposed: name => `已提議「${name}」`,
        proposedUnnamed: '已提議工作',
        done: {
          create: name => `已安排「${name}」`,
          update: name => `已更新「${name}」`,
          remove: name => `已移除「${name}」`,
          pause: name => `已暫停「${name}」`,
          resume: name => `已恢復「${name}」`
        },
        unnamed: {
          create: '已安排工作',
          update: '已更新工作',
          remove: '已移除工作',
          pause: '已暫停工作',
          resume: '已恢復工作'
        }
      },
      titles: {
        browser_click: { done: '已點擊頁面元素', pending: '正在點擊頁面元素', pendingAction: '正在點擊' },
        browser_fill: { done: '已填寫表單欄位', pending: '正在填寫表單欄位', pendingAction: '正在填寫' },
        browser_navigate: { done: '已開啟頁面', pending: '正在開啟頁面', pendingAction: '正在開啟' },
        browser_snapshot: { done: '已擷取頁面快照', pending: '正在擷取頁面快照', pendingAction: '正在擷取' },
        browser_take_screenshot: { done: '已擷取截圖', pending: '正在擷取截圖', pendingAction: '正在擷取' },
        browser_type: { done: '已在頁面輸入', pending: '正在頁面輸入', pendingAction: '正在輸入' },
        clarify: { done: '已提問', pending: '正在提問', pendingAction: '正在提問' },
        cronjob: { done: 'Cron 工作', pending: '正在安排 Cron 工作', pendingAction: '正在安排' },
        edit_file: { done: '已編輯檔案', pending: '正在編輯檔案', pendingAction: '正在編輯' },
        execute_code: { done: '已執行程式碼', pending: '正在撰寫腳本', pendingAction: '正在撰寫腳本' },
        image_generate: {
          done: '已生成圖片',
          failed: '未能生成圖片',
          pending: '正在生成圖片',
          pendingAction: '正在生成'
        },
        list_files: { done: '已列出檔案', pending: '正在列出檔案', pendingAction: '正在列出' },
        memory: { done: '已儲存至記憶', pending: '正在儲存至記憶', pendingAction: '正在儲存' },
        patch: { done: '已修補檔案', pending: '正在修補檔案', pendingAction: '正在修補' },
        read_file: { done: '已讀取檔案', pending: '正在讀取檔案', pendingAction: '正在讀取' },
        search_files: { done: '已搜尋檔案', pending: '正在搜尋檔案', pendingAction: '正在搜尋' },
        session_search_recall: {
          done: '已搜尋工作階段歷史',
          pending: '正在搜尋工作階段歷史',
          pendingAction: '正在搜尋'
        },
        terminal: { done: '已執行指令', pending: '正在執行指令', pendingAction: '正在執行' },
        todo: { done: '已更新待辦', pending: '正在更新待辦', pendingAction: '正在更新' },
        vision_analyze: { done: '已分析圖片', pending: '正在分析圖片', pendingAction: '正在分析' },
        web_extract: { done: '已讀取網頁', pending: '正在讀取網頁', pendingAction: '正在讀取' },
        web_search: { done: '已搜尋網頁', pending: '正在搜尋網頁', pendingAction: '正在搜尋' },
        write_file: { done: '已編輯檔案', pending: '正在編輯檔案', pendingAction: '正在編輯' }
      }
    }
  }
} satisfies Pick<TranslationOverrides, 'assistant'>
