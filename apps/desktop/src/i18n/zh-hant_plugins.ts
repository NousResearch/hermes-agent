import type { TranslationOverrides } from './define-locale'

type SettingsOverrides = NonNullable<TranslationOverrides['settings']>

/** Traditional Chinese copy for the plugin settings surfaces: Settings ▸ Plugins pages and
 *  the Desktop plugin install flow. */
export const zhHantPluginSettings = {
  pluginPages: {
    blurb: '已安裝外掛程式加入的選項。每個外掛程式都有自己的頁面，有些還有子頁面。',
    empty: '還沒有外掛程式提供設定。',
    manage: '管理外掛程式',
    agentSettings: '代理程式設定',
    pageCount: (n: number) => `${n} 個頁面`,
    missing: '這個外掛程式沒有設定頁面，可能已停用或解除安裝。'
  },
  plugins: {
    openFolder: '開啟桌面外掛資料夾',
    installModal: {
      sourceHeading: '原始碼',
      viewRepository: '檢視儲存庫',
      viewPluginFiles: '檢視外掛檔案',
      includesHeading: '此套件包含',
      agentLabel: '代理程式外掛',
      desktopLabel: '桌面 UI',
      profileLabel: '安裝到設定檔',
      agentTargetLocal: (profile, dir) => `安裝到 ${profile} 後端（${dir}）`,
      agentTargetRemote: profile => `安裝到已連線的 ${profile} 後端`,
      desktopTarget: '安裝到此應用程式的本機 desktop-plugins 資料夾',
      desktopTargetFromPackage: '從上方的套件載入此應用程式，所有設定檔共用',
      desktopOnlyNote: '僅限桌面的套件不會安裝後端代理程式外掛。',
      desktopUnavailable: '目前環境無法安裝桌面外掛。',
      insecureWarning: '此 URL 使用不安全或本機的通訊協定。正式環境請優先使用 https:// 或 git@。',
      install: '安裝',
      installing: '正在安裝…',
      probing: '正在檢查儲存庫…',
      runInBackground: '在背景執行',
      installUncertain:
        'Hermes 已停止等待安裝結果，但外掛可能仍在安裝中。請關閉此視窗，重新掃描外掛清單後再嘗試安裝。',
      installFromGit: '從 Git 安裝',
      reviewRepository: '檢查儲存庫',
      repoPlaceholder: 'https://github.com/owner/repo',
      toolsConnected: n => `已連線 ${n} 個工具`,
      skillsReady: names => (names.length === 1 ? `技能 ${names[0]} 已就緒` : `${names.length} 個技能已就緒`),
      nextChat: '更多工具將在下一次聊天中可用',
      serverNotConnected: (server, reason) => `MCP 伺服器 ${server} 未連線${reason ? `：${reason}` : '。'}`,
      verified: '已驗證',
      unverified: '未驗證',
      reviewedByNous: '已由 Nous 審核。',
      installsAndEnables: profile => `安裝到 ${profile}，並立即啟用。`,
      installsOnly: profile => `安裝到 ${profile}。`,
      advanced: '進階',
      versionLabel: '版本',
      reviewedPin: sha => (sha ? `已審核的固定提交 ${sha}` : '已審核的固定提交'),
      latestCommit: '最新提交',
      sourceMoved: sha =>
        sha
          ? `自你審閱後儲存庫已變更。請先審閱新版本（提交 ${sha}）再安裝。`
          : '自你審閱後儲存庫已變更。正在讀取新版本…',
      legacyBackendConfirm:
        '此後端比本應用程式舊，無法保證安裝的就是你審閱過的版本：如果儲存庫之後有變更，安裝的會是較新的版本。更新後端即可獲得這項保證。',
      installAnyway: '仍要安裝',
      partialInstall: sha =>
        sha
          ? `外掛只安裝了一部分：代理部分已安裝在提交 ${sha}，但由於儲存庫在你審閱後有變更，桌面部分未能隨之安裝。在「進階」中開啟強制重新安裝，可用顯示的版本取代兩部分；或取消，只保留代理部分。`
          : '外掛只安裝了一部分：代理部分已安裝，但由於儲存庫在你審閱後有變更，桌面部分未能隨之安裝。在「進階」中開啟強制重新安裝，可用顯示的版本取代兩部分；或取消，只保留代理部分。',
      nothingToInstall: '此套件在這裡沒有可安裝的內容。'
    }
  }
} satisfies Pick<SettingsOverrides, 'pluginPages' | 'plugins'>
