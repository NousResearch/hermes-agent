export const zhHantUpdateChannel = {
  title: '更新頻道',
  backendTitle: '後端更新頻道',
  description: '穩定版只安裝已發布的版本。預覽版追蹤每夜預覽版組建。每個提交會隨 main 分支的變更持續更新。',
  stable: '穩定版發布',
  main: '每個提交',
  stableConfirmTitle: '切換到穩定版發布？',
  stableConfirmBody:
    'Hermes 將切換到最新的已發布版本，它可能比你目前執行的程式碼更舊。較新程式碼寫入的資料可能無法正確讀取，請先備份。',
  stableConfirm: '切換到穩定版',
  failed: '無法變更更新頻道',
  detailsLabel: '頻道',
  branch: (b: string) => `分支：${b}`,
  change: '變更',
  latestRelease: (v: string) => `你正在使用最新的穩定版發布（${v}）。`,
  rollbackTitle: (v: string) => `回退到穩定版 ${v}`,
  rollbackBody: (v: string) => `目前的組建比穩定版 ${v} 更新。安裝後 Hermes 將回退到該版本。`,
  heldBody: (v: string) =>
    `此版本比穩定版 ${v} 更新，且你的工作階段已在使用 ${v} 無法開啟的閘道執行環境。在更新的穩定版發布前，Hermes 會維持目前版本。`,
  rollbackAction: (v: string) => `回退到 ${v}`,
  allChanges: '查看全部變更',
  packagedStableDescription:
    '此安裝套件追蹤穩定版發布。若想在不取代目前應用程式的情況下試用每夜預覽版組建，請並排安裝預覽版。',
  packagedStoreDescription:
    '此穩定版組建的更新由 Microsoft Store 管理。預覽版是獨立的並排安裝套件，用於試用每夜預覽版組建。',
  packagedCanaryDescription: '此安裝套件追蹤每夜預覽版組建。若同時需要已發布的版本，請並排安裝穩定版。',
  packagedChannelDescription: (c: string) =>
    `此安裝套件是為 ${c} 頻道建置的。若同時需要已發布的版本，請並排安裝穩定版。`,
  aboutCanary: '關於預覽版',
  downloadCanary: '下載預覽版',
  downloadStable: '下載穩定版'
}
