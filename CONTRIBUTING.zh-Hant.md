# 貢獻 Hermes Agent

感謝你貢獻 Hermes Agent！本指南涵蓋你需要的一切：設定你的開發環境、理解架構、決定要建置什麼，以及讓你的 PR 被合併。

---

## 貢獻優先順序

我們依下列順序重視貢獻：

1. **錯誤修正** — 當機、不正確的行為、資料遺失。永遠是最高優先順序。
2. **跨平台相容性** — macOS、不同的 Linux 發行版，以及 Windows 上的 WSL2。我們希望 Hermes 能在任何地方運作。
3. **安全性強化** — shell 注入、提示注入、路徑遍歷、權限提升。請參閱[安全性](#security-considerations)。
4. **效能與穩健性** — 重試邏輯、錯誤處理、優雅降級。
5. **新的技能** — 但僅限廣泛有用的技能。請參閱[應該是技能還是工具？](#should-it-be-a-skill-or-a-tool)
6. **新的工具** — 很少需要。大多數能力應該是技能。請參閱下文。
7. **文件** — 修正、釐清、新的範例。

---

## 開始之前：先搜尋

在你開始建置之前快速搜尋一下，能節省你的時間，也能讓 PR 佇列保持乾淨 — 這裡重複的情況很常見，所以值得先花一分鐘。

- **搜尋開放中*以及*已合併的 PR 與 issue**，查找你的主題或錯誤症狀 — PR 範本中的重複檢查是在審查時才觸發，那時你已經做完了工作：
  ```bash
  gh search issues --repo NousResearch/hermes-agent "<your terms>"
  gh search prs --repo NousResearch/hermes-agent --state all "<your terms>"
  ```
  或使用網頁介面：[issues](https://github.com/NousResearch/hermes-agent/issues?q=) · [PRs（所有狀態）](https://github.com/NousResearch/hermes-agent/pulls?q=is%3Apr)。
- **issue 追蹤器可能會落後於程式碼。** 許多被要求的功能已經在程式碼樹中實作，所以在提出該功能之前，也請搜尋原始碼（`search_files`，或你的編輯器的 grep）來查找該能力。
- **如果已有一個開放中的 PR 處理了它**，請考慮審查或改進那個 PR，而不是開啟一個相互競爭的重複 PR。
- **對於較大的工作**，請在 issue 上留言，表明你正在處理它，以免其他人開始做同一件事。

相關：#38284 涵蓋 agent 端的對應做法 — Hermes 本身在進行深入的自我疑難排解之前，先檢查既有的 issue 與 PR。本節是給人類貢獻者的互補內容。

---

## 應該是技能還是工具？

這是新貢獻者最常見的問題。答案幾乎永遠是**技能**。

### 在以下情況做成技能：

- 該能力可以表達為指示 + shell 指令 + 既有工具
- 它封裝了一個外部 CLI 或 API，agent 可以透過 `terminal` 或 `web_extract` 呼叫它
- 它不需要自訂的 Python 整合，也不需要將 API 金鑰管理內建到 agent 中
- 範例：arXiv 搜尋、git 工作流程、Docker 管理、PDF 處理、透過 CLI 工具收發電子郵件

### 在以下情況做成工具：

- 它需要與 API 金鑰、驗證流程或由 agent 框架管理的多元件設定進行端對端整合
- 它需要自訂的處理邏輯，而且每次都必須精確執行（不是由 LLM 解讀的「盡力而為」）
- 它處理二進位資料、串流或即時事件，而這些無法透過終端機傳送
- 範例：瀏覽器自動化（Browserbase 工作階段管理）、TTS（音訊編碼 + 平台傳送）、視覺分析（base64 影像處理）

### 技能應該內建嗎？

內建技能（位於 `skills/`）會隨每一次 Hermes 安裝一起提供。它們應該**對大多數使用者廣泛有用**：

- 文件處理、網路研究、常見的開發工作流程、系統管理
- 被廣泛的各類人定期使用

如果你的技能是官方的且有用，但並非普遍需要（例如付費服務整合、重量級相依套件），請把它放在 **`optional-skills/`** — 它會隨 repo 一起提供，但預設不會啟用。使用者可以透過 `hermes skills browse` 發現它（標示為「official」），並用 `hermes skills install` 安裝它（沒有第三方警告，內建信任）。

如果你的技能是專門的、由社群貢獻的，或屬於利基用途，它比較適合放在 **Skills Hub** — 將它上傳到技能註冊庫，並在 [Nous Research Discord](https://discord.gg/NousResearch) 中分享。使用者可以用 `hermes skills install` 安裝它。

---

## 記憶體提供者：以獨立外掛形式提供

**我們不再接受新的記憶體提供者進入這個 repo。** `plugins/memory/` 已不再存放任何提供者（byterover 與 retaindb 已於 2026 年 11 月移至 Hermes Labs 外掛），而先前在程式碼樹內的提供者 hindsight、honcho、supermemory、mem0、openviking 與 holographic，現在都透過外掛目錄提供。如果你想新增一個記憶體後端，請將它發布為**獨立的外掛 repo**，讓使用者安裝到 `~/.hermes/plugins/`（或透過 pip entry point）。

獨立的記憶體外掛：

- 實作同一個 `MemoryProvider` ABC（`agent/memory_provider.py`）— `sync_turn`、`prefetch`、`shutdown`，以及可選的 `post_setup(hermes_home, config)`，用於設定精靈整合
- 使用同一個探索系統 — `discover_memory_providers()` 會從使用者／專案外掛目錄與 pip entry point 找到它們
- 透過 `post_setup()` 與 `hermes memory setup` 整合 — 無需觸碰核心程式碼
- 可以在 `cli.py` 檔案中透過 `register_cli(subparser)` 註冊自己的 CLI 子指令
- 獲得與程式碼樹內提供者完全相同的生命週期鉤子與設定管線

新增 `plugins/memory/` 底下新目錄的 PR 將被關閉，並附上將該提供者發布為其自身 repo 的指引。

這不是品質門檻 — 這是一個耦合與維護方面的決定。記憶體提供者是最常見的外掛類型，它們不應該全都住在這個程式碼樹裡。

---

## 第三方產品整合：以獨立外掛形式提供

同一條規則延伸到**任何整合他人產品或專案的外掛** — 可觀測性／指標後端、供應商 SaaS 連接器、分析儀表板、付費服務串接，以及類似的第三方整合。**這些不會進入這個 repo。**

原因是維護負擔，而不是品質。每一個被吸收進核心程式碼樹的外部產品，都變成我們要在一個快速變動的程式碼庫上持續維持其運作的責任，而其後端並不屬於我們，我們也無法控制。Hermes 發布很多東西，核心移動得很快；將第三方產品耦合進來，會對維護者造成無止境的負擔。

請改將這些發布為**獨立的外掛 repo**：

- 實作相關的 ABC，並使用既有的外掛探索路徑（`~/.hermes/plugins/`、專案 `.hermes/plugins/`，或 pip entry point）— 請參閱[建置 Hermes 外掛](https://hermes-agent.nousresearch.com/docs/guides/build-a-hermes-plugin)
- 透過我們已經公開的介面註冊生命週期鉤子（`pre_tool_call`、`post_tool_call`、`pre_llm_call`、`post_llm_call`、`on_session_start`、`on_session_end`）、工具（`ctx.register_tool`）與 CLI 子指令（`ctx.register_cli_command`）— 無需修改核心
- 如果你的外掛需要框架尚未公開的能力，那是一個**擴大通用外掛介面**的功能需求（一個新的鉤子或 `ctx` 方法）— 絕不要在核心中為你的外掛做特殊處理
- 在 [Nous Research Discord](https://discord.gg/NousResearch) 的 `#plugins-skills-and-skins` 頻道推廣它，讓使用者能找到並安裝它

一個製作良好的第三方產品外掛可以通過自動審查，卻仍因這個原因被關閉 — 這是一個放置位置的決定，而不是對程式碼的裁決。新增 `plugins/` 底下這類目錄的 PR 將被關閉，並附上將它發布為其自身 repo 的指引。

---

## 將外掛提交到目錄

獨立外掛透過[外掛目錄](https://hermes-agent.nousresearch.com/docs/user-guide/features/plugin-catalog)觸及使用者，該目錄可在 [Hermes Marketplace](https://hermes-agent.nousresearch.com/marketplace) 上瀏覽：向這個 repo 提出一個 PR，新增一個 `plugin-catalog/<name>.yaml` 檔案，將你的 repo 固定在一個確切的 commit 上。在開啟 PR 之前，請先閱讀**[提交到外掛目錄](https://hermes-agent.nousresearch.com/docs/developer-guide/plugins/catalog-submission)**。它涵蓋了要先檢查什麼（`hermes plugins validate --install-deps`）、審查如何進行，以及每一條接納規則。正式的規則位於 [`plugin-catalog/README.md`](plugin-catalog/README.md)；如果你更改了它們，請在同一個 PR 中更改文件頁面中鏡像的區塊（有一個測試會讓兩者保持一致）。

最常導致提交被退回的規則：外掛只能透過公開的鉤子、`ctx.register_*` API 與 Desktop SDK 擴充 Hermes（不得在執行階段修補核心程式碼或 Desktop 標記）、不得自我更新、必須宣告它註冊的能力，並且必須揭露有風險的行為。

---

## 開發設定

### 前置需求

| 需求 | 說明 |
|-------------|-------|
| **Git** | 已安裝 `git-lfs` 擴充功能 |
| **Python 3.14** | 專案要求 `>=3.14,<3.15`；PM 提供固定版本的直譯器 |
| **Node.js** | 使用 PM 固定的版本，或根目錄 `package.json` 接受的版本：`>=26` |
| **pnpm** | 恰好是 `pm/lock.json` 固定的版本；`source ./activate` 會提供它 |

### PM 開發者環境

使用 [PM 開發者工作流程](apps/docs/content/en/reference/package-management.md#developer-workflow)來進行準備、啟用、日常指令、
相依套件變更與測試環境。在設定之前先選擇你的開發
家目錄，以免實驗性程式碼遷移正式環境資料。

在每個新的 shell 中，從 repo 根目錄啟用。啟用會執行設定中
僅限執行階段的路徑，因此它會佈建一份全新的 checkout，並同步過時的相依套件。

Bash：

```bash
source ./activate
hermes --version
```

fish：

```fish
source ./activate.fish
hermes --version
```

PowerShell：

```powershell
. .\activate.ps1
hermes --version
```

執行 `hermes` 來使用這份 checkout。啟用會將它定義為這個
worktree 的一個函式，因此它會遮蔽全域的 `hermes` 指令或 MSIX 別名，並在
worktree 之外拒絕執行。PM 啟用會在將工具與 Python 相依套件加入 shell 之前，先同步它們。它不會
安裝 JS workspace，也不會重寫啟動器與 shell 設定。`deactivate`
會還原先前的 shell 環境並移除該函式。

若要在不啟用 shell 的情況下在環境中執行一個指令，請使用
`scripts/run-in-hermes-env CMD...`。

### 開發者指令（`just`）

不帶引數的 `just` 會列出每一個開發者指令。每個 recipe 都會呼叫這個
repo 中的一個腳本或工具，因此以下指令在沒有
`just` 的情況下也能運作。lefthook pre-commit 鉤子呼叫的是相同的 recipe。

| Recipe | 執行內容 |
|---|---|
| `just setup` | `setup-hermes.sh --runtime-only --test-environment`（PowerShell：`setup-hermes.ps1 -RuntimeOnly`） |
| `just check` | `scripts/check`，每一個會阻擋的 lint 檢查；`just check --only health` 可選擇檢查項目 |
| `just fix` | 固定版本的 ruff 加上 `--fix`，然後 `pnpm -r fix` |
| `just test <paths>` | `scripts/run_tests.sh <paths>`；即使帶有旗標，沒有路徑就拒絕啟動 |
| `just test-all` | 完整的 Python 測試套件 |
| `just js-install`、`just check-js`、`just test-js` | `pnpm install --frozen-lockfile`、`pnpm -r check`、`pnpm -r test`（在建置 `@hermes/ink` 之後） |
| `just desktop`、`just tui` | desktop 與 TUI 開發伺服器 |
| `just docs-install`、`just docs-build` | 文件 app 的 `npm ci` 與 `build` |
| `just docs-generate`、`just docs-check` | 重新產生技能文件頁面；然後執行 CI 執行的每一個文件檢查（已提交的頁面是否相符、連結、圖表） |
| `just lock` | `scripts/relock.sh`：在 `pyproject.toml` 變更後重新整理 `uv.lock`，然後重新同步 |
| `just check-repo-guards`、`just check-uv-lock` | repo-guards 的歷史、貢獻者與供應鏈步驟，以及 `uv.lock` 檢查，透過 `scripts/ci/local_step.sh` 對照與 `origin/main` 的合併基底執行 |
| `just check-icons`、`just lint-docker`、`just check-plugin-catalog`、`just check-nix` | 已提交圖示的檢查、對容器輸入執行 hadolint 與 shellcheck、目錄驗證器、`nix flake check` |
| `just test-catalog`、`just test-whatsapp-bridge`、`just test-rust` | 外掛目錄測試、WhatsApp bridge 的 node 測試（在 `just js-install-whatsapp-bridge` 之後）、bootstrap 安裝器的 `cargo test --lib` |

執行 Python 的 recipe 會經過 `scripts/run-in-hermes-env`，因此它們能在
一個從未啟用過的 shell 中運作。一個新的開發者指令，就是 `scripts/` 底下的一個腳本
加上一個呼叫它的 recipe；recipe 本身不包含邏輯。

在工作站上執行 `vitest run` 時，會從每台機器與每位使用者共用的一個集區中取得 worker 槽位：
每個硬體執行緒一個槽位、每個槽位一個 worker，並用 `flock` 在
`/run/user/<uid>/hermes-worker-slots` 中鎖定（或在
`~/.cache` 底下的一個依主機區分的目錄，macOS 上則是 `~/Library/Caches`）。套件的 `vitest.config.ts` 檔案會
透過 `scripts/vitest-worker-slots.mjs` 呼叫 `scripts/worker_slots.py`。
一個獨占集區的執行會取得 vitest 的通常大小（比機器執行緒數少一個 worker）；一個在其他執行持有槽位時啟動的執行，
會取得空閒的槽位，最多到集區的一半；一個執行會在所有槽位都被占用時等待，並指出
持有槽位的執行。一個執行會保留其槽位直到它結束，因此執行途中釋放的槽位
不會讓它變大。集區在 CI 中會被跳過（設定了 `CI` 時）、在 watch 模式下會被跳過，
以及當 `VITEST_MAX_WORKERS` 或 `--maxWorkers` 選擇了大小時也會被跳過。

### 手動開發與測試環境

先使用 [PM 開發者工作流程](apps/docs/content/en/reference/package-management.md#developer-workflow)來準備 Python 3.14（`>=3.14,<3.15`）。
用該 checkout 準備好的 Python，從該 checkout 執行這些指令。保持同一個
開發用 `HERMES_HOME`。PM 必須能先啟動，才能建置另一個
環境。在 Windows 上，在建置原始碼相依套件之前，先為你的
架構初始化原生的 C++ 建置環境。

建置一個獨立的直譯器，供測試與編輯器工具使用：

```bash
python -m pm.build_env --source . --out .venv --group dev --group test
```

PM 從已提交的 lock 進行建置，並在傳回新的直譯器之前檢查相依套件的一致性。
`test` 群組包含原生啟動器測試的
相依套件，且不會進入應用程式執行階段。如果測試需要
另一個已宣告的功能，請加入它的 `--extra`。

輸出必須不存在，即使是空目錄或符號連結也一樣。若要在相依套件變更後重新產生
它，請先停止它的處理程序，並刻意只移除
那個可拋棄的環境。PM 不會刪除既有的目的地。
不要執行原始的 pip 或 uv 指令來更改 PM 建置的環境。

若要將測試環境保留在 checkout 之外，請將 `.venv` 換成一個全新的絕對
路徑。將 `HERMES_PYTHON` 設定為該環境的直譯器：

- POSIX：`export HERMES_PYTHON="/absolute/path/to/hermes-dev/bin/python"`
- PowerShell：`$env:HERMES_PYTHON = 'C:\absolute\path\to\hermes-dev\Scripts\python.exe'`

正式的執行器會自動探索 repo 的 `.venv`。它會清除
`PYTHONPATH`，因此 pytest 必須安裝在直譯器自身的環境中。
這個測試環境不會取代 PM 的應用程式選擇或工具
儲存區。不要將內建 app 指向它，也不要安裝進 MSIX 承載內容中。

對於一個隔離的開發實例，在啟動原始碼指令之前，先選擇一個可拋棄的 `HERMES_HOME`。
使用 `hermes setup` 來設定它，而
不是將正式環境憑證複製進 checkout。

### JavaScript workspace 與文件 app

從 repo 根目錄執行 `pnpm install --frozen-lockfile`（`just js-install`），以安裝 desktop、
TUI、dashboard 與共用的 JS workspace。`pm/lock.json` 固定了 pnpm
（`source ./activate`，或在 PowerShell 中 `. .\activate.ps1`，會提供那個確切的
版本）。一個會執行生命週期腳本的安裝會拒絕任何其他的 pnpm，包括直接或
篩選過的 `pnpm install`：根目錄的 `preinstall` 腳本要求
`pm/lock.json` 的 pnpm（並拒絕 `npm install`），而 pnpm 10 與 11 也會拒絕
根目錄的 `engines.pnpm` 範圍。pnpm 12 在
`--ignore-scripts`、`--lockfile-only`（它會寫入 `pnpm-lock.yaml`）與 `pnpm fetch` 之下會跳過根目錄的 `preinstall`，
因此另一個 pnpm 12 在那裡不會被拒絕；CI 會用
固定版本的 pnpm，在 `--frozen-lockfile` 之下安裝每一個變更過的 lockfile。文件 app 是一個獨立的 npm 專案（有自己的 lockfile，不是 workspace）
（`just docs-install`、`just docs-build`）：

```bash
npm ci --prefix apps/docs
npm run build --prefix apps/docs
```

在 repo 根目錄與 JS workspace 資料夾中，npm 會拒絕每一個
安裝或解析相依套件的指令（帶或不帶 `--ignore-scripts`、
`--package-lock-only` 或 `--force` 的 `npm install`、`npm ci`、`update`、`dedupe`、`uninstall`、
`link`）：這些資料夾每一個都有一個帶有 `engine-strict=true` 的 `.npmrc`，且其
`package.json` 宣告了一個沒有任何 npm 能滿足的 `engines.npm`。`npm rebuild` 與
`npm pkg set` 不會被拒絕。明確的 `--engine-strict=false` 會覆寫該
拒絕。

`npx`、`npm exec` 與 `npm run` 仍可運作，因此 MCP 伺服器與工具仍能啟動。
但 `engine-strict` 適用於 checkout 中的任何地方：在這些資料夾中，以及透過
根目錄的 `.npmrc`，在每一個沒有自己 `package.json` 的資料夾中（`agent/`、
`tools/`、Docker 映像檔的 `/opt/hermes`）。在那裡，當 `npx` 要安裝的套件
或它拉入的任何非可選相依套件宣告了目前 Node
或 npm 不滿足的 `engines` 時，`npx` 會拒絕安裝該套件，而在 checkout 之外它只會警告。

使用對應 `package.json` engines 接受的 Node 版本。
原生 desktop 相依套件也可能需要平台的建置工具鏈。

標誌與圖示是從 `assets/nous-girl-*.svg` 與
`assets/backgrounds/` 產生的。`node scripts/generate-icons.mjs`（`just icons`）會用
Hermes 執行階段的 Python（`HERMES_PYTHON`，否則用 PATH 上的 `python`）來渲染它們：Pillow 與
resvg-py 是核心相依套件。產生的輸出會被提交，如果它們
過時，CI 會失敗；在更改任何來源 SVG 之後，請重新執行產生器並提交。

### 執行測試

在每一台主機上使用正式的執行器：

```bash
just test-all
just test tests/agent/ -v
```

這兩個 recipe 都呼叫 `scripts/run_tests.sh`；`just test` 沒有
路徑就拒絕啟動，而 `just test-all` 執行完整的測試套件。

在 Windows 上，透過 Bash 執行該腳本。當沒有本機的 `.venv` 或 `venv`
包含 pytest 時，執行器會接受上面明確的 `HERMES_PYTHON`。它會
清除憑證、隔離 `HERMES_HOME`，並透過 `scripts/run_tests_parallel.py` 在個別的
子處理程序中執行每一個測試檔案。它不使用 xdist。

對於 JS 變更，請執行相關的 JS workspace 檢查。原生安裝／更新
E2E 在可拋棄的 CI 主機上執行，絕不對開發者正在使用的 app 執行。
關於 PM 指令與執行階段歸屬，請參閱[套件管理](apps/docs/content/en/reference/package-management.md)。

---

## 專案結構

```
hermes-agent/
├── run_agent.py              # AIAgent facade (~1.5k LOC) — the turn loop lives in agent/conversation_loop.py + agent/turn_*.py
├── cli.py                    # HermesCLI class — interactive CLI orchestrator (~4.6k LOC + hermes_cli/cli_*_mixin.py)
├── persistence/              # Storage contracts; persistence/sqlite/ is the SQLite backend (FTS5 search, session titles)
├── persistence_assembly.py   # open_persistence(): the one entry point to a profile's store
├── batch_runner.py           # Parallel batch processing for trajectory generation
│
├── agent/                    # Agent internals (extracted modules)
│   ├── conversation_loop.py      # run_conversation() — the agent turn loop (phases in turn_*.py)
│   ├── tool_executor.py          # Tool dispatch (inline agent-level tools, delegate, registry)
│   ├── session_persistence.py    # Session/trajectory saving
│   ├── prompt_builder.py         # System prompt assembly (identity, skills, context files, memory)
│   ├── context_compressor.py     # Auto-summarization when approaching context limits
│   ├── auxiliary_client.py       # Resolves auxiliary OpenAI clients (summarization, vision)
│   ├── display.py                # KawaiiSpinner, tool progress formatting
│   ├── model_metadata.py         # Model context lengths, token estimation
│   └── trajectory.py             # Trajectory saving helpers
│
├── hermes_cli/               # CLI command implementations
│   ├── main.py                   # Entry point, argument parsing, command dispatch
│   ├── cli_*_mixin.py            # HermesCLI mixins (slash commands, display, session, ...)
│   ├── config.py                 # Config management, migration, env var definitions
│   ├── setup.py                  # Interactive setup wizard
│   ├── auth.py                   # Provider resolution, OAuth, Nous Portal (facade + auth_*.py siblings)
│   ├── models.py                 # OpenRouter model selection lists
│   ├── banner.py                 # Welcome banner, ASCII art
│   ├── commands.py               # Central slash command registry (CommandDef), autocomplete, gateway helpers
│   ├── callbacks.py              # Interactive callbacks (clarify, sudo, approval)
│   ├── doctor.py                 # Diagnostics
│   ├── skills_hub.py             # Skills Hub CLI + /skills slash command
│   ├── skin_engine.py            # Skin/theme engine — data-driven CLI visual customization
│   ├── web_server.py             # Dashboard server (facade + web_server_*.py siblings)
│   └── web_routers/              # Dashboard FastAPI routers (one file per surface)
│
├── tools/                    # Tool implementations (self-registering)
│   ├── registry.py               # Central tool registry (schemas, handlers, dispatch)
│   ├── approval.py               # Dangerous command detection + per-session approval
│   ├── terminal_tool.py          # Terminal orchestration (sudo, env lifecycle, backends)
│   ├── file_operations.py        # read_file, write_file, search, patch, etc.
│   ├── web_tools.py              # web_search, web_extract (Parallel/Firecrawl + Gemini summarization)
│   ├── vision_tools.py           # Image analysis via multimodal models
│   ├── delegate_task_tool.py     # The delegate_task tool (children are built and run in agent/subagents/)
│   ├── code_execution_tool.py    # Sandboxed Python with RPC tool access (env allowlists in code_execution_env.py)
│   ├── mcp/                      # MCP client (client.py + sibling modules: config, discovery, transport, ...)
│   ├── browser_use_cli.py        # browser_exec (Python over CDP); sessions in browser/session*.py, launcher in browser/launcher.py
│   ├── session_search_tool.py    # Search past conversations with FTS5 + anchored windows
│   ├── cronjob_tools.py          # Scheduled task management
│   ├── skill_tools.py            # Skill search, load, manage
│   └── environments/             # Terminal execution backends
│       ├── base.py                   # BaseEnvironment ABC
│       ├── local.py, docker.py, ssh.py, modal.py, daytona.py
│
├── gateway/                  # Messaging gateway
│   ├── run.py                    # GatewayRunner facade (~5.5k LOC); phases in run_*.py (startup, inbound, turn, busy, ...)
│   ├── slash_commands_*.py       # Gateway slash command handler mixins
│   ├── config.py                 # Platform configuration resolution
│   ├── session.py                # Session store, context prompts, explicit resets (+ session_*.py siblings)
│   └── platforms/                # Platform adapters
│       ├── telegram.py, discord_adapter.py, slack.py, whatsapp.py
│
├── scripts/                  # Installer and bridge scripts
│   ├── install.sh                # Linux/macOS installer
│   ├── install.ps1               # Windows PowerShell installer
│   └── whatsapp-bridge/          # Node.js WhatsApp bridge (Baileys)
│
├── skills/                   # Bundled skills (copied to ~/.hermes/skills/ on install)
├── optional-skills/          # Official optional skills (discoverable via hub, not activated by default)
├── tests/                    # Test suite
├── apps/docs/                # Documentation site, own install/lockfile (hermes-agent.nousresearch.com)
│
├── cli-config.yaml.example   # Example configuration (copied to ~/.hermes/config.yaml)
└── AGENTS.md                 # Development guide for AI coding assistants
```

### 使用者設定（儲存在 `~/.hermes/`）

| 路徑 | 用途 |
|------|---------|
| `~/.hermes/config.yaml` | 設定（模型、終端機、工具集、壓縮等） |
| `~/.hermes/.env` | API 金鑰與密鑰 |
| `~/.hermes/auth.json` | OAuth 憑證（Nous Portal） |
| `~/.hermes/skills/` | 所有啟用中的技能（內建 + 從 hub 安裝的 + agent 建立的） |
| `~/.hermes/memories/` | 持久記憶體（MEMORY.md、USER.md） |
| `~/.hermes/state.db` | SQLite 工作階段資料庫 |
| `~/.hermes/sessions/` | 閘道路由索引（`sessions.json`）、request-dump 麵包屑、閘道 `*.jsonl` 逐字稿，以及明確的 `/save` 匯出。自動的每工作階段 JSON 快照已不再寫入；state.db 是正式來源。 |
| `~/.hermes/cron/` | 排程工作資料 |
| `~/.hermes/whatsapp/session/` | WhatsApp bridge 憑證 |

---

## 架構概覽

### 核心迴圈

```
User message → AIAgent._run_agent_loop()
  ├── Build system prompt (prompt_builder.py)
  ├── Build API kwargs (model, messages, tools, reasoning config)
  ├── Call LLM (OpenAI-compatible API)
  ├── If tool_calls in response:
  │     ├── Execute each tool via registry dispatch
  │     ├── Add tool results to conversation
  │     └── Loop back to LLM call
  ├── If text response:
  │     ├── Persist session to DB
  │     └── Return final_response
  └── Context compression if approaching token limit
```

### 關鍵設計模式

- **工具自我註冊**：每個工具檔案在匯入時呼叫 `registry.register()`。`tools/schemas.py` 透過匯入所有工具模組來觸發探索。
- **工具集分組**：工具會分組為工具集（`web`、`terminal`、`file`、`browser` 等），可依平台啟用／停用。
- **工作階段持久化**：所有對話都透過儲存介面（`persistence/`，以 `persistence_assembly.open_persistence` 開啟）儲存在 SQLite 中，支援全文搜尋與唯一的工作階段標題。自動的逐工作階段 JSON 快照已移除。既有檔案會保持原樣不動；若要明確匯出，請使用 `/save json` 或 `hermes sessions export`。
- **暫時性注入**：系統提示與預填訊息是在 API 呼叫時注入，永遠不會持久化到資料庫或記錄中。
- **供應商抽象化**：代理程式可搭配任何相容於 OpenAI 的 API 運作。供應商解析在初始化時進行（Nous Portal OAuth、OpenRouter API 金鑰，或自訂端點）。
- **供應商路由**：使用 OpenRouter 時，config.yaml 中的 `provider_routing` 控制供應商選擇（依吞吐量／延遲／價格排序、允許／忽略特定供應商、資料保留政策）。這些會以 `extra_body.provider` 的形式注入 API 請求。

---

## 程式碼風格

- **PEP 8**，並有務實的例外（我們不強制嚴格的行長度）
- **形狀**：新程式碼遵循的資料夾、門面（facade）、家族套件與 Python 慣用寫法，見根目錄 `AGENTS.md` 的 § Packages and Python shape；程式碼健康修正文字也指向該處
- **註解**：僅在說明不明顯的意圖、取捨或 API 特性時才寫。不要敘述程式碼做了什麼——`# increment counter` 沒有任何幫助
- **錯誤處理**：捕捉特定的例外。用 `logger.warning()`／`logger.error()` 記錄——對於非預期的錯誤，使用 `exc_info=True`，讓堆疊追蹤出現在記錄中
- **錯誤訊息**：每一則面向使用者的錯誤訊息都要指出實際原因與補救步驟——永遠不要只說表面的症狀。缺少 API 金鑰是「no OpenRouter API key configured — set `OPENROUTER_API_KEY`」，永遠不是「payment/credit error」；失敗的請求要記錄例外類別與訊息（已遮蔽機密），而不是空的原因；逾時的長時間工作要回報逾時以及該工作去了哪裡，而不是一串備援路由的雜訊。如果你知道原因，就說出來；如果你不知道，就說你確實知道的加上要檢查什麼——永遠不要給一個指向別處的佔位內容。
- **跨平台**：永遠不要假設是 Unix。請參閱[跨平台相容性](#cross-platform-compatibility)
- **程式碼健康棘輪（ratchet）**：`python scripts/check` 會執行 CI 執行的每一項阻擋性 lint 檢查，並使用相同固定版本的工具。若要自動執行它，`python scripts/check --install-hook pre-push` 會判定你推送的每個分支的尖端，如同 CI 判定整個 PR，而不是每個中間提交（單獨使用 `--install-hook` 則改為在每次提交時執行，判定你暫存的內容；`--uninstall-hook` 會移除任一種；`--no-verify` 會跳過一次）。該 hook 涵蓋你複製儲存庫的每個 worktree，以每個推送尖端自己的檢查器判定該尖端，優先使用儲存庫的 `.venv`／`venv` Python（3.11+），並需要在 `PATH` 上有 ruff 0.15.10 或 `uv`；拉取更新後請重新執行 `--install-hook` 以重新整理 hook 腳本。其程式碼健康部分為每個函式與檔案設定各自的上限：新函式維持圈複雜度 ≤ 20、≤ 300 行且巢狀層級 ≤ 6，檔案 ≤ 2,000 行，而已超過目標的程式碼只能變得更小（已超過 2,000 行的檔案不得再成長：透過把 `<stem>.py` 變成 `<stem>/` 資料夾並將既有函式移入其中的主題模組來抵銷成長，永遠不要新增扁平的 `<stem>_<topic>.py`，除非該區域的 `AGENTS.md` 有規定；資料夾中的模型工具從 `tools/<stem>/tool.py` 註冊，那是工具探索在該處匯入的唯一檔案；新測試放在 `tests/<area>/<stem>/test_<topic>.py`）。模式規則（盲目的 `except Exception`、缺少逾時設定、`tools/` 下函式內的匯入、設定檔範圍危害，例如寫死的 `~/.hermes` 或新的 `HERMES_*` 環境變數）會追蹤每個既有違規所在的位置，因此既有債務永遠不會阻擋你，但新出現的實例會，即使它取代了你移除的相同違規也一樣。移動程式碼會保留其歷史：移至另一個檔案的函式或模組層級陳述式，會保留它原有的上限與既有違規，輕微編輯過的已移動函式也是如此，除非目的地已存在同名函式（此時被編輯的函式會以該函式的上限判定）。你同時重新命名又編輯的函式是新程式碼，留下原檔的複本也是。檢查器無法解析或測量的檔案會失敗。TypeScript 複雜度遵循 ESLint 的 `complexity` 規則，`scripts/code_health/ts_units.mjs` 另有說明者除外。每項發現都會印出其修正方式；真正的例外要在該行（或正上方僅含註解的一行）加上 `# health: allow <RULE> -- <why>` 註解，審查者會閱讀；ruff 的 `# noqa` 不能免除棘輪發現，而會記錄的廣泛捕捉必須保留追蹤資訊（`logger.exception` 或 `exc_info=True`）。啟發式規則會以警告形式印出，直到對已合併 PR 的凍結重播顯示它們精確到足以阻擋為止。規則與目標：`scripts/code_health/config.py`。維護者用該處的 `ENFORCEMENT` 切換整個棘輪（`blocking`、`advisory` 或 `off`）：它永遠從 main 讀取（CI：合併提交的第一個父提交；本機執行：`origin/main`），永遠不從受測分支讀取，因此對 main 的一行提交會在每個開啟中的 PR 下一次 CI 執行時到達它們（重新執行會重用舊的合併提交），並在 fetch 後到達每個本機 hook，而 PR 不能放寬自己的檢查；單一規則可用 `blocking=False` 降級。

### 在整合邊界大聲失敗

**在整合邊界大聲失敗。**當設定值、憑證或使用者提供的輸入無法使用時——佔位符權杖、空白的必填欄位、超出範圍的數字，例如 `TERMINAL_TIMEOUT=0`——要在讀取它的地方拒絕它並指出問題：在啟動時或寫入路徑給出清楚的錯誤，永遠不要默默地不做任何事，把困惑變成日後的除錯工作階段。每個邊界都在原地驗證自己的值；刻意不設共用的 `fail_loud` 輔助函式，因為單一呼叫端形狀無法適用所有情況——這條規則關乎使用者看到的行為，而不是你呼叫的函式。默默的預設值僅在該預設值是設定參考文件中記載的刻意產品選擇時才可接受；其他一切都應該告訴使用者什麼壞了、在哪裡壞的，以及要設定什麼。

---

## 新增工具

在撰寫工具之前，先問：[這應該改做成技能嗎？](#should-it-be-a-skill-or-a-tool)

工具會向中央註冊表自我註冊。每個工具檔案都把它的綱要、處理函式與註冊放在一起：

```python
"""my_tool — Brief description of what this tool does."""

import json
from tools.registry import registry


def my_tool(param1: str, param2: int = 10, **kwargs) -> str:
    """Handler. Returns a string result (often JSON)."""
    result = do_work(param1, param2)
    return json.dumps(result)


MY_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "my_tool",
        "description": "What this tool does and when the agent should use it.",
        "parameters": {
            "type": "object",
            "properties": {
                "param1": {"type": "string", "description": "What param1 is"},
                "param2": {"type": "integer", "description": "What param2 is", "default": 10},
            },
            "required": ["param1"],
        },
    },
}


def _check_requirements() -> bool:
    """Return True if this tool's dependencies are available."""
    return True


registry.register(
    name="my_tool",
    toolset="my_toolset",
    schema=MY_TOOL_SCHEMA,
    handler=lambda args, **kw: my_tool(**args, **kw),
    check_fn=_check_requirements,
)
```

**列出模組並把它接進工具集（兩者皆為必要）：**把模組名稱加入 `tools/registry.py` 中的 `_TOOL_MODULES`。`discover_builtin_tools()` 在 `tools.schemas` 載入時恰好匯入該清單，而當一個帶有頂層 `registry.register(...)` 呼叫的檔案不在其中時，`just check` 會失敗。

你仍然必須把工具名稱加入 `tools/toolsets.py` 中適當的清單（例如 `_HERMES_CORE_TOOLS` 或專用的工具集）；否則該工具雖然註冊了，卻永遠不會暴露給代理程式。如果你引入新的工具集，請在 `tools/toolsets.py` 中加入它，並把它接進相關的平台預設組合。

關於感知設定檔的路徑，以及外掛程式與核心的指引，請參閱 `AGENTS.md`（**Adding New Tools** 一節）。

---

## 新增技能

內建技能位於 `skills/`，依類別組織。官方選用技能在 `optional-skills/` 中使用相同結構：

```
skills/
├── research/
│   └── arxiv/
│       ├── SKILL.md              # Required: main instructions
│       └── scripts/              # Optional: helper scripts
│           └── search_arxiv.py
├── productivity/
│   └── ocr-and-documents/
│       ├── SKILL.md
│       ├── scripts/
│       └── references/
└── ...
```

### SKILL.md 格式

```markdown
---
name: my-skill
description: Brief description (shown in skill search results)
version: 1.0.0
author: Your Name
license: MIT
platforms: [macos, linux]          # Optional — restrict to specific OS platforms
                                   #   Valid: macos, linux, windows
                                   #   Omit to load on all platforms (default)
required_environment_variables:    # Optional — secure setup-on-load metadata
  - name: MY_API_KEY
    prompt: API key
    help: Where to get it
    required_for: full functionality
prerequisites:                     # Optional legacy runtime requirements
  env_vars: [MY_API_KEY]           #   Backward-compatible alias for required env vars
  commands: [curl, jq]             #   Advisory only; does not hide the skill
metadata:
  hermes:
    tags: [Category, Subcategory, Keywords]
    related_skills: [other-skill-name]
    fallback_for_toolsets: [web]       # Optional — show only when toolset is unavailable
    requires_toolsets: [terminal]      # Optional — show only when toolset is available
---

# Skill Title

Brief intro.

## When to Use
Trigger conditions — when should the agent load this skill?

## Prerequisites
Env vars, install steps, MCP setup, API key sourcing.

## How to Run
Canonical invocation through the `terminal` tool.

## Quick Reference
Table of common commands or API calls.

## Procedure
Step-by-step instructions the agent follows.

## Pitfalls
Known failure modes and how to handle them.

## Verification
How the agent confirms it worked.
```

### 平台專屬技能

技能可透過 `platforms` frontmatter 欄位宣告它們支援哪些作業系統平台。具有此欄位的技能，在不相容的平台上會自動從系統提示、`skills_list()` 與斜線指令中隱藏。

```yaml
platforms: [macos]            # macOS only (e.g., iMessage, Apple Reminders)
platforms: [macos, linux]     # macOS and Linux
platforms: [windows]          # Windows only
```

如果省略該欄位或欄位為空，技能會在所有平台上載入（向後相容）。macOS 專屬技能的範例請參閱 `skills/apple/`。

### 條件式技能啟用

技能可宣告控制它們何時出現在系統提示中的條件，依據目前工作階段中有哪些工具與工具集可用。這主要用於**備援技能**——只應在主要工具無法使用時顯示的替代方案。

`metadata.hermes` 下支援四個欄位：

```yaml
metadata:
  hermes:
    fallback_for_toolsets: [web]      # Show ONLY when these toolsets are unavailable
    requires_toolsets: [terminal]     # Show ONLY when these toolsets are available
    fallback_for_tools: [web_search]  # Show ONLY when these specific tools are unavailable
    requires_tools: [terminal]        # Show ONLY when these specific tools are available
```

**語意：**
- `fallback_for_*`：該技能是備援。當所列工具／工具集可用時，它會**隱藏**；當它們無法使用時，它會**顯示**。用於付費工具的免費替代方案。
- `requires_*`：該技能需要某些工具才能運作。當所列工具／工具集無法使用時，它會**隱藏**。用於依賴特定能力的技能（例如，只在有終端機存取權時才有意義的技能）。
- 如果兩者都指定，兩個條件都必須滿足，技能才會出現。
- 如果兩者都未指定，技能永遠顯示（向後相容）。

**範例：**

```yaml
# DuckDuckGo search — shown when Firecrawl (web toolset) is unavailable
metadata:
  hermes:
    fallback_for_toolsets: [web]

# Smart home skill — only useful when terminal is available
metadata:
  hermes:
    requires_toolsets: [terminal]

# Local browser fallback — shown when Browserbase is unavailable
metadata:
  hermes:
    fallback_for_toolsets: [browser]
```

篩選發生在 `agent/prompt_builder.py` 的提示建構時。`build_skills_system_prompt()` 函式從代理程式接收可用工具與工具集的集合，並使用 `_skill_should_show()` 評估每個技能的條件。

### 技能設定中繼資料

技能可透過 `required_environment_variables` frontmatter 欄位宣告載入時安全設定的中繼資料。缺少的值不會把技能從探索中隱藏；它們會在技能實際載入時觸發僅限 CLI 的安全提示。

```yaml
required_environment_variables:
  - name: TENOR_API_KEY
    prompt: Tenor API key
    help: Get a key from https://developers.google.com/tenor
    required_for: full functionality
```

使用者可跳過設定並繼續載入技能。Hermes 只向模型暴露中繼資料（`stored_as`、`skipped`、`validated`）——永遠不暴露機密值。

舊版 `prerequisites.env_vars` 仍受支援，並會正規化為新的表示法。

```yaml
prerequisites:
  env_vars: [TENOR_API_KEY]       # Legacy alias for required_environment_variables
  commands: [curl, jq]            # Advisory CLI checks
```

閘道與訊息工作階段永遠不會在頻道內收集機密；它們會指示使用者在本機執行 `hermes setup` 或更新 `~/.hermes/.env`。

**何時宣告必要的環境變數：**
- 該技能使用應在載入時安全收集的 API 金鑰或權杖
- 即使使用者跳過設定，該技能仍可有用，但可能優雅地降級

**何時宣告指令先決條件：**
- 該技能依賴可能未安裝的 CLI 工具（例如 `himalaya`、`openhue`、`ddgs`）
- 把指令檢查視為指引，而不是探索時的隱藏

範例請參閱 `optional-skills/media/gif-search/` 與 `skills/email/himalaya/`。

### 技能撰寫標準（HARDLINE）

每個新的或現代化的技能——內建、選用或貢獻的——在合併前都必須符合這些標準。審查者會拒絕違反它們的 PR。

1. **`description` ≤ 60 個字元，一句話，以句號結尾。**冗長的描述會膨脹技能清單 UI，並在載入許多技能時稀釋模型的注意力。陳述能力，而不是實作。不要用行銷用語（「powerful」、「comprehensive」、「seamless」、「advanced」）。不要重複技能名稱。用以下方式驗證：
   ```python
   import re, pathlib
   m = re.search(r'^description: (.*)$',
                 pathlib.Path('skills/<cat>/<name>/SKILL.md').read_text(),
                 re.MULTILINE)
   assert len(m.group(1)) <= 60, len(m.group(1))
   ```

   好的：`Search arXiv papers by keyword, author, category, or ID.`
   不好的：`A powerful and comprehensive skill that allows the agent to search arXiv for relevant academic papers using various criteria including keywords, authors, and categories.`

2. **SKILL.md 內文中引用的工具，必須是 Hermes 原生工具，或該技能明確預期的 MCP 伺服器。**當技能需要某項能力時，用反引號指出正確的工具名稱：`` `terminal` ``、`` `web_extract` ``、`` `web_search` ``、`` `read_file` ``、`` `write_file` ``、`` `patch` ``、`` `search_files` ``、`` `vision_analyze` ``、`` `browser_exec` ``、`` `delegate_task` ``、`` `image_generate` ``、`` `text_to_speech` ``、`` `cronjob` ``、`` `memory` ``、`` `skill_view` ``、`` `todo` ``、`` `execute_code` ``。

   不要提及代理程式已有封裝的 shell 公用程式：

   | 不要這樣說 | 改說 |
   |---|---|
   | `grep`、`rg` | `search_files` |
   | `cat`、`head`、`tail` | `read_file` |
   | `sed`、`awk` | `patch` |
   | `find`、`ls` | `search_files`（使用 `target='files'`） |
   | 用 `curl` 擷取內容 | `web_extract` |
   | `echo > file`、`cat <<EOF` | `write_file` |

   如果該技能依賴 MCP 伺服器，請指出該 MCP 伺服器的名稱，並在 `## Prerequisites` 中記錄其設定。第三方 CLI（例如 `ffmpeg`、`gh`、特定的 SDK）可以從腳本檔案內呼叫，但內文應把互動表述為「透過 `terminal` 工具呼叫」，而不是手動的 shell 工作階段。

3. **`platforms:` 門檻依實際腳本匯入稽核。**使用僅限 POSIX 的原語（`fcntl`、`termios`、`os.setsid`、用 `os.kill(pid, 0)` 檢查存活、`/proc`、寫死的 `/tmp` 路徑、`signal.SIGKILL`、bash heredoc、`osascript`、`apt`、`systemctl`）的技能，必須透過 `platforms:` frontmatter 宣告其支援的平台。預設立場是先修成跨平台——`tempfile.gettempdir()`、`pathlib.Path`、`psutil.pid_exists()`、以 Python 層級篩選取代 `grep`。僅當依賴確實綁定平台時，才縮小到較窄的集合（例如 `osascript` 僅限 macOS，`/proc` 僅限 Linux）。<!-- no-tmp: ok — names the POSIX-only anti-pattern reviewers look for -->

4. **`author` 先表彰人類貢獻者。**對於外部貢獻，貢獻者的真實姓名 + GitHub 帳號排在前面（`Jane Doe (jane-doe)`）；「Hermes Agent」是次要的協作者。如果貢獻者的提交顯示「Hermes Agent」為作者，因為他們用 Hermes 起草技能，請把它換成他們的實際姓名——表彰人類，而不是工具。

5. **SKILL.md 本文使用現代的章節順序。**`# <Skill> Skill` 標題、2-3 句說明它做什麼與不做什麼的簡介，然後：
   - `## When to Use` — 觸發條件
   - `## Prerequisites` — 環境變數、安裝步驟、MCP 設定、API 金鑰來源
   - `## How to Run` — 透過 `terminal` 工具的標準呼叫方式
   - `## Quick Reference` — 扁平的指令／API 參考
   - `## Procedure` — 附可複製貼上指令的編號步驟
   - `## Pitfalls` — 已知限制、速率限制、看似損壞但其實不是的情況
   - `## Verification` — 證明技能可運作的單一指令

   複雜技能以約 200 行為目標，簡單技能約 100 行。刪去多餘的簡介廢話、行銷內文，以及對已在 `## Prerequisites` 中記錄的環境變數的重新說明。

6. **腳本放在 `scripts/`，參考資料放在 `references/`，範本放在 `templates/`。**不要指望模型每次呼叫都內嵌撰寫解析器、XML 走訪器或非平凡的邏輯——請附上輔助腳本。在 SKILL.md 中以相對於技能目錄的路徑引用腳本。

7. **測試位於 `tests/skills/test_<skill>_skill.py`**，且只使用 stdlib + pytest + `unittest.mock`。不要有即時的網路呼叫。透過 `scripts/run_tests.sh tests/skills/test_<skill>_skill.py -q` 執行。必須在 hermetic CI 環境下通過（沒有 API 金鑰外洩）。對任何環境變數或檔案系統依賴，使用 `monkeypatch` 與 `tmp_path`。

8. **`.env.example` 的新增內容隔離在清楚劃定的區塊中。**不要動周圍的檔案——貢獻者提供的 `.env.example` 版本通常已過時，技能自身區塊之外的編輯會在搶救（salvage）時被丟棄。所有值都用 `#` 註解（它是文件，不是即時設定）。

### 技能指引

- **除非絕對必要，否則不要有外部依賴。**優先使用 stdlib Python、curl，以及既有的 Hermes 工具（`web_extract`、`terminal`、`read_file`）。
- **漸進式揭露。**把最常見的工作流程放在最前面。邊界情況與進階用法放在底部。
- **附上輔助腳本**來處理 XML/JSON 解析或複雜邏輯——不要指望 LLM 每次都內嵌撰寫解析器。
- **測試它。**執行 `hermes --toolsets skills -q "Use the X skill to do Y"`，並驗證代理程式正確遵循指示。

---

## 新增外觀／主題

Hermes 使用資料驅動的外觀系統——新增外觀不需要改程式碼。

**選項 A：使用者外觀（YAML 檔案）**

建立 `~/.hermes/skins/<name>.yaml`：

```yaml
name: mytheme
description: Short description of the theme

colors:
  banner_border: "#HEX"     # Panel border color
  banner_title: "#HEX"      # Panel title color
  banner_accent: "#HEX"     # Section header color
  banner_dim: "#HEX"        # Muted/dim text color
  banner_text: "#HEX"       # Body text color
  response_border: "#HEX"   # Response box border

spinner:
  waiting_faces: ["(⚔)", "(⛨)"]
  thinking_faces: ["(⚔)", "(⌁)"]
  thinking_verbs: ["forging", "plotting"]
  wings:                     # Optional left/right decorations
    - ["⟪⚔", "⚔⟫"]

branding:
  agent_name: "My Agent"
  welcome: "Welcome message"
  response_label: " ⚔ Agent "
  prompt_symbol: "⚔"

tool_prefix: "╎"             # Tool output line prefix
```

所有欄位都是選用的——缺少的值會繼承預設外觀。

**選項 B：內建外觀**

加入 `hermes_cli/skin_engine.py` 中的 `_BUILTIN_SKINS` dict。使用與上方相同的綱要，但以 Python dict 表示。內建外觀隨套件一起出貨，永遠可用。

**啟用方式：**
- CLI：`/skin mytheme`，或在 config.yaml 中設定 `display.skin: mytheme`
- 設定：`display: { skin: mytheme }`

完整綱要與既有外觀範例請參閱 `hermes_cli/skin_engine.py`。

---

## 跨平台相容性

Hermes 可在 Linux、macOS 與原生 Windows（以及 WSL2）上執行。撰寫觸及作業系統的程式時，請假設*任何*平台都可能走到你的程式路徑。

> **送出 PR 前：**執行 `scripts/check-windows-footguns.py`，找出你 diff 中常見的 Windows 不安全寫法。它以 grep 為基礎、成本很低；CI 也會在每個 PR 上執行它。

### 關鍵規則

1. **絕對不要呼叫 `os.kill(pid, 0)` 來檢查存活狀態。**`os.kill(pid, 0)` 是標準的 POSIX 慣用寫法，用來檢查「這個 PID 是否還活著」——訊號 0 是無作用的權限檢查。**但在 Windows 上它並非無作用。**Python 在 Windows 上的 `os.kill` 會將 `sig=0` 對應到 `CTRL_C_EVENT`（兩者的整數值都是 0、彼此衝突），並透過 `GenerateConsoleCtrlEvent(0, pid)` 傳送，進而將 Ctrl+C 廣播給包含目標 PID 的**整個主控台處理程序群組**。「探測是否存活」會悄悄變成「終止目標，以及經常連同共用其主控台的其他無關處理程序」。請參閱 [bpo-14484](https://bugs.python.org/issue14484)（自 2012 年開啟至今——基於相容性原因，永遠不會修復）。

   **建議做法：**使用 `psutil`（核心相依套件——永遠可用）：

   ```python
   import psutil
   if psutil.pid_exists(pid):
       # process is alive — safe on every platform
       ...
   ```

   如果你特別需要 hermes 的包裝函式（它有標準函式庫後備方案，供 PM 完成相依套件準備前的 scaffold 階段 import 使用），請使用 `gateway.status._pid_exists(pid)`。它會先呼叫 `psutil.pid_exists`，只有在 psutil 不知為何缺失時，才在 Windows 上退回手刻的 `OpenProcess + WaitForSingleObject` 流程。

   稽核新增呼叫點的 grep：`rg "os\.kill\([^,]+,\s*0\s*\)"`。非測試程式中出現的任何命中，推定都是 Windows 悄悄終止處理程序的 bug。

2. **執行外部指令前先用 `shutil.which()`——不要假設 Windows 有 Linux 的工具。**`wmic` 已在 Windows 10 21H1 及後續版本中移除。`ps`、`kill`、`grep`、`awk`、`fuser`、`lsof`、`pgrep` 以及大多數 POSIX CLI 工具在 Windows 上根本不存在。請用 `shutil.which("tool")` 測試是否可用，並退回 Windows 原生等效方案——通常是透過 `subprocess.run(["powershell", "-NoProfile", "-Command", ...])` 使用 PowerShell。

   列舉處理程序時：PowerShell 的 `Get-CimInstance Win32_Process` 是 `wmic process` 的現代替代方案。寫法範例請參閱 `hermes_cli/gateway.py::_scan_gateway_pids`。
   ```

3. **檔案編碼。**Windows 可能以 `cp1252` 儲存 `.env` 檔案。務必處理編碼錯誤：
   ```python
   try:
       load_dotenv(env_path)
   except UnicodeDecodeError:
       load_dotenv(env_path, encoding="latin-1")
   ```
   設定檔（`config.yaml`）可能被記事本與類似編輯器以 UTF-8 BOM 儲存——讀取可能被 Windows GUI 編輯器碰過的檔案時，請使用 `encoding="utf-8-sig"`。

4. **處理程序管理。**`os.setsid()`、`os.killpg()`、`os.fork()`、`os.getuid()` 以及 POSIX 訊號處理在 Windows 上都有所不同。請以 `platform.system()`、`sys.platform` 或 `hasattr(os, "setsid")` 加以防護：
   ```python
   if platform.system() != "Windows":
       kwargs["preexec_fn"] = os.setsid
   else:
       kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
   ```

   **建議做法：**若要終止某個處理程序「以及」其子處理程序（也就是 `os.killpg` 在 POSIX 上做的事），請使用 `psutil`——它在每個平台都能運作：
   ```python
   import psutil
   try:
       parent = psutil.Process(pid)
       # Kill children first (leaf-up), then the parent.
       for child in parent.children(recursive=True):
           child.kill()
       parent.kill()
   except psutil.NoSuchProcess:
       pass
   ```

5. **Windows 上不存在的訊號：`SIGALRM`、`SIGCHLD`、`SIGHUP`、`SIGUSR1`、`SIGUSR2`、`SIGPIPE`、`SIGQUIT`、`SIGKILL`。**在 Windows 上引用它們時，Python 的 `signal` 模組會在 import 時引發 `AttributeError`。請使用 `getattr(signal, "SIGKILL", signal.SIGTERM)`，或把整個區塊放在平台檢查之後。`loop.add_signal_handler` 在 Windows 上會引發 `NotImplementedError`——務必捕捉它。

6. **路徑分隔符號。**請使用 `pathlib.Path`，不要用 `/` 做字串串接。正斜線在 Windows 上幾乎到處都能用，但 `subprocess.run(["cmd.exe", "/c", ...])` 與其他 shell 情境可能需要反斜線——請在 subprocess 邊界以 `str(path)` 轉換，而不是在 Python 邏輯內部轉換。

7. **Windows 上的符號連結需要提升的權限**（除非已開啟開發者模式）。建立符號連結的測試需要 `@pytest.mark.skipif(sys.platform == "win32", reason="Symlinks require elevated privileges on Windows")`。

8. **POSIX 檔案模式（0o600、0o644 等）預設不會在 NTFS 上強制執行。**對 `stat().st_mode & 0o777` 做斷言的測試必須在 Windows 上跳過——這個概念無法對應。如需保護 Windows 上的機密檔案，請使用 ACL（`icacls`、`pywin32`）。

9. **Windows 上分離的背景常駐程式需要 `pythonw.exe`，而非 `python.exe`。**`python.exe` 總是會配置或附加到主控台，使它容易受到任何同層處理程序發出的 `CTRL_C_EVENT` 廣播影響。`pythonw.exe` 是無主控台的版本。請在 `subprocess.Popen(creationflags=...)` 中結合 `CREATE_NO_WINDOW | DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB`。參考實作請參閱 `hermes_cli/gateway_windows.py::_spawn_detached`。

10. **`subprocess.Popen` 搭配 `.cmd` 或 `.bat` shim 時，需要用 `shutil.which` 解析。**在 Windows 上將 `"npm"` 傳給 `Popen`，會找到 `npm.cmd` 旁邊那個無副檔名的 POSIX shebang shim，而 `CreateProcessW` 無法執行它——你會得到 `WinError 193 "not a valid Win32 application"`。請使用 `shutil.which("npm", path=node_bin)`，它會遵循 PATHEXT，並在 Windows 上挑選 `.CMD` 版本。

11. **不要用 shell shebang 來執行 Python。**`#!/usr/bin/env python` 只有在檔案透過 Unix shell 執行時才有用。Windows 上的 `subprocess.run(["./myscript.py"])` 即使檔案有 shebang 行也會失敗。務必明確呼叫 Python：`[sys.executable, "myscript.py"]`。

12. **安裝程式中的 shell 指令。**如果你修改 `scripts/install.sh`，請在 `scripts/install.ps1` 做等效修改。這兩個腳本是「在 Linux 上能跑不代表在 Windows 上能跑」的經典範例，而且已經多次彼此偏離——請讓它們保持同步。

13. **Windows 上已知會被 OneDrive 重新導向的路徑：**桌面（Desktop）、文件（Documents）、圖片（Pictures）、影片（Videos）。啟用 OneDrive 備份時的「真實」路徑是 `%USERPROFILE%\OneDrive\Desktop`（以此類推），而非 `%USERPROFILE%\Desktop`（它存在，但只是一個空殼）。請透過 `ctypes` + `SHGetKnownFolderPath`，或讀取 `Shell Folders` 登錄機碼來解析真實位置——絕不要假設是 `~/Desktop`。

14. **產生腳本中的 CRLF 與 LF。**Windows 的 `cmd.exe` 與 `schtasks` 會逐行解析；混合或僅有 LF 的換行可能會弄壞多行的 `.cmd` / `.bat` 檔案。產生 Windows 將執行的腳本時，請使用 `open(path, "w", encoding="utf-8", newline="\r\n")`——或 `open(path, "wb")` 加上明確的 bytes。

15. **同一行指令中的兩種不同引號規則。**`subprocess.run(["schtasks", "/TR", some_cmd])` → schtasks 本身會解析 `/TR`，而且 `some_cmd` 字串在工作觸發時會被 `cmd.exe` 重新解析。不同的解析器、不同的跳脫規則。請使用兩個分開的引號輔助函式，絕不要混用。參考配對請參閱 `hermes_cli/gateway_windows.py::_quote_cmd_script_arg` 與 `_quote_schtasks_arg`。

### 跨平台測試

測試主機專屬行為時，必須在該主機上執行。請為每個測試套用一個 `platforms` 標記，而不是修改 `sys.platform`：

```python
@pytest.mark.platforms("windows", arch="arm64")
def test_native_windows_arm64_behavior():
    ...
```

若支援多個主機，請使用一個帶有多個引數的標記，例如 `@pytest.mark.platforms("linux", "macos")`。不要堆疊主機標記。接受平台作為資料的純函式測試不需要主機標記。完整約定請參閱 [AGENTS.md](AGENTS.md#dont-fake-the-host-os)。

---

## 安全性考量

Hermes 具備終端機存取權限。安全性很重要。

### 現有防護

| 層級 | 實作 |
|-------|---------------|
| **Sudo 密碼傳遞** | 使用 `shlex.quote()` 防止 shell 注入 |
| **危險指令偵測** | `approval/gate.py` 中的正規表示式模式，搭配使用者核准流程 |
| **Cron 提示注入** | `tools/cronjob_tools.py` 中的掃描器會阻擋覆寫指令的模式 |
| **寫入拒絕清單** | 受保護路徑（`~/.ssh/authorized_keys`、`/etc/shadow`）透過 `os.path.realpath()` 解析，防止符號連結繞過 |
| **技能防護** | 針對從 hub 安裝之技能的安全性掃描器（`tools/skills_guard.py`） |
| **程式執行沙箱** | `execute_code` 子處理程序執行時，環境中會移除 API 金鑰 |
| **容器強化** | Docker：移除所有 capability、不允許權限提升、PID 上限、大小受限的 tmpfs |

### 貢獻安全性敏感程式時

- 將使用者輸入插入 shell 指令時，**務必使用 `shlex.quote()`**
- 在以路徑為基礎的存取控制檢查前，**以 `os.path.realpath()` 解析符號連結**
- **不要記錄機密。**API 金鑰、權杖與密碼絕不應出現在記錄輸出中
- 在工具執行外圍**捕捉廣泛的例外**，讓單次失敗不會使 agent 迴圈崩潰
- 如果你的變更觸及檔案路徑、處理程序管理或 shell 指令，**請在所有平台上測試**

如果你的 PR 影響安全性，請在說明中明確註記。

### 相依套件鎖定政策（供應鏈強化）

在 2026 年 3 月的 [litellm 供應鏈入侵事件](https://github.com/BerriAI/litellm/issues/24512)與 2026 年 5 月的 [Mini Shai-Hulud 蠕蟲攻擊行動](https://socket.dev/blog/tanstack-npm-packages-compromised-mini-shai-hulud-supply-chain-attack)之後，所有相依套件都必須遵循以下規則：

| 來源類型 | 必要處理方式 | 理由 |
|---|---|---|
| **PyPI 套件** | `>=floor,<next_major` | PyPI 版本一旦發布便不可變，但新版本仍可被推送進你的範圍。`<next_major` 上限可阻止 1.x 安裝升級到惡意的 2.0.0。 |
| **Git URL**（atroposlib、tinker、yc-bench、Baileys） | 完整 commit SHA | 分支與標籤都是可變的 ref；SHA 則以內容定址。 |
| **GitHub Actions** | 完整 commit SHA + 版本註解 | Action 標籤是可變的 ref（例如 2025 年 3 月的 tj-actions/changed-files）。請以 `uses: owner/action@<sha>  # vX.Y.Z` 鎖定 |
| **僅供 CI 使用的 pip 安裝** | `==exact` | 密封的 CI 建置；版本頻繁變動可以接受。 |

**PR 中每個新的 PyPI 相依套件都必須有 `<next_major` 上限。**新增無上限 `>=X.Y.Z` 規格的 PR 將被審查者退回。`repo-guards.yml` CI 工作流程的供應鏈步驟也會標記相依套件 manifest 的變更，以供人工審查。

**如何決定上限：**
- 如果套件版本是 `1.x.y`，使用 `<2`。
- 如果套件版本是 `0.x.y`（1.0 之前），使用 `<0.(current_minor + 2)`——例如目前是 `0.29.x`，就使用 `<0.32`。這能提供約 2 個 minor 版本的餘裕，同時讓範圍夠小，使敵意接管的版本不太可能落在其中。
- 例外：API 非常穩定的套件（例如 `aiohttp-socks`）可由審查者酌情使用 `<1`。

**範例：**
```toml
# ✅ Correct — post-1.0
"openai>=2.21.0,<3"
"pydantic>=2.12.5,<3"

# ✅ Correct — pre-1.0 (tight minor window)
"asyncpg>=0.29,<0.32"
"aiosqlite>=0.20,<0.23"
"hindsight-client>=0.4.22,<0.5"

# ❌ Rejected — no upper bound
"some-package>=1.2.3"

# ❌ Rejected — too tight (blocks legitimate patches)
"some-package==1.2.3"

# ❌ Rejected — too loose for pre-1.0 (allows 80 minor versions)
"some-package>=0.20,<1"
```

**參考 PR：**#2796（移除 litellm）、#2810（加上限）、#9801（SHA 鎖定 + 供應鏈稽核 CI，現為 `repo-guards.yml` 的步驟）。

---

## Pull Request 流程

### 分支命名

```
fix/description        # Bug fixes
feat/description       # New features
docs/description       # Documentation
test/description       # Tests
refactor/description   # Code restructuring
```

### 提交前

1. **執行測試**：`just test <paths>`（scripts/run_tests.sh），以取得與 CI 相同的環境與逐檔隔離。
2. **執行 lint 檢查**：`just check`（在本地執行會阻擋合併的 lint 通道）。
3. **手動測試**：執行 `hermes`，並實際走過你修改的程式路徑
4. **檢查跨平台影響**：如果你觸及檔案 I/O、處理程序管理或終端機處理，請考慮 macOS、Linux 與 WSL2
5. **讓 PR 保持聚焦**：每個 PR 只做一個邏輯變更。不要把 bug 修復、重構與新功能混在一起。

### PR 說明

請包含：
- **什麼**改變了，以及**為什麼**
- **如何測試**（bug 的重現步驟、功能的用法範例）
- 你在**哪些平台**上測試過
- 引用任何相關 issue

### Commit 訊息

我們使用 [Conventional Commits](https://www.conventionalcommits.org/)：

```
<type>(<scope>): <description>
```

| 類型 | 用於 |
|------|---------|
| `fix` | Bug 修復 |
| `feat` | 新功能 |
| `docs` | 文件 |
| `test` | 測試 |
| `refactor` | 程式重構（不改變行為） |
| `chore` | 建置、CI、相依套件更新 |

Scope：`cli`、`gateway`、`tools`、`skills`、`agent`、`install`、`whatsapp`、`security` 等。

範例：
```
fix(cli): prevent crash in save_config_value when model is a string
feat(gateway): add WhatsApp multi-user session isolation
fix(security): prevent shell injection in sudo password piping
test(tools): add unit tests for file_operations
```

---

## 回報問題

- 使用 [GitHub Issues](https://github.com/NousResearch/hermes-agent/issues)
- 包含：作業系統、Python 版本、Hermes 版本（`hermes --version`）、完整的錯誤 traceback
- 包含重現步驟
- 建立重複 issue 前，先檢查現有 issue
- 安全性漏洞請私下回報

---

## 社群

- **Discord**：[discord.gg/NousResearch](https://discord.gg/NousResearch)——用於提問、展示專案與分享技能
- **GitHub Discussions**：用於設計提案與架構討論
- **Skills Hub**：將專門技能上傳到 registry，並與社群分享

---

## 授權條款

提交貢獻即表示你同意你的貢獻將以 [MIT License](LICENSE) 授權。
