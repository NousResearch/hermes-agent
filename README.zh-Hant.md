<p align="center">
  <img src="assets/banner.png" alt="Hermes Agent" width="100%">
</p>

# Hermes Agent ☤
<p align="center">
  <a href="https://hermes-agent.nousresearch.com/">Hermes Agent</a> | <a href="https://hermes-agent.nousresearch.com/">Hermes Desktop</a>
</p>
<p align="center">
  <a href="https://hermes-agent.nousresearch.com/docs/"><img src="https://img.shields.io/badge/Docs-hermes--agent.nousresearch.com-FFD700?style=for-the-badge" alt="說明文件"></a>
  <a href="https://discord.gg/NousResearch"><img src="https://img.shields.io/badge/Discord-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/NousResearch/hermes-agent/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License: MIT"></a>
  <a href="https://nousresearch.com"><img src="https://img.shields.io/badge/Built%20by-Nous%20Research-blueviolet?style=for-the-badge" alt="Built by Nous Research"></a>
  <a href="README.md"><img src="https://img.shields.io/badge/Lang-English-blue?style=for-the-badge" alt="English"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/Lang-中文-red?style=for-the-badge" alt="中文"></a>
  <a href="README.zh-Hant.md"><img src="https://img.shields.io/badge/Lang-繁體中文-red?style=for-the-badge" alt="繁體中文"></a>
  <a href="README.ur-pk.md"><img src="https://img.shields.io/badge/Lang-اردو-green?style=for-the-badge" alt="اردو"></a>
  <a href="README.es.md"><img src="https://img.shields.io/badge/Lang-Español-orange?style=for-the-badge" alt="Español"></a>
</p>

**由 [Nous Research](https://nousresearch.com) 打造、會自我改進的 AI 代理人。** 它是唯一內建學習迴圈的代理人——能從經驗中建立技能、在使用過程中改進技能、提醒自己保存知識、搜尋自己過去的對話，並跨工作階段逐步建立對你的深入理解模型。把它跑在每月 5 美元的 VPS、GPU 叢集，或閒置時幾乎不花錢的 serverless 基礎設施上。它不綁在你的筆電上——當它在雲端 VM 上工作時，你可以從 Telegram 跟它對話。

想用什麼模型都可以——[Nous Portal](https://portal.nousresearch.com)、OpenRouter、OpenAI、你自己的 endpoint，以及[許多其他選擇](https://hermes-agent.nousresearch.com/docs/integrations/providers)。用 `hermes model` 切換——不用改程式碼，沒有綁定。

<table>
<tr><td><b>真正的終端機介面</b></td><td>完整 TUI，支援多行編輯、斜線指令自動完成、對話歷史、中斷與改向，以及串流工具輸出。</td></tr>
<tr><td><b>住在你所在的地方</b></td><td>Telegram、Discord、Slack、WhatsApp、Signal 與 CLI——全部來自同一個閘道程序。語音備忘錄轉錄、跨平台對話連續性。</td></tr>
<tr><td><b>封閉的學習迴圈</b></td><td>由代理人策展的記憶，附定期提醒。複雜任務後自動建立技能。技能在使用中自我改進。FTS5 工作階段搜尋搭配 LLM 摘要，支援跨工作階段回憶。<a href="https://github.com/plastic-labs/honcho">Honcho</a> 辯證式使用者建模。相容 <a href="https://agentskills.io">agentskills.io</a> 開放標準。</td></tr>
<tr><td><b>排程自動化</b></td><td>內建 cron 排程器，可投遞到任何平台。每日報告、每晚備份、每週稽核——全部用自然語言描述，無人值守執行。</td></tr>
<tr><td><b>委派與平行化</b></td><td>產生隔離的子代理人來平行處理工作流。在 Desktop 中，於「設定 → 模型 → 子代理人」選擇它們的供應商、模型與限制，再套用完整路由。撰寫透過 RPC 呼叫工具的 Python 程式，把多步驟管線收斂成零上下文成本的回合。</td></tr>
<tr><td><b>跑在任何地方，不只你的筆電</b></td><td>六種內建終端機後端——local、Docker、SSH、Modal、Daytona 與 Vercel Sandbox——外加 Singularity/Apptainer 等外掛後端。Daytona 與 Modal 提供 serverless 持久化——你的代理人環境在閒置時休眠、需要時喚醒，工作階段之間幾乎不花錢。跑在每月 5 美元的 VPS 或 GPU 叢集上都可以。</td></tr>
<tr><td><b>研究就緒</b></td><td>批次軌跡產生、軌跡壓縮，用於訓練下一代 tool-calling 模型。</td></tr>
</table>

---

## 快速安裝

### Linux、macOS、WSL2

```bash
curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash
```

### Windows（原生，PowerShell）

> **請注意：** 原生 Windows 不用 WSL 就能跑 Hermes——CLI、閘道、TUI 與工具全部原生運作。如果你偏好 WSL2，上面 Linux/macOS 的一行指令在那裡也能用。發現 bug？請[開 issue](https://github.com/NousResearch/hermes-agent/issues)。

在 PowerShell 中執行：

```powershell
iex (irm https://hermes-agent.nousresearch.com/install.ps1)
```

原始碼安裝程式會把 Python 3.14、Node.js、npm、pnpm、ripgrep、FFmpeg
與 Python 相依套件交給 PM 處理。如果沒有 Git，它會把已驗證的 Git
for Windows 壓縮檔放進 Hermes 的工具儲存區。它不會取代你系統上的 Git。
獨立的 MSIX/App Installer 套件及其更新歸屬，見[安裝方式](https://hermes-agent.nousresearch.com/docs/getting-started/installation)。

> **Android / Termux：** aarch64 裝置有已簽署的 APT 儲存庫，包含 `stable` 通道（標記版）與 prerelease 的 `canary` 通道。套件包含 Python、Node.js 與 TUI。請使用 [Termux 指南](https://hermes-agent.nousresearch.com/docs/getting-started/termux)，不要用桌面/伺服器安裝程式。
>
> **Windows：** 原生 Windows 完整支援——上面 PowerShell 的一行指令會安裝全部內容。如果你偏好 WSL2，Linux 指令在那裡也能用。原生 Windows 安裝位於 `%LOCALAPPDATA%\hermes`；WSL2 則和 Linux 一樣安裝在 `~/.hermes`。

安裝後：

```bash
source ~/.bashrc    # reload shell (or: source ~/.zshrc)
hermes              # start chatting!
```

### 疑難排解

#### Windows Defender 或防毒軟體把 `uv.exe` 標記為惡意軟體

如果你的防毒軟體（Bitdefender、Windows Defender 等）把 Hermes `bin` 資料夾（`%LOCALAPPDATA%\hermes\bin\uv.exe`）裡的 `uv.exe` 隔離，這是**誤判**。該檔案是 Astral 的 `uv`——Hermes 內附、用來管理其 Python 環境的 Rust Python 套件管理器。基於機器學習的防毒引擎常會標記未簽署、且會下載並安裝套件的 Rust 執行檔。

**驗證你的副本是否為正版：**

```powershell
# Install GitHub CLI if needed
winget install --id GitHub.cli

# Login to GitHub
gh auth login

# Run verification
$uv = "$env:LOCALAPPDATA\hermes\bin\uv.exe"
$ver = (& $uv --version).Split(' ')[1]
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$zip = "$env:TEMP\uv.zip"
Invoke-WebRequest "https://github.com/astral-sh/uv/releases/download/$ver/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip -UseBasicParsing
gh attestation verify $zip --repo astral-sh/uv
Expand-Archive $zip "$env:TEMP\uv_x" -Force
(Get-FileHash "$env:TEMP\uv_x\uv.exe").Hash -eq (Get-FileHash $uv).Hash
```

如果 attestation 顯示 "Verification succeeded"，且最後一行印出 `True`，就沒問題。

**把 Hermes 加入白名單：**
- **Windows Defender：** 以系統管理員身分執行 PowerShell → `Add-MpPreference -ExclusionPath "$env:LOCALAPPDATA\hermes\bin"`
- **Bitdefender：** 在 Bitdefender 主控台新增例外（Protection > Antivirus > Settings > Manage Exceptions）
- 白名單要加**資料夾**，不要加檔案雜湊——Hermes 更新 `uv` 時雜湊每個版本都會變

更多背景見上游 Astral 的報告：[astral-sh/uv#13553](https://github.com/astral-sh/uv/issues/13553)、[astral-sh/uv#15011](https://github.com/astral-sh/uv/issues/15011)、[astral-sh/uv#10079](https://github.com/astral-sh/uv/issues/10079)。

---

## 開始使用

```bash
hermes              # Interactive CLI — start a conversation
hermes model        # Choose your LLM provider and model
hermes tools        # Configure which tools are enabled
hermes config set   # Set individual config values
hermes config get   # Print individual config values
hermes gateway      # Start the messaging gateway (Telegram, Discord, etc.)
hermes setup        # Run the full setup wizard (configures everything at once)
hermes update       # Update to the latest version
hermes doctor       # Diagnose any issues
```

📖 **[完整說明文件 →](https://hermes-agent.nousresearch.com/docs/)**

---

## 省去收集 API key——Nous Portal

Hermes 可以搭配你想要的任何供應商——這一點不會變。但如果你不想為模型、網頁搜尋、圖片產生、TTS 與雲端瀏覽器分別收集五組 API key，**[Nous Portal](https://portal.nousresearch.com)** 用一份訂閱全部涵蓋：

- **300+ 個模型**——用 `/model <name>` 任選
- **Tool Gateway**——網頁搜尋、圖片產生（FAL）、文字轉語音（OpenAI）、雲端瀏覽器（Browser Use），全部透過你的訂閱路由。不需要額外帳號。

全新安裝只要一行指令：

```bash
hermes setup --portal
```

它會透過 OAuth 登入、把 Nous 設為你的供應商，並開啟 Tool Gateway。隨時用 `hermes portal info` 查看接通了什麼。完整細節見 [Tool Gateway 說明文件頁面](https://hermes-agent.nousresearch.com/docs/user-guide/features/tool-gateway)。

你仍然可以逐項工具自備 key——閘道是逐後端設定，不是全有或全無。

---

## CLI 與訊息平台快速對照

Hermes 有兩個進入點：在終端機介面輸入 `hermes`，或執行閘道並從 Telegram、Discord、Slack、WhatsApp、Signal 或 Email 跟它對話。進入對話後，許多斜線指令在兩個介面共用。

| 動作 | CLI | 訊息平台 |
| --- | --- | --- |
| 開始對話 | `hermes` | 執行 `hermes gateway setup` + `hermes gateway start`，再傳訊息給 bot |
| 開始新對話 | `/new` 或 `/reset` | `/new` 或 `/reset` |
| 切換模型 | `/model [provider:model]` | `/model [provider:model]` |
| 設定人格 | `/personality [name]` | `/personality [name]` |
| 重試或復原上一回合 | `/retry`、`/undo` | `/retry`、`/undo` |
| 壓縮上下文 / 查看用量 | `/compress`、`/usage`、`/insights [--days N]` | `/compress`、`/usage`、`/insights [days]` |
| 瀏覽技能 | `/skills` 或 `/<skill-name>` | `/<skill-name>` |
| 中斷目前工作 | `Ctrl+C` 或傳送新訊息 | `/stop` 或傳送新訊息 |
| 平台專屬狀態 | `/platforms` | `/status`、`/sethome` |

完整指令清單見 [CLI 指南](https://hermes-agent.nousresearch.com/docs/user-guide/cli)與[訊息閘道指南](https://hermes-agent.nousresearch.com/docs/user-guide/messaging)。

---

## 說明文件

所有說明文件都在 **[hermes-agent.nousresearch.com/docs](https://hermes-agent.nousresearch.com/docs/)**：

| 章節 | 內容 |
| --- | --- |
| [快速開始](https://hermes-agent.nousresearch.com/docs/getting-started/quickstart) | 安裝 → 設定 → 2 分鐘內第一次對話 |
| [CLI 使用](https://hermes-agent.nousresearch.com/docs/user-guide/cli) | 指令、按鍵綁定、人格、工作階段 |
| [設定](https://hermes-agent.nousresearch.com/docs/user-guide/configuration) | 設定檔、供應商、模型、所有選項 |
| [訊息閘道](https://hermes-agent.nousresearch.com/docs/user-guide/messaging) | Telegram、Discord、Slack、WhatsApp、Signal、Home Assistant |
| [安全性](https://hermes-agent.nousresearch.com/docs/user-guide/security) | 指令核准、DM 配對、容器隔離 |
| [工具與工具集](https://hermes-agent.nousresearch.com/docs/user-guide/features/tools) | 40+ 個工具、工具集系統、終端機後端 |
| [技能系統](https://hermes-agent.nousresearch.com/docs/user-guide/features/skills) | 程序性記憶、Skills Hub、建立技能 |
| [記憶](https://hermes-agent.nousresearch.com/docs/user-guide/features/memory) | 持久記憶、使用者設定檔、最佳實務 |
| [MCP 整合](https://hermes-agent.nousresearch.com/docs/user-guide/features/mcp) | 連接任何 MCP 伺服器以擴充能力 |
| [Cron 排程](https://hermes-agent.nousresearch.com/docs/user-guide/features/cron) | 排程任務與平台投遞 |
| [上下文檔案](https://hermes-agent.nousresearch.com/docs/user-guide/features/context-files) | 塑造每段對話的專案上下文 |
| [架構](https://hermes-agent.nousresearch.com/docs/developer-guide/architecture) | 專案結構、代理人迴圈、關鍵類別 |
| [貢獻](https://hermes-agent.nousresearch.com/docs/developer-guide/contributing) | 開發環境設定、PR 流程、程式碼風格 |
| [CLI 參考](https://hermes-agent.nousresearch.com/docs/reference/cli-commands) | 所有指令與旗標 |
| [環境變數](https://hermes-agent.nousresearch.com/docs/reference/environment-variables) | 完整環境變數參考 |

---

## 從 OpenClaw 或其他代理人遷移

如果你來自 OpenClaw、Claude Code、Codex CLI 或 Cursor，Hermes 可以匯入你的設定、記憶與技能（對 OpenClaw 而言，在你要求時也包含 API key）。

**設定期間：** `hermes setup` 會詢問是否從其他代理人匯入，預先選取它找到的來源（`~/.openclaw`、`~/.claude`、`~/.codex`、`~/.cursor`），安裝官方 `agent-importers` 外掛，並先預覽再執行匯入。

**安裝後隨時：**

```bash
hermes plugins install agent-importers          # once per profile
hermes import-agent openclaw                    # interactive migration (full preset)
hermes import-agent openclaw --dry-run          # preview what would be migrated
hermes import-agent openclaw --migrate-secrets  # also bring allowlisted API keys
hermes import-agent claude-code                 # or codex / cursor
```

從 OpenClaw 匯入的內容：

- **SOUL.md**——人格檔案
- **記憶**——MEMORY.md 與 USER.md 條目
- **技能**——使用者建立的技能 → `~/.hermes/skills/openclaw-imports/`
- **指令允許清單**——核准模式
- **訊息設定**——平台設定、允許的使用者、工作目錄
- **API key**——允許清單內的密鑰（Telegram、OpenRouter、OpenAI、Anthropic、ElevenLabs），僅在使用 `--migrate-secrets` 時
- **TTS 資產**——工作區音訊檔案
- **工作區指示**——AGENTS.md（使用 `--workspace-target` 時）

`hermes claw migrate` 仍可作為舊寫法使用。見 [OpenClaw 遷移指南](https://hermes-agent.nousresearch.com/docs/guides/migrate-from-openclaw)與[從其他代理人匯入](https://hermes-agent.nousresearch.com/docs/user-guide/import-from-other-agents)。

---

## 貢獻

歡迎貢獻！開發環境設定、程式碼風格與 PR 流程見[貢獻指南](https://hermes-agent.nousresearch.com/docs/developer-guide/contributing)。

啟用、日常使用、相依套件變更與離開環境，先從 [PM 開發者工作流](apps/docs/content/en/reference/package-management.md#developer-workflow)
開始。
[開發環境設定](CONTRIBUTING.md#development-setup)涵蓋獨立的測試環境與驗證指令。

---

## 社群

- 💬 [Discord](https://discord.gg/NousResearch)
- 📚 [Skills Hub](https://agentskills.io)
- 🐛 [Issues](https://github.com/NousResearch/hermes-agent/issues)
- 🔌 [computer-use-linux](https://github.com/avifenesh/computer-use-linux)——給 Hermes 與其他 MCP 主機用的 Linux 桌面控制 MCP 伺服器，具備 AT-SPI 無障礙樹、Wayland/X11 輸入、螢幕截圖與合成器視窗定位。
- 🔌 [HermesClaw](https://github.com/AaronWong1999/hermesclaw)——社群微信橋接：在同一個微信帳號上同時執行 Hermes Agent 與 OpenClaw。

---

## 授權

MIT——見 [LICENSE](LICENSE)。

**Fork 與第三方憑證：** Hermes Agent 的開源 fork 與再散布版本需要自己的 Google Cloud OAuth 用戶端，不得重用 Nous Research 的 Client ID。Fork 自己的用戶端除非經 Google 核准，否則無法取得 Connect with Gemini 存取權。

由 [Nous Research](https://nousresearch.com) 打造。
