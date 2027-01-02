<p align="center">
  <a href="https://hermesagent.com/"><img src="assets/banner.png" alt="Hermes Agent" width="100%"></a>
</p>

<h1 align="center">Hermes Agent ☤</h1>

<p align="center">
  <strong>ШІ-агент, що самовдосконалюється, від <a href="https://nousresearch.com">Nous Research</a></strong>
</p>

<p align="center">
  <a href="https://hermesagent.com/">hermesagent.com</a> ·
  <a href="https://hermesagent.com/docs/">Документація</a> ·
  <a href="https://discord.gg/NousResearch">Discord</a> ·
  <a href="LICENSE">MIT</a>
</p>

<p align="center" dir="ltr">
  <a href="https://apps.apple.com/us/app/hermes-agent-by-nous-research/id6807440627"><img src="assets/app-store-badge.svg" height="40" alt="Завантажити Hermes Agent для iPhone в App Store"></a>&nbsp;
  <a href="https://play.google.com/store/apps/details?id=ai.nousresearch.hermes.mobile"><img src="assets/google-play-badge.png" width="134" height="40" alt="Завантажити Hermes Agent для Android у Google Play"></a>
</p>

<p align="center" dir="ltr"><a href="README.md">English</a> · <a href="README.es.md">Español</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ur-pk.md">اردو</a> · <strong>Українська</strong></p>

Hermes запам’ятовує ваші вподобання, шукає в попередніх розмовах і перетворює складні завдання на багаторазові навички. Запускайте його на ноутбуці або сервері та продовжуйте розмову зі смартфона.

<details>
<summary><strong>Що вміє Hermes?</strong></summary>

Використовуйте будь-яку модель — [Nous Portal](https://portal.nousresearch.com), OpenRouter, OpenAI, власну кінцеву точку та [багато інших](https://hermesagent.com/docs/integrations/providers). Перемикайтеся командою `hermes model` — без змін у коді та прив’язки до одного провайдера.

<table>
<tr><td><b>Справжній термінальний інтерфейс</b></td><td>Повноцінний TUI із багаторядковим редагуванням, автодоповненням слеш-команд, історією розмов, перериванням і переспрямуванням ходу та потоковим виводом інструментів.</td></tr>
<tr><td><b>Працює там, де зручно вам</b></td><td>Telegram, Discord, Slack, WhatsApp, Signal і CLI — усе в одному процесі шлюзу. Транскрибація голосових повідомлень і неперервність розмов між платформами.</td></tr>
<tr><td><b>Замкнений цикл навчання</b></td><td>Керована агентом пам’ять із періодичними нагадуваннями. Автономне створення навичок після складних завдань. Самоудосконалення навичок під час використання. Пошук по сеансах через FTS5 із підсумовуванням LLM для пригадування між сеансами. Діалектичне моделювання користувача <a href="https://github.com/plastic-labs/honcho">Honcho</a>. Сумісність із відкритим стандартом <a href="https://agentskills.io">agentskills.io</a>.</td></tr>
<tr><td><b>Заплановані автоматизації</b></td><td>Вбудований планувальник cron із доставкою на будь-яку платформу. Щоденні звіти, нічні резервні копії, щотижневі аудити — усе описується природною мовою і працює автономно.</td></tr>
<tr><td><b>Делегує та розпаралелює</b></td><td>Запускайте ізольованих субагентів для паралельних потоків роботи. У Desktop оберіть для них провайдера, модель і ліміти в розділі Settings → Model → Subagents, а потім натисніть Apply. Пишіть скрипти Python, які викликають інструменти через RPC, згортаючи багатокрокові конвеєри у ходи з нульовою витратою контексту.</td></tr>
<tr><td><b>Працює будь-де, не лише на ноутбуці</b></td><td>Шість вбудованих термінальних бекендів — локальний, Docker, SSH, Modal, Daytona та Vercel Sandbox — плюс плагінні бекенди, зокрема Singularity/Apptainer. Daytona та Modal забезпечують безсерверне збереження стану: середовище агента переходить у режим сну під час простою та прокидається за запитом, майже нічого не коштуючи між сеансами. Запускайте хоч на VPS за $5, хоч на кластері GPU.</td></tr>
<tr><td><b>Готовий до досліджень</b></td><td>Пакетна генерація траєкторій для навчання наступного покоління моделей із викликом інструментів.</td></tr>
</table>

</details>

## Швидке встановлення

<table dir="ltr">
<tr>
  <td width="33%" align="center" valign="top">
    <a href="https://hermesagent.com/desktop#downloads"><img src="assets/install-desktop.svg" width="32" height="32" alt=""><br><strong>Hermes Desktop</strong></a>
    <p dir="auto">Користуйтеся застосунком на macOS, Windows або Linux.</p>
    <a href="https://hermesagent.com/desktop#downloads"><strong>Завантажити Desktop →</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <a href="#hermes-cli"><img src="assets/install-cli.svg" width="32" height="32" alt=""><br><strong>Hermes CLI</strong></a>
    <p dir="auto">Працюйте в терміналі, запускайте скрипти або підключайтеся через SSH.</p>
    <a href="#hermes-cli"><strong>Встановити CLI →</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <a href="https://hermesagent.com/mobile#download"><img src="assets/install-mobile.svg" width="32" height="32" alt=""><br><strong>Hermes Mobile</strong></a>
    <p dir="auto">Продовжуйте розмову на iPhone або Android.</p>
    <a href="https://hermesagent.com/mobile#download"><strong>Отримати застосунок →</strong></a>
  </td>
</tr>
</table>

### Hermes CLI

#### Linux, macOS, WSL2

```bash
curl -fsSL https://hermesagent.com/install.sh | bash
```

#### Windows (нативно, PowerShell)

> **Зверніть увагу:** нативна версія для Windows працює без WSL — CLI, шлюз, TUI та інструменти доступні напряму. Якщо надаєте перевагу WSL2, однорядкова команда для Linux/macOS вище також підійде. Знайшли помилку? Будь ласка, [створіть issue](https://github.com/NousResearch/hermes-agent/issues).

Виконайте в PowerShell:

```powershell
iex (irm https://hermesagent.com/install.ps1)
```

Інсталятор із вихідного коду передає встановлення Python 3.14, Node.js, npm, pnpm, ripgrep, FFmpeg та залежностей Python менеджеру пакетів PM. Якщо Git відсутній, він завантажує перевірений архів Git for Windows у сховище інструментів Hermes і не замінює системний Git. Дивіться [способи встановлення](https://hermesagent.com/docs/getting-started/installation) для окремого пакета MSIX/App Installer і правил його оновлення.

> **Android / Termux:** для пристроїв aarch64 доступний підписаний APT-репозиторій із каналами `stable` (теґовані релізи) та попереднім `canary`. Пакет містить Python, Node.js і TUI. Користуйтеся [посібником для Termux](https://hermesagent.com/docs/getting-started/termux), а не скриптом встановлення для комп’ютерів і серверів.
>
> **Windows:** нативна робота у Windows повністю підтримується — команда PowerShell вище встановлює все необхідне. Якщо потрібна WSL2, команда для Linux також працює. Нативне встановлення розташовується в `%LOCALAPPDATA%\hermes`, а у WSL2 — у `~/.hermes`, як на Linux.

Після встановлення:

```bash
source ~/.bashrc    # перезавантажити оболонку (або: source ~/.zshrc)
hermes              # почати розмову!
```

### Усунення несправностей

#### Windows Defender або антивірус позначає `uv.exe` як шкідливе ПЗ

Якщо антивірус (Bitdefender, Windows Defender тощо) помістив `uv.exe` із теки `bin` Hermes (`%LOCALAPPDATA%\hermes\bin\uv.exe`) у карантин, це **хибне спрацювання**. Це `uv` від Astral — написаний на Rust менеджер пакетів Python, який Hermes використовує для свого середовища Python. Евристичні/ML-антивіруси часто реагують на непідписані бінарні файли Rust, що завантажують і встановлюють пакети.

**Щоб перевірити автентичність вашої копії:**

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

Якщо атестація повідомляє «Verification succeeded», а останній рядок виводить `True`, усе гаразд.

**Щоб додати Hermes до винятків:**
- **Windows Defender:** запустіть PowerShell від імені адміністратора → `Add-MpPreference -ExclusionPath "$env:LOCALAPPDATA\hermes\bin"`
- **Bitdefender:** додайте виняток у консолі Bitdefender (Protection > Antivirus > Settings > Manage Exceptions)
- Додавайте у винятки **теку**, а не хеш файлу — Hermes оновлює `uv`, і хеш змінюється з кожною версією

Більше контексту в upstream-звітах Astral: [astral-sh/uv#13553](https://github.com/astral-sh/uv/issues/13553), [astral-sh/uv#15011](https://github.com/astral-sh/uv/issues/15011), [astral-sh/uv#10079](https://github.com/astral-sh/uv/issues/10079).

---

## Початок роботи

```bash
hermes              # Інтерактивний CLI — почати розмову
hermes model        # Обрати провайдера LLM і модель
hermes tools        # Налаштувати ввімкнені інструменти
hermes config set   # Задати окремі параметри конфігурації
hermes config get   # Вивести окремі параметри конфігурації
hermes gateway      # Запустити шлюз повідомлень (Telegram, Discord тощо)
hermes setup        # Запустити повний майстер налаштування
hermes update       # Оновити до останньої версії
hermes doctor       # Діагностувати можливі проблеми
```

📖 **[Повна документація →](https://hermesagent.com/docs/)**

---

## Без збирання ключів API — Nous Portal

Hermes і надалі працює з будь-яким провайдером на ваш вибір. Але якщо не хочете збирати п’ять окремих ключів API для моделі, вебпошуку, генерації зображень, TTS та хмарного браузера, **[Nous Portal](https://portal.nousresearch.com)** охоплює все це в одній підписці:

- **300+ моделей** — обирайте будь-яку командою `/model <name>`
- **Tool Gateway** — вебпошук, генерація зображень (FAL), синтез мовлення (OpenAI), хмарний браузер (Browser Use) — усе через вашу підписку, без зайвих облікових записів.

Одна команда після чистого встановлення:

```bash
hermes setup --portal
```

Вона виконує вхід через OAuth, встановлює Nous провайдером і вмикає Tool Gateway. Перевірити активні сервіси будь-коли можна командою `hermes portal info`. Детальніше — на сторінці [Tool Gateway](https://hermesagent.com/docs/user-guide/features/tool-gateway).

Ви також можете підставляти власні ключі для окремих інструментів у будь-який момент — шлюз налаштовується для кожного бекенда окремо.

---

## Швидка довідка: CLI та месенджери

Hermes має дві точки входу: запустіть термінальний інтерфейс командою `hermes` або підніміть шлюз і спілкуйтеся через Telegram, Discord, Slack, WhatsApp, Signal чи Email. Під час розмови багато слеш-команд працюють однаково в обох інтерфейсах.

| Дія | CLI | Платформи повідомлень |
| --- | --- | --- |
| Почати розмову | `hermes` | Виконайте `hermes gateway setup` + `hermes gateway start`, потім напишіть боту |
| Почати нову розмову | `/new` або `/reset` | `/new` або `/reset` |
| Змінити модель | `/model [provider:model]` | `/model [provider:model]` |
| Обрати стиль (personality) | `/personality [name]` | `/personality [name]` |
| Повторити або скасувати останній хід | `/retry`, `/undo` | `/retry`, `/undo` |
| Стиснути контекст / перевірити використання | `/compress`, `/usage`, `/insights [--days N]` | `/compress`, `/usage`, `/insights [days]` |
| Переглянути навички | `/skills` або `/<skill-name>` | `/<skill-name>` |
| Перервати поточну роботу | `Ctrl+C` або нове повідомлення | `/stop` або нове повідомлення |
| Стан платформи | `/platforms` | `/status`, `/sethome` |

Повні списки команд наведено в [посібнику з CLI](https://hermesagent.com/docs/user-guide/cli) та [посібнику зі шлюзу повідомлень](https://hermesagent.com/docs/user-guide/messaging).

---

## Документація

Уся документація доступна на **[hermesagent.com/docs](https://hermesagent.com/docs/)**:

| Розділ | Що всередині |
| --- | --- |
| [Швидкий старт](https://hermesagent.com/docs/getting-started/quickstart) | Встановлення → налаштування → перша розмова за 2 хвилини |
| [Використання CLI](https://hermesagent.com/docs/user-guide/cli) | Команди, сполучення клавіш, стилі (personalities), сеанси |
| [Конфігурація](https://hermesagent.com/docs/user-guide/configuration) | Файл конфігурації, провайдери, моделі, усі параметри |
| [Шлюз повідомлень](https://hermesagent.com/docs/user-guide/messaging) | Telegram, Discord, Slack, WhatsApp, Signal, Home Assistant |
| [Безпека](https://hermesagent.com/docs/user-guide/security) | Підтвердження команд, прив’язка DM, ізоляція в контейнерах |
| [Інструменти та набори](https://hermesagent.com/docs/user-guide/features/tools) | 40+ інструментів, система наборів, термінальні бекенди |
| [Система навичок](https://hermesagent.com/docs/user-guide/features/skills) | Процедурна пам’ять, Skills Hub, створення навичок |
| [Пам’ять](https://hermesagent.com/docs/user-guide/features/memory) | Постійна пам’ять, профілі користувача, найкращі практики |
| [Інтеграція MCP](https://hermesagent.com/docs/user-guide/features/mcp) | Підключення будь-якого сервера MCP для розширення можливостей |
| [Планування cron](https://hermesagent.com/docs/user-guide/features/cron) | Заплановані завдання з доставкою на платформи |
| [Контекстні файли](https://hermesagent.com/docs/user-guide/features/context-files) | Проєктний контекст, що формує кожну розмову |
| [Архітектура](https://hermesagent.com/docs/developer-guide/architecture) | Структура проєкту, цикл агента, основні класи |
| [Як долучитися](https://hermesagent.com/docs/developer-guide/contributing) | Налаштування розробки, процес PR, стиль коду |
| [Довідник CLI](https://hermesagent.com/docs/reference/cli-commands) | Усі команди та прапорці |
| [Змінні середовища](https://hermesagent.com/docs/reference/environment-variables) | Повний довідник змінних середовища |

---

## Міграція з OpenClaw або іншого агента

Якщо ви переходите з OpenClaw, Claude Code, Codex CLI чи Cursor, Hermes може імпортувати ваші налаштування, пам’ять і навички (а для OpenClaw — також ключі API за вашим запитом).

**Під час налаштування:** `hermes setup` запитує, чи імпортувати дані з іншого агента, заздалегідь обирає знайдені (`~/.openclaw`, `~/.claude`, `~/.codex`, `~/.cursor`), встановлює офіційний плагін `agent-importers` і спершу показує попередній перегляд імпорту.

**Будь-коли після встановлення:**

```bash
hermes plugins install agent-importers          # once per profile
hermes import-agent openclaw                    # interactive migration (full preset)
hermes import-agent openclaw --dry-run          # preview what would be migrated
hermes import-agent openclaw --migrate-secrets  # also bring allowlisted API keys
hermes import-agent claude-code                 # or codex / cursor
```

Що імпортується з OpenClaw:

- **SOUL.md** — файл персони
- **Пам’ять** — записи `MEMORY.md` і `USER.md`
- **Навички** — користувацькі навички → `~/.hermes/skills/openclaw-imports/`
- **Список дозволених команд** — шаблони підтвердження
- **Налаштування месенджерів** — конфігурації платформ, дозволені користувачі, робоча тека
- **Ключі API** — дозволені секрети (Telegram, OpenRouter, OpenAI, Anthropic, ElevenLabs), лише з `--migrate-secrets`
- **Аудіоресурси TTS** — аудіофайли робочої області
- **Інструкції робочої області** — `AGENTS.md` (із `--workspace-target`)

Стара форма команди `hermes claw migrate` також працює. Дивіться [посібник із міграції з OpenClaw](https://hermesagent.com/docs/guides/migrate-from-openclaw) та [Імпорт з інших агентів](https://hermesagent.com/docs/user-guide/import-from-other-agents).

---

## Участь у розробці

Ми раді вашим внескам! Перегляньте [Посібник учасника](https://hermesagent.com/docs/developer-guide/contributing), щоб дізнатися про налаштування середовища, стиль коду та процес PR.

Почніть із [робочого процесу розробника PM](apps/docs/content/en/reference/package-management.md#developer-workflow) для активації, щоденної роботи, зміни залежностей і виходу із середовища.
У розділі [Налаштування розробки](CONTRIBUTING.md#development-setup) описано окреме тестове середовище та команди перевірки.

---

## Спільнота

- 💬 [Discord](https://discord.gg/NousResearch)
- 📚 [Skills Hub](https://agentskills.io)
- 🐛 [Issues](https://github.com/NousResearch/hermes-agent/issues)
- 🔌 [computer-use-linux](https://github.com/avifenesh/computer-use-linux) — MCP-сервер керування робочим столом Linux для Hermes та інших MCP-хостів із підтримкою дерев доступності AT-SPI, введення Wayland/X11, знімків екрана й таргетингу вікон композитора.
- 🔌 [HermesClaw](https://github.com/AaronWong1999/hermesclaw) — спільнотний міст для WeChat: запускайте Hermes Agent і OpenClaw на одному обліковому записі WeChat.

---

## Ліцензія

MIT — див. [LICENSE](LICENSE).

**Форки та сторонні облікові дані:** відкритим форкам і дистрибутивам Hermes Agent потрібен власний клієнт Google Cloud OAuth; заборонено повторно використовувати Client ID компанії Nous Research. Власний клієнт форка не отримає доступ до Connect with Gemini без схвалення Google.

Створено в [Nous Research](https://nousresearch.com).
