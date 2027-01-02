<p align="center">
  <a href="https://hermesagent.com/"><img src="assets/banner.png" alt="Hermes Agent" width="100%"></a>
</p>

<h1 align="center">Hermes Agent ☤</h1>

<p align="center">
  <strong>Самообучающийся ИИ-агент от <a href="https://nousresearch.com">Nous Research</a></strong>
</p>

<p align="center">
  <a href="https://hermesagent.com/">hermesagent.com</a> ·
  <a href="https://hermesagent.com/docs/">Документация</a> ·
  <a href="https://discord.gg/NousResearch">Discord</a> ·
  <a href="LICENSE">MIT</a>
</p>

<p align="center" dir="ltr">
  <a href="https://apps.apple.com/us/app/hermes-agent-by-nous-research/id6807440627"><img src="assets/app-store-badge.svg" height="40" alt="Скачать Hermes Agent для iPhone в App Store"></a>&nbsp;
  <a href="https://play.google.com/store/apps/details?id=ai.nousresearch.hermes.mobile"><img src="assets/google-play-badge.png" width="134" height="40" alt="Скачать Hermes Agent для Android в Google Play"></a>
</p>

<p align="center" dir="ltr"><a href="README.md">English</a> · <a href="README.es.md">Español</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ur-pk.md">اردو</a> · <strong>Русский</strong></p>

Hermes запоминает ваши предпочтения, находит информацию в прошлых беседах и превращает опыт решения сложных задач в навыки, которые можно использовать повторно. Запустите его на ноутбуке или сервере и продолжите разговор с телефона.

<details>
<summary><strong>Что умеет Hermes?</strong></summary>

Выберите модель в [Nous Portal](https://portal.nousresearch.com), OpenRouter, OpenAI или у [другого провайдера](https://hermesagent.com/docs/integrations/providers). Можно подключить и собственный сервер. Команда `hermes model` позволяет сменить модель или провайдера без правок в коде.

<table>
<tr><td><b>Работа в терминале</b></td><td>В текстовом интерфейсе можно редактировать многострочные сообщения, пользоваться автодополнением команд с косой чертой, просматривать историю бесед, прерывать работу агента и менять задачу. Результаты работы инструментов видны по мере поступления.</td></tr>
<tr><td><b>Общение на разных платформах</b></td><td>Один процесс шлюза обслуживает Telegram, Discord, Slack, WhatsApp, Signal и командную строку. Hermes расшифровывает голосовые сообщения и позволяет продолжить беседу на другой платформе.</td></tr>
<tr><td><b>Обучение на собственном опыте</b></td><td>Агент сам ведёт записи в памяти и периодически получает напоминания их обновить. Решив сложную задачу, он создаёт навык и совершенствует его по мере использования. Полнотекстовый поиск FTS5 по прошлым сеансам и резюме от языковой модели помогают восстановить контекст. <a href="https://github.com/plastic-labs/honcho">Honcho</a> строит модель пользователя на основе диалога. Поддерживается открытый стандарт <a href="https://agentskills.io">agentskills.io</a>.</td></tr>
<tr><td><b>Задачи по расписанию</b></td><td>Встроенный планировщик cron отправляет результаты на любую платформу. Опишите своими словами, какие отчёты готовить каждый день, что копировать по ночам и что проверять раз в неделю. Дальше задания выполняются автоматически.</td></tr>
<tr><td><b>Делегирование и параллельная работа</b></td><td>Запускайте изолированных субагентов для параллельных задач. В Hermes Desktop откройте Settings → Model → Subagents, выберите провайдера, модель и лимиты, затем нажмите Apply, чтобы применить все настройки сразу. Сценарии на Python могут вызывать инструменты по RPC и выполнять цепочки действий за один ход, не расходуя контекст на промежуточные результаты.</td></tr>
<tr><td><b>Выбор среды запуска</b></td><td>Встроены шесть вариантов работы с терминалом — локально, в Docker, по SSH, в Modal, Daytona или Vercel Sandbox. Другие среды, например Singularity/Apptainer, подключаются через плагины. В Daytona и Modal бессерверное окружение агента сохраняет состояние, засыпает при простое и просыпается по запросу. Между сеансами расходы минимальны. Hermes можно запустить и на VPS за 5 долларов, и на кластере с GPU.</td></tr>
<tr><td><b>Инструменты для исследований</b></td><td>Пакетная генерация траекторий действий агента для обучения новых моделей, которые умеют вызывать инструменты.</td></tr>
</table>

</details>

## Быстрая установка

<table dir="ltr">
<tr>
  <td width="33%" align="center" valign="top">
    <a href="https://hermesagent.com/desktop#downloads"><img src="assets/install-desktop.svg" width="32" height="32" alt=""><br><strong>Hermes Desktop</strong></a>
    <p dir="auto">Приложение для macOS, Windows и Linux.</p>
    <a href="https://hermesagent.com/desktop#downloads"><strong>Скачать Hermes Desktop →</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <a href="#hermes-cli"><img src="assets/install-cli.svg" width="32" height="32" alt=""><br><strong>Hermes CLI</strong></a>
    <p dir="auto">Работайте в терминале, запускайте скрипты или подключайтесь по SSH.</p>
    <a href="#hermes-cli"><strong>Установить CLI →</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <a href="https://hermesagent.com/mobile#download"><img src="assets/install-mobile.svg" width="32" height="32" alt=""><br><strong>Hermes Mobile</strong></a>
    <p dir="auto">Продолжайте беседу на iPhone или Android.</p>
    <a href="https://hermesagent.com/mobile#download"><strong>Скачать приложение →</strong></a>
  </td>
</tr>
</table>

### Hermes CLI

#### Linux, macOS, WSL2

```bash
curl -fsSL https://hermesagent.com/install.sh | bash
```

#### Windows без WSL (PowerShell)

> **Обратите внимание.** Командная строка, шлюз, текстовый интерфейс и инструменты Hermes работают в Windows без WSL. Если вы предпочитаете WSL2, воспользуйтесь командой для Linux и macOS выше. Об ошибках [сообщайте на GitHub](https://github.com/NousResearch/hermes-agent/issues).

Выполните в PowerShell следующую команду.

```powershell
iex (irm https://hermesagent.com/install.ps1)
```

При установке из исходного кода менеджер пакетов PM устанавливает Python 3.14, Node.js, npm, pnpm, ripgrep, FFmpeg
и зависимости Python. Если Git отсутствует, установщик помещает проверенный архив Git for Windows
в хранилище инструментов Hermes. Системная версия Git остаётся без изменений.
В разделе [«Способы установки»](https://hermesagent.com/docs/getting-started/installation) описаны отдельный пакет MSIX, его установка через App Installer
и порядок его обновления.

> **Android / Termux.** Для устройств aarch64 доступен репозиторий APT с цифровой подписью. Канал `stable` содержит выпуски с тегами, а `canary` — предварительные сборки. В пакет входят Python, Node.js и текстовый интерфейс. Для установки в Termux следуйте [отдельной инструкции](https://hermesagent.com/docs/getting-started/termux). Скрипт для компьютеров и серверов здесь не подходит.
>
> **Windows.** Команда PowerShell выше устанавливает всё необходимое для полноценной работы в Windows. В WSL2 используйте команду для Linux. В Windows Hermes устанавливается в `%LOCALAPPDATA%\hermes`, а в WSL2 — в `~/.hermes`, как и в Linux.

После установки перечитайте настройки оболочки и запустите Hermes.

```bash
source ~/.bashrc    # reload shell (or: source ~/.zshrc)
hermes              # start chatting!
```

### Устранение неполадок

#### Защитник Windows или другой антивирус считает `uv.exe` вредоносным

Если антивирус (например, Bitdefender или Защитник Windows) поместил в карантин файл `uv.exe` из папки `bin` в каталоге Hermes (`%LOCALAPPDATA%\hermes\bin\uv.exe`), это может быть **ложным срабатыванием**. В комплект Hermes входит `uv` от Astral — написанный на Rust менеджер пакетов для управления окружением Python. Антивирусы на основе машинного обучения часто реагируют на неподписанные программы на Rust, которые скачивают и устанавливают пакеты.

**Как проверить подлинность файла**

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

Если вы видите сообщение «Verification succeeded», а последняя команда выводит `True`, хеш файла совпадает с хешем проверенной версии.

**Как добавить Hermes в исключения после проверки**
- **Защитник Windows.** Запустите PowerShell от имени администратора → `Add-MpPreference -ExclusionPath "$env:LOCALAPPDATA\hermes\bin"`
- **Bitdefender.** Добавьте исключение в консоли Bitdefender (Protection → Antivirus → Settings → Manage Exceptions).
- При обновлении `uv` меняется хеш файла, поэтому в исключениях указывают **папку**.

Подробности есть в обсуждениях проекта Astral [astral-sh/uv#13553](https://github.com/astral-sh/uv/issues/13553), [astral-sh/uv#15011](https://github.com/astral-sh/uv/issues/15011) и [astral-sh/uv#10079](https://github.com/astral-sh/uv/issues/10079).

---

## Начало работы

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

📖 **[Полная документация →](https://hermesagent.com/docs/)**

---

## Nous Portal — одна подписка вместо пяти ключей API

Hermes по-прежнему поддерживает провайдера по вашему выбору. С подпиской **[Nous Portal](https://portal.nousresearch.com)** не придётся получать отдельные ключи API для модели, веб-поиска, генерации изображений, синтеза речи и облачного браузера.

- **Более 300 моделей** — любую из них можно выбрать командой `/model <name>`.
- **Tool Gateway** — доступ к веб-поиску, генерации изображений (FAL), синтезу речи (OpenAI) и облачному браузеру (Browser Use) по одной подписке. Дополнительные учётные записи не нужны.

Сразу после установки достаточно одной команды.

```bash
hermes setup --portal
```

Она запустит авторизацию по OAuth, выберет Nous в качестве провайдера и включит Tool Gateway. В любой момент можно проверить подключения командой `hermes portal info`. Подробнее см. в [документации Tool Gateway](https://hermesagent.com/docs/user-guide/features/tool-gateway).

Для каждого инструмента можно в любой момент указать свой ключ. Подключение через шлюз настраивается отдельно для каждого сервиса.

---

## Краткий справочник по командам в терминале и мессенджерах

Чтобы открыть текстовый интерфейс в терминале, выполните `hermes`. Чтобы общаться с Hermes через Telegram, Discord, Slack, WhatsApp, Signal или электронную почту, запустите шлюз. Во время беседы многие команды с косой чертой работают одинаково в обоих интерфейсах.

| Действие | Командная строка | Мессенджеры |
| --- | --- | --- |
| Начать общение | `hermes` | Выполните `hermes gateway setup` и `hermes gateway start`, затем напишите боту |
| Начать новую беседу | `/new` или `/reset` | `/new` или `/reset` |
| Сменить модель | `/model [provider:model]` | `/model [provider:model]` |
| Выбрать характер агента | `/personality [name]` | `/personality [name]` |
| Повторить или отменить последний ход | `/retry`, `/undo` | `/retry`, `/undo` |
| Сжать контекст или посмотреть статистику | `/compress`, `/usage`, `/insights [--days N]` | `/compress`, `/usage`, `/insights [days]` |
| Посмотреть навыки | `/skills` или `/<skill-name>` | `/<skill-name>` |
| Прервать текущую задачу | `Ctrl+C` или новое сообщение | `/stop` или новое сообщение |
| Проверить состояние подключения к платформе | `/platforms` | `/status`, `/sethome` |

Полные списки команд приведены в [руководстве по CLI](https://hermesagent.com/docs/user-guide/cli) и [руководстве по шлюзу сообщений](https://hermesagent.com/docs/user-guide/messaging).

---

## Документация

Вся документация доступна на **[hermesagent.com/docs](https://hermesagent.com/docs/)**.

| Раздел | Содержание |
| --- | --- |
| [Быстрый старт](https://hermesagent.com/docs/getting-started/quickstart) | От установки и настройки до первой беседы за 2 минуты |
| [Работа в командной строке](https://hermesagent.com/docs/user-guide/cli) | Команды, сочетания клавиш, характер агента и сеансы |
| [Настройка](https://hermesagent.com/docs/user-guide/configuration) | Файл конфигурации, провайдеры, модели и все параметры |
| [Шлюз сообщений](https://hermesagent.com/docs/user-guide/messaging) | Telegram, Discord, Slack, WhatsApp, Signal, Home Assistant |
| [Безопасность](https://hermesagent.com/docs/user-guide/security) | Подтверждение команд, привязка через личные сообщения, изоляция контейнеров |
| [Инструменты и их наборы](https://hermesagent.com/docs/user-guide/features/tools) | Более 40 инструментов, объединение в наборы, среды выполнения команд |
| [Система навыков](https://hermesagent.com/docs/user-guide/features/skills) | Процедурная память, каталог Skills Hub и создание навыков |
| [Память](https://hermesagent.com/docs/user-guide/features/memory) | Долговременная память, профили пользователей и рекомендации |
| [Интеграция с MCP](https://hermesagent.com/docs/user-guide/features/mcp) | Подключение любого MCP-сервера для расширения возможностей |
| [Планировщик cron](https://hermesagent.com/docs/user-guide/features/cron) | Запуск задач по расписанию и доставка результатов на выбранную платформу |
| [Файлы контекста](https://hermesagent.com/docs/user-guide/features/context-files) | Сведения о проекте, которые учитываются в каждой беседе |
| [Архитектура](https://hermesagent.com/docs/developer-guide/architecture) | Структура проекта, рабочий цикл агента и основные классы |
| [Участие в разработке](https://hermesagent.com/docs/developer-guide/contributing) | Настройка окружения, оформление кода и порядок отправки PR |
| [Справочник по CLI](https://hermesagent.com/docs/reference/cli-commands) | Все команды и флаги |
| [Переменные окружения](https://hermesagent.com/docs/reference/environment-variables) | Полный справочник переменных окружения |

---

## Переход с OpenClaw или другого агента

Если вы переходите с OpenClaw, Claude Code, Codex CLI или Cursor, Hermes может перенести настройки, записи из памяти и навыки. Из OpenClaw по вашему запросу можно также перенести ключи API.

**Во время настройки** команда `hermes setup` предложит импортировать данные и заранее отметит найденные установки (`~/.openclaw`, `~/.claude`, `~/.codex`, `~/.cursor`). Затем она установит официальный плагин `agent-importers` и перед импортом покажет, какие данные будут перенесены.

**В любое время после установки** можно выполнить следующие команды.

```bash
hermes plugins install agent-importers          # once per profile
hermes import-agent openclaw                    # interactive migration (full preset)
hermes import-agent openclaw --dry-run          # preview what would be migrated
hermes import-agent openclaw --migrate-secrets  # also bring allowlisted API keys
hermes import-agent claude-code                 # or codex / cursor
```

Из OpenClaw можно перенести следующие данные.

- **SOUL.md** — описание характера агента.
- **Память** — записи из MEMORY.md и USER.md.
- **Навыки** — созданные пользователем навыки помещаются в `~/.hermes/skills/openclaw-imports/`.
- **Список разрешённых команд** — шаблоны команд, не требующих подтверждения.
- **Настройки обмена сообщениями** — конфигурации платформ, список разрешённых пользователей и рабочий каталог.
- **Ключи API** — только разрешённые секреты (Telegram, OpenRouter, OpenAI, Anthropic, ElevenLabs) и только с флагом `--migrate-secrets`.
- **Аудиофайлы для синтеза речи** из рабочего каталога.
- **Инструкции для рабочего пространства** — файл AGENTS.md (с параметром `--workspace-target`).

Прежняя команда `hermes claw migrate` тоже работает. Подробнее см. в [руководстве по переходу с OpenClaw](https://hermesagent.com/docs/guides/migrate-from-openclaw) и [инструкции по импорту из других агентов](https://hermesagent.com/docs/user-guide/import-from-other-agents).

---

## Участие в разработке

Будем рады вашей помощи! В [руководстве для участников](https://hermesagent.com/docs/developer-guide/contributing) описаны настройка окружения, стиль кода и порядок отправки PR.

Начните с [руководства по работе с PM](apps/docs/content/en/reference/package-management.md#developer-workflow-developer-workflow).
В нём описаны активация окружения, повседневная работа, изменение зависимостей и выход из окружения.
В разделе [«Настройка среды разработки»](CONTRIBUTING.md#development-setup) описаны отдельное тестовое окружение и команды для проверки изменений.

---

## Сообщество

- 💬 [Discord](https://discord.gg/NousResearch)
- 📚 [Каталог навыков Skills Hub](https://agentskills.io)
- 🐛 [Сообщить о проблеме](https://github.com/NousResearch/hermes-agent/issues)
- 🔌 [computer-use-linux](https://github.com/avifenesh/computer-use-linux) — MCP-сервер для управления рабочим столом Linux из Hermes и других MCP-клиентов. Поддерживает деревья доступности AT-SPI, ввод в Wayland и X11, снимки экрана и выбор окна через композитный менеджер.
- 🔌 [HermesClaw](https://github.com/AaronWong1999/hermesclaw) — мост для WeChat от сообщества. Позволяет использовать Hermes Agent и OpenClaw с одной учётной записью WeChat.

---

## Лицензия

Условия лицензии MIT приведены в файле [LICENSE](LICENSE).

**Форки и сторонние учётные данные.** Для форков с открытым исходным кодом и сборок Hermes Agent, распространяемых третьими лицами, нужен собственный клиент Google Cloud OAuth. Использовать Client ID компании Nous Research нельзя. Функция Connect with Gemini станет доступна для клиента форка только после одобрения Google.

Разработано командой [Nous Research](https://nousresearch.com).
