<div lang="de" dir="ltr">

<p align="center">
  <a href="https://hermesagent.com/"><img src="assets/banner.png" alt="Hermes Agent" width="100%"></a>
</p>

<h1 align="center">Hermes Agent ☤</h1>

<p align="center">
  <strong>Der KI-Agent von <a href="https://nousresearch.com">Nous Research</a>, der mit jeder Aufgabe dazulernt</strong>
</p>

<p align="center">
  <a href="https://hermesagent.com/">hermesagent.com</a> ·
  <a href="https://hermesagent.com/docs/">Dokumentation</a> ·
  <a href="https://discord.gg/NousResearch">Discord</a> ·
  <a href="LICENSE">MIT</a>
</p>

<p align="center" dir="ltr">
  <a href="https://apps.apple.com/us/app/hermes-agent-by-nous-research/id6807440627"><img src="assets/app-store-badge.svg" height="40" alt="Hermes Agent für das iPhone im App Store laden"></a>&nbsp;
  <a href="https://play.google.com/store/apps/details?id=ai.nousresearch.hermes.mobile"><img src="assets/google-play-badge.png" width="134" height="40" alt="Hermes Agent für Android bei Google Play herunterladen"></a>
</p>

<p align="center" dir="ltr"><a href="README.md">English</a> · <a href="README.es.md">Español</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ur-pk.md">اردو</a> · <a href="README.ar.md" lang="ar" dir="rtl">العربية</a> · <strong lang="de">Deutsch</strong></p>

Hermes merkt sich deine Vorlieben, durchsucht frühere Unterhaltungen und macht aus den Abläufen komplexer Aufgaben wiederverwendbare Skills. Lass Hermes auf deinem Laptop oder einem Server laufen und setze das Gespräch auf deinem Handy fort.

<details>
<summary><strong>Was kann Hermes?</strong></summary>

Du entscheidest, welches Modell du verwendest: über [Nous Portal](https://portal.nousresearch.com), OpenRouter, OpenAI, einen eigenen Endpunkt oder [viele weitere Anbieter](https://hermesagent.com/docs/integrations/providers). Mit `hermes model` wechselst du das Modell, ohne den Code zu ändern oder dich an einen Anbieter zu binden.

<table>
<tr><td><strong>Interaktive Terminaloberfläche</strong></td><td>Die Textoberfläche (TUI) unterstützt mehrzeilige Eingaben, die Vervollständigung von Slash-Befehlen und einen Gesprächsverlauf. Du kannst laufende Aufgaben unterbrechen und neu ausrichten. Werkzeugausgaben siehst du, sobald sie eintreffen.</td></tr>
<tr><td><strong>Auf deinen gewohnten Plattformen</strong></td><td>Telegram, Discord, Slack, WhatsApp, Signal und die Kommandozeile laufen über denselben Gateway-Prozess. Hermes kann Sprachnachrichten transkribieren und Gespräche plattformübergreifend fortsetzen.</td></tr>
<tr><td><strong>Lernt aus erledigten Aufgaben</strong></td><td>Hermes pflegt sein Gedächtnis selbst und erhält regelmäßig Anstöße dazu. Nach komplexen Aufgaben erstellt es eigenständig Skills und verbessert sie bei der Nutzung. Per FTS5 durchsucht es frühere Sitzungen und lässt die Ergebnisse von einem Sprachmodell zusammenfassen. <a href="https://github.com/plastic-labs/honcho">Honcho</a> hilft, aus Dialogen ein Nutzermodell aufzubauen. Hermes unterstützt den offenen Standard <a href="https://agentskills.io">agentskills.io</a>.</td></tr>
<tr><td><strong>Geplante Automatisierungen</strong></td><td>Der integrierte Cron-Planer kann Ergebnisse an jede Plattform senden. Beschreibe tägliche Berichte, nächtliche Backups oder wöchentliche Prüfungen in natürlicher Sprache. Hermes führt sie ohne Aufsicht aus.</td></tr>
<tr><td><strong>Aufgaben delegieren und parallel erledigen</strong></td><td>Starte isolierte Subagenten für Aufgaben, die parallel laufen können. Wähle in der Desktop-App unter <span lang="en">Settings → Model → Subagents</span> den Anbieter, das Modell und die Grenzen aus. Übernimm die gesamte Konfiguration mit <span lang="en">Apply</span>. Mit Python-Skripten kannst du Werkzeuge per RPC aufrufen und mehrere Schritte in einem Durchgang ausführen, ohne das Kontextfenster des Modells mit Zwischenschritten zu füllen.</td></tr>
<tr><td><strong>Läuft auch außerhalb deines Laptops</strong></td><td>Sechs Ausführungsumgebungen sind eingebaut: lokal, Docker, SSH, Modal, Daytona und Vercel Sandbox. Weitere wie Singularity/Apptainer lassen sich per Plugin einbinden. Bei Daytona und Modal bleibt der Zustand auch ohne laufenden Server erhalten: Die Umgebung pausiert bei Inaktivität und startet bei Bedarf wieder. Zwischen Sitzungen fallen so fast keine Kosten an. Hermes läuft auf einem VPS für 5 US-Dollar ebenso wie auf einem GPU-Cluster.</td></tr>
<tr><td><strong>Für die Forschung</strong></td><td>Erzeuge Ablaufspuren im Batch und komprimiere sie, um die nächste Generation von Modellen mit Werkzeugaufrufen zu trainieren.</td></tr>
</table>

</details>

## Schnellinstallation

<table dir="ltr">
<tr>
  <td width="33%" align="center" valign="top">
    <a href="https://hermesagent.com/desktop#downloads"><img src="assets/install-desktop.svg" width="32" height="32" alt=""><br><strong>Hermes Desktop</strong></a>
    <p>Nutze die App unter macOS, Windows oder Linux.</p>
    <a href="https://hermesagent.com/desktop#downloads"><strong>Desktop-App herunterladen →</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <a href="#hermes-cli"><img src="assets/install-cli.svg" width="32" height="32" alt=""><br><strong>Hermes CLI</strong></a>
    <p>Arbeite im Terminal, führe Skripte aus oder verbinde dich per SSH.</p>
    <a href="#hermes-cli"><strong>CLI installieren →</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <a href="https://hermesagent.com/mobile#download"><img src="assets/install-mobile.svg" width="32" height="32" alt=""><br><strong>Hermes Mobile</strong></a>
    <p>Setze ein Gespräch auf dem iPhone oder auf Android fort.</p>
    <a href="https://hermesagent.com/mobile#download"><strong>App herunterladen →</strong></a>
  </td>
</tr>
</table>

### Hermes CLI

#### Linux, macOS, WSL2

```bash
curl -fsSL https://hermesagent.com/install.sh | bash
```

#### Windows (nativ, PowerShell)

> **Hinweis:** Hermes läuft unter Windows auch ohne WSL. Kommandozeile, Gateway, Terminaloberfläche und Werkzeuge funktionieren nativ. Wenn du lieber WSL2 nutzt, funktioniert dort der obige Befehl für Linux und macOS. Einen Fehler gefunden? [Melde ihn auf GitHub](https://github.com/NousResearch/hermes-agent/issues).

Führe in PowerShell folgenden Befehl aus:

```powershell
iex (irm https://hermesagent.com/install.ps1)
```

Bei der Installation aus dem Quellcode richtet der Paketmanager PM Python 3.14, Node.js, npm, pnpm, ripgrep, FFmpeg und die Python-Abhängigkeiten ein. Fehlt Git, legt das Installationsprogramm das verifizierte Archiv von Git for Windows im Werkzeugverzeichnis von Hermes ab. Ein vorhandenes System-Git bleibt unverändert. Informationen zum separaten MSIX-/App-Installer-Paket und dazu, wer dessen Updates verwaltet, findest du unter [Installationsmethoden](https://hermesagent.com/docs/getting-started/installation).

> **Android / Termux:** Für aarch64-Geräte gibt es ein signiertes APT-Repository. Der Kanal `stable` enthält Releases mit Versions-Tag, `canary` enthält Vorabversionen. Das Paket bringt Python, Node.js und die Terminaloberfläche mit. Nutze die [Termux-Anleitung](https://hermesagent.com/docs/getting-started/termux) statt des Installationsskripts für Desktop und Server.
>
> **Windows:** Der PowerShell-Befehl oben installiert alles, was du für den nativen Betrieb brauchst. Wenn du lieber WSL2 nutzt, verwende den Linux-Befehl. Die native Installation liegt unter `%LOCALAPPDATA%\hermes`, die WSL2-Installation wie unter Linux unter `~/.hermes`.

Nach der Installation in Bash oder Zsh:

```bash
source ~/.bashrc    # Shell-Konfiguration neu laden (oder: source ~/.zshrc)
hermes              # Gespräch starten
```

### Fehlerbehebung

#### Windows Defender oder ein anderes Antivirenprogramm meldet `uv.exe` als Schadsoftware

Wenn dein Antivirenprogramm (Windows Defender, Bitdefender usw.) die mit Hermes ausgelieferte Datei `uv.exe` aus dem Ordner `bin` (`%LOCALAPPDATA%\hermes\bin\uv.exe`) unter Quarantäne stellt, ist das ein Fehlalarm. `uv` ist ein in Rust geschriebener Python-Paketmanager von Astral, mit dem Hermes seine Python-Umgebung verwaltet. Auf maschinellem Lernen basierende Virenscanner schlagen bei unsignierten Rust-Programmen, die Pakete herunterladen und installieren, mitunter fälschlich Alarm.

**So prüfst du, ob deine Kopie echt ist:**

```powershell
# GitHub CLI bei Bedarf installieren
winget install --id GitHub.cli

# Bei GitHub anmelden
gh auth login

# Kopie überprüfen
$uv = "$env:LOCALAPPDATA\hermes\bin\uv.exe"
$ver = (& $uv --version).Split(' ')[1]
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$zip = "$env:TEMP\uv.zip"
Invoke-WebRequest "https://github.com/astral-sh/uv/releases/download/$ver/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip -UseBasicParsing
gh attestation verify $zip --repo astral-sh/uv
Expand-Archive $zip "$env:TEMP\uv_x" -Force
(Get-FileHash "$env:TEMP\uv_x\uv.exe").Hash -eq (Get-FileHash $uv).Hash
```

Wenn die Herkunftsprüfung „Verification succeeded“ meldet und die letzte Zeile `True` ausgibt, stimmt deine Kopie mit der veröffentlichten Datei überein.

**Wenn du nach der Prüfung eine Ausnahme für Hermes einrichten möchtest:**
- **Windows Defender:** Öffne PowerShell als Administrator und führe `Add-MpPreference -ExclusionPath "$env:LOCALAPPDATA\hermes\bin"` aus.
- **Bitdefender:** Füge in der Bitdefender-Konsole unter <span lang="en">Protection → Antivirus → Settings → Manage Exceptions</span> eine Ausnahme hinzu.
- Verwende den **Ordner** als Ausnahme, nicht den Datei-Hash. Hermes aktualisiert `uv`, und der Hash ändert sich mit jeder Version.

Hintergrund dazu findest du in den Meldungen bei Astral: [astral-sh/uv#13553](https://github.com/astral-sh/uv/issues/13553), [astral-sh/uv#15011](https://github.com/astral-sh/uv/issues/15011) und [astral-sh/uv#10079](https://github.com/astral-sh/uv/issues/10079).

---

## Erste Schritte

```bash
hermes              # Interaktive Kommandozeile: ein Gespräch starten
hermes model        # Anbieter und Sprachmodell auswählen
hermes tools        # Festlegen, welche Werkzeuge aktiv sind
hermes config set   # Einzelne Einstellungen ändern
hermes config get   # Einzelne Einstellungen anzeigen
hermes gateway      # Messaging-Gateway starten (Telegram, Discord usw.)
hermes setup        # Einrichtungsassistent für die gesamte Konfiguration
hermes update       # Auf die neueste Version aktualisieren
hermes doctor       # Probleme diagnostizieren
```

📖 **[Zur vollständigen Dokumentation →](https://hermesagent.com/docs/)**

---

## Ein Abo statt vieler API-Schlüssel: Nous Portal

Hermes funktioniert weiterhin mit dem Anbieter deiner Wahl. Wenn du für das Modell, die Websuche, die Bilderzeugung, die Sprachausgabe und den Cloud-Browser nicht fünf verschiedene API-Schlüssel verwalten willst, kannst du all diese Dienste mit einem einzigen Abo bei **[Nous Portal](https://portal.nousresearch.com)** nutzen:

- **Mehr als 300 Modelle:** Wähle eines davon mit `/model <name>` aus.
- **Tool Gateway:** Websuche, Bilderzeugung (FAL), Text-zu-Sprache (OpenAI) und Cloud-Browser (Browser Use) laufen über dein Abo. Zusätzliche Konten brauchst du nicht.

Führe nach der Installation diesen Befehl aus:

```bash
hermes setup --portal
```

Der Befehl meldet dich per OAuth an, stellt Nous als Anbieter ein und aktiviert das Tool Gateway. Mit `hermes portal info` siehst du jederzeit, welche Dienste verbunden sind. Mehr dazu steht in der [Dokumentation zum Tool Gateway](https://hermesagent.com/docs/user-guide/features/tool-gateway).

Du kannst für einzelne Werkzeuge weiterhin eigene Schlüssel verwenden. Ob ein Dienst über das Gateway läuft, entscheidest du für jeden Dienst separat.

---

## Kurzreferenz: Kommandozeile und Messaging

Starte mit `hermes` die Terminaloberfläche oder nutze das Gateway, um über Telegram, Discord, Slack, WhatsApp, Signal oder E-Mail mit Hermes zu sprechen. Sobald ein Gespräch läuft, sind viele Slash-Befehle in beiden Oberflächen gleich.

| Aktion | Kommandozeile | Messaging-Plattformen |
| --- | --- | --- |
| Gespräch beginnen | `hermes` | `hermes gateway setup` und `hermes gateway start` ausführen, dann dem Bot schreiben |
| Neues Gespräch starten | `/new` oder `/reset` | `/new` oder `/reset` |
| Modell wechseln | `/model [provider:model]` | `/model [provider:model]` |
| Persönlichkeit auswählen | `/personality [name]` | `/personality [name]` |
| Letzten Gesprächsschritt wiederholen oder rückgängig machen | `/retry`, `/undo` | `/retry`, `/undo` |
| Kontext komprimieren oder Nutzung prüfen | `/compress`, `/usage`, `/insights [--days N]` | `/compress`, `/usage`, `/insights [days]` |
| Skills ansehen | `/skills` oder `/<skill-name>` | `/<skill-name>` |
| Laufende Arbeit unterbrechen | `Ctrl+C` oder eine neue Nachricht senden | `/stop` oder eine neue Nachricht senden |
| Plattformstatus und Einstellungen | `/platforms` | `/status`, `/sethome` |

Die vollständigen Befehlslisten findest du in den Anleitungen zur [Kommandozeile](https://hermesagent.com/docs/user-guide/cli) und zum [Messaging-Gateway](https://hermesagent.com/docs/user-guide/messaging).

---

## Dokumentation

Die vollständige Dokumentation findest du unter **[hermesagent.com/docs](https://hermesagent.com/docs/)**:

| Abschnitt | Inhalt |
| --- | --- |
| [Schnellstart](https://hermesagent.com/docs/getting-started/quickstart) | In zwei Minuten von der Installation zum ersten Gespräch |
| [Kommandozeile](https://hermesagent.com/docs/user-guide/cli) | Befehle, Tastenkürzel, Persönlichkeiten und Sitzungen |
| [Konfiguration](https://hermesagent.com/docs/user-guide/configuration) | Konfigurationsdatei, Anbieter, Modelle und alle Optionen |
| [Messaging-Gateway](https://hermesagent.com/docs/user-guide/messaging) | Telegram, Discord, Slack, WhatsApp, Signal und Home Assistant |
| [Sicherheit](https://hermesagent.com/docs/user-guide/security) | Befehlsfreigaben, Kopplung für Direktnachrichten und Container-Isolierung |
| [Werkzeuge und Werkzeugsammlungen](https://hermesagent.com/docs/user-guide/features/tools) | Über 40 Werkzeuge, ihre Zusammenstellung und Ausführungsumgebungen fürs Terminal |
| [Skills](https://hermesagent.com/docs/user-guide/features/skills) | Gespeicherte Arbeitsabläufe, Skills Hub und eigene Skills |
| [Gedächtnis](https://hermesagent.com/docs/user-guide/features/memory) | Dauerhaftes Gedächtnis, Nutzerprofile und Empfehlungen |
| [MCP-Integration](https://hermesagent.com/docs/user-guide/features/mcp) | Funktionsumfang durch MCP-Server erweitern |
| [Cron-Zeitplanung](https://hermesagent.com/docs/user-guide/features/cron) | Geplante Aufgaben mit Ausgabe auf den angebundenen Plattformen |
| [Kontextdateien](https://hermesagent.com/docs/user-guide/features/context-files) | Projekthinweise, die in jedes Gespräch einfließen |
| [Architektur](https://hermesagent.com/docs/developer-guide/architecture) | Projektstruktur, Agentenschleife und zentrale Klassen |
| [Mitwirken](https://hermesagent.com/docs/developer-guide/contributing) | Entwicklungsumgebung, Pull Requests und Code-Stil |
| [CLI-Referenz](https://hermesagent.com/docs/reference/cli-commands) | Alle Befehle und Optionen |
| [Umgebungsvariablen](https://hermesagent.com/docs/reference/environment-variables) | Vollständige Referenz der Umgebungsvariablen |

---

## Von OpenClaw oder einem anderen Agenten wechseln

Wenn du bisher OpenClaw, Claude Code, Codex CLI oder Cursor genutzt hast, kann Hermes deine Einstellungen, Erinnerungen und Skills übernehmen. Bei OpenClaw kannst du auf Wunsch auch API-Schlüssel importieren.

**Während der Einrichtung:** `hermes setup` fragt, ob du von einem anderen Agenten importieren möchtest, und wählt gefundene Installationen vorab aus (`~/.openclaw`, `~/.claude`, `~/.codex`, `~/.cursor`). Hermes installiert das offizielle Plugin `agent-importers` und zeigt dir vor dem Import eine Vorschau.

**Jederzeit nach der Installation:**

```bash
hermes plugins install agent-importers          # einmal pro Profil
hermes import-agent openclaw                    # interaktive Migration (vollständige Voreinstellung)
hermes import-agent openclaw --dry-run          # Vorschau der Änderungen
hermes import-agent openclaw --migrate-secrets  # freigegebene API-Schlüssel ebenfalls übernehmen
hermes import-agent claude-code                 # alternativ: codex oder cursor
```

Das übernimmt Hermes aus OpenClaw:

- **SOUL.md**: Datei mit der Agentenpersönlichkeit.
- **Erinnerungen**: Einträge aus `MEMORY.md` und `USER.md`.
- **Skills**: Selbst erstellte Skills werden nach `~/.hermes/skills/openclaw-imports/` übernommen.
- **Freigegebene Befehle**: Muster für Befehlsfreigaben.
- **Messaging-Einstellungen**: Plattformkonfigurationen, zugelassene Nutzer und Arbeitsverzeichnis.
- **API-Schlüssel**: Zum Import freigegebene Schlüssel für Telegram, OpenRouter, OpenAI, Anthropic und ElevenLabs, nur mit `--migrate-secrets`.
- **Dateien für die Sprachausgabe**: Audiodateien aus dem Arbeitsbereich.
- **Anweisungen für den Arbeitsbereich**: `AGENTS.md` (mit `--workspace-target`).

Auch der frühere Befehl `hermes claw migrate` funktioniert weiterhin. Mehr dazu steht in der [Anleitung zum Wechsel von OpenClaw](https://hermesagent.com/docs/guides/migrate-from-openclaw) und in der [Anleitung zum Import aus anderen Agenten](https://hermesagent.com/docs/user-guide/import-from-other-agents).

---

## Mitwirken

Beiträge sind willkommen. Die [Anleitung für Mitwirkende](https://hermesagent.com/docs/developer-guide/contributing) erklärt die Entwicklungsumgebung, den Code-Stil und den Ablauf für Pull Requests.

Beginne mit dem [Entwicklungsablauf mit PM](apps/docs/content/en/reference/package-management.md#developer-workflow). Dort erfährst du, wie du die Umgebung aktivierst, im Alltag nutzt, Abhängigkeiten änderst und die Umgebung wieder verlässt. Unter [Entwicklungsumgebung einrichten](CONTRIBUTING.md#development-setup) stehen die Schritte für die separate Testumgebung und die Prüfkommandos.

---

## Community

- 💬 [Discord](https://discord.gg/NousResearch)
- 📚 [Skills Hub](https://agentskills.io)
- 🐛 [Fehlermeldungen](https://github.com/NousResearch/hermes-agent/issues)
- 🔌 [computer-use-linux](https://github.com/avifenesh/computer-use-linux): MCP-Server zur Steuerung des Linux-Desktops aus Hermes und anderen MCP-Hosts. Er unterstützt AT-SPI-Barrierefreiheitsbäume, Eingaben unter Wayland und X11, Screenshots sowie die gezielte Auswahl von Fenstern über den Compositor.
- 🔌 [HermesClaw](https://github.com/AaronWong1999/hermesclaw): Eine von der Community entwickelte WeChat-Bridge, mit der Hermes Agent und OpenClaw dasselbe WeChat-Konto nutzen können.

---

## Lizenz

MIT. Siehe die Datei [LICENSE](LICENSE).

**Forks und Zugangsdaten von Drittanbietern:** Open-Source-Forks und Weiterverteilungen von Hermes Agent benötigen einen eigenen OAuth-Client in Google Cloud und dürfen die Client-ID von Nous Research nicht wiederverwenden. Der eigene Client eines Forks erhält nur dann Zugriff auf „Connect with Gemini“, wenn Google ihn dafür freigibt.

Entwickelt von [Nous Research](https://nousresearch.com).

</div>
