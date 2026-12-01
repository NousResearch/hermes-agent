<#
.SYNOPSIS
  Migra o Hermes/TARS para fora do OneDrive, concentrando build e dados do agente em D:\TARS.
  As demais aplicações Docker ficam no disco do Docker Desktop, numa pasta comum (D:\Docker), separada.
    D:\TARS\hermes-agent   repositório (código, Dockerfile, compose; origem do docker build)
    D:\TARS\wsl            disco da distro WSL "tars", exclusiva do agente, com /srv/tars:
                             hermes/ (SOUL.md, memórias, config, bancos, cron, skills, logs)
                             config/ (compose.env, mcp-brasil.env, searxng/settings.yml)
                             ollama/ (modelos)  mcp-brasil/ (datasets)  searxng/ (cache)  tor/
    D:\TARS\backups        backups visíveis no Windows

.DESCRIPTION
  Por que uma distro WSL: os bancos SQLite do Hermes em WAL não são seguros numa pasta do Windows
  montada no container (9p/virtiofs) e essas pastas não aceitam chown; os logs atuais mostram os dois
  problemas. Na distro os dados ficam em ext4, no mesmo kernel do Docker, e o disco dela é um arquivo
  em D:\TARS\wsl, sem misturar com o disco do Docker Desktop nem com outras aplicações.

  Nada é apagado na migração. O repositório antigo no OneDrive continua intacto (rollback).
  Depois de alguns dias funcionando, rode com -Cleanup para remover as cópias antigas (pede confirmação).

  Etapas (cada uma pede confirmação, a menos que use -Yes):
    0. Pré-checagens
    1. Cria a distro "tars" em D:\TARS\wsl e pede para ligar a integração WSL dela no Docker Desktop
    2. Para os containers
    3. Backup: .hermes-docker, git bundle, patch e arquivos não rastreados em D:\TARS\backups
    4. Copia o repositório para D:\TARS\hermes-agent (com .git e mudanças locais)
    5. Monta /srv/tars na distro: estado, config, datasets, modelos do Ollama e Tor; ajusta donos
    6. Faz a nova build e sobe os containers a partir do novo repositório e verifica Ollama, MCP Brasil, busca, memória e Telegram
    7. (Opcional) tarefa agendada para subir o TARS no logon

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\scripts\migrar-tars-ssd.ps1 -DryRun
  powershell -ExecutionPolicy Bypass -File .\scripts\migrar-tars-ssd.ps1
  powershell -ExecutionPolicy Bypass -File D:\TARS\hermes-agent\scripts\migrar-tars-ssd.ps1 -Cleanup
#>
[CmdletBinding()]
param(
    [string]$OldRepo     = "$env:USERPROFILE\OneDrive\Documents\GitHub\hermes-agent",
    [string]$NewRepo     = 'D:\TARS\hermes-agent',
    [string]$TarsRoot    = 'D:\TARS',
    [string]$Distro      = 'tars',
    [string]$ComposeFile = 'docker-compose.windows.yml',
    [string]$ProjectName = 'hermes-agent',
    [string]$BaseImage   = 'debian:trixie-slim',
    [switch]$Cleanup,
    [switch]$Yes,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
# Continue: com Stop, o PowerShell 5.1 transforma stderr de comandos nativos em exceção.
# Erros são tratados pelos códigos de saída (Invoke-Native / Fail).
$ErrorActionPreference = 'Continue'

$Stamp       = Get-Date -Format 'yyyyMMdd-HHmmss'
$OldData     = Join-Path $OldRepo '.hermes-docker'
$WslDir      = Join-Path $TarsRoot 'wsl'
$BackupRoot  = Join-Path $TarsRoot 'backups'
$BackupDir   = Join-Path $BackupRoot "migracao-$Stamp"
$LogFile     = Join-Path $BackupRoot "migracao-$Stamp.log"
$HelperImage = 'hermes-agent:fork'
$Srv         = '/srv/tars'

function Write-Step([string]$m)  { Write-Host ''; Write-Host "==> $m" -ForegroundColor Cyan }
function Write-Ok([string]$m)    { Write-Host "    OK  $m" -ForegroundColor Green }
function Write-Warn2([string]$m) { Write-Host "    !!  $m" -ForegroundColor Yellow }
function Fail([string]$m)        { Write-Host "    XX  $m" -ForegroundColor Red; throw $m }

function Confirm-Step([string]$q) {
    if ($Yes -or $DryRun) { return }
    $a = Read-Host "$q [s/N]"
    if ($a -notmatch '^(s|sim|y|yes)$') { Fail 'Interrompido pelo usuário. Nada foi apagado.' }
}

function Invoke-Native {
    param([Parameter(Mandatory)][string]$Exe, [string[]]$ArgList, [switch]$AllowFail, [switch]$Always)
    $shown = "$Exe " + ($ArgList -join ' ')
    if ($DryRun -and -not $Always) { Write-Host "    [dry-run] $shown" -ForegroundColor DarkGray; return 0 }
    Write-Host "    > $shown" -ForegroundColor DarkGray
    & $Exe @ArgList | Out-Host
    $code = $LASTEXITCODE
    if (-not $AllowFail -and $code -ne 0) { Fail "Falhou ($code): $shown" }
    return $code
}

function Invoke-Robocopy([string]$src, [string]$dst, [string[]]$extra) {
    $rc = @($src, $dst, '/E', '/COPY:DAT', '/DCOPY:DAT', '/R:2', '/W:2', '/MT:16', '/NP', '/NFL', '/NDL', "/LOG+:$LogFile", '/TEE') + $extra
    if ($DryRun) { $rc += '/L' }
    Write-Host "    > robocopy $($rc -join ' ')" -ForegroundColor DarkGray
    & robocopy @rc | Out-Null
    if ($LASTEXITCODE -ge 8) { Fail "robocopy falhou ($LASTEXITCODE): $src -> $dst. Veja $LogFile" }
    Write-Ok "copiado $src -> $dst"
}

function Get-DistroList { return @((& wsl.exe -l -q) | ForEach-Object { ($_ -replace "`0", '').Trim() } | Where-Object { $_ }) }

# Roda um comando dentro da distro tars como root. -e executa sem shell, então os argumentos
# chegam intactos (com '--' o wsl repassaria a linha para o sh, que reinterpretaria aspas e $()).
function Invoke-Tars([string[]]$cmd, [switch]$AllowFail, [switch]$Always) {
    return Invoke-Native -Exe 'wsl.exe' -ArgList (@('-d', $Distro, '-u', 'root', '-e') + $cmd) -AllowFail:$AllowFail -Always:$Always
}

function ConvertTo-WslPath([string]$winPath) {
    return ((& wsl.exe -d $Distro -e wslpath -a ($winPath -replace '\\', '/')) | Out-String).Trim()
}

# Grava um script sh com fim de linha LF e sem BOM, para rodar na distro.
function Write-LinuxScript([string]$path, [string]$text) {
    [IO.File]::WriteAllText($path, ($text -replace "`r`n", "`n"), (New-Object Text.UTF8Encoding($false)))
}

function Get-Prop($obj, [string]$name) {
    if ($null -ne $obj -and $obj.PSObject.Properties[$name]) { return $obj.$name }
    return $null
}

function Test-DockerVolume([string]$name) {
    return @(& docker volume ls -q --filter "name=^$name$") -contains $name
}

# ================================================================ Limpeza (depois de verificado)
if ($Cleanup) {
    Write-Step 'Limpeza das cópias antigas (rode só depois de alguns dias com o TARS funcionando)'
    $vols = @("${ProjectName}_ollama-models", "${ProjectName}_tor-data", "${ProjectName}_hermes-data",
              "${ProjectName}_mcp-brasil-datasets", "${ProjectName}_searxng-cache") | Where-Object { Test-DockerVolume $_ }
    Write-Host "    Volumes antigos do Docker: $(if ($vols) { $vols -join ', ' } else { 'nenhum' })"
    Write-Host "    Repositório antigo (com .hermes-docker): $OldRepo $(if (Test-Path $OldRepo) { '' } else { '(já removido)' })"
    Write-Host "    Mantidos: $NewRepo, distro '$Distro' ($WslDir) e $BackupRoot"
    $a = Read-Host "Digite APAGAR para remover os itens acima"
    if ($a -ne 'APAGAR') { Fail 'Limpeza cancelada.' }
    foreach ($v in $vols) { Invoke-Native -Exe 'docker' -ArgList @('volume', 'rm', $v) -AllowFail | Out-Null }
    if (Test-Path $OldRepo) {
        if ($DryRun) { Write-Host "    [dry-run] Remove-Item $OldRepo" }
        else { Remove-Item -LiteralPath $OldRepo -Recurse -Force; Write-Ok "removido $OldRepo (fica na lixeira do OneDrive por 30 dias)" }
    }
    Write-Ok 'Limpeza concluída. Todos os arquivos do agente estão em /srv/tars (D:\TARS\wsl).'
    return
}

# ================================================================ 0. Pré-checagens
Write-Step '0. Pré-checagens'
if (-not (Test-Path $OldRepo)) { Fail "Repositório antigo não encontrado: $OldRepo" }
if (-not (Test-Path $OldData)) { Fail "Pasta de runtime não encontrada: $OldData" }
if (Test-Path (Join-Path $NewRepo '.git')) { Fail "$NewRepo já tem um repositório. Renomeie ou escolha outro -NewRepo." }
if ($NewRepo -match 'OneDrive' -or $TarsRoot -match 'OneDrive') { Fail 'O destino não pode ficar dentro do OneDrive.' }
$qNew = (Split-Path $NewRepo -Qualifier).TrimEnd(':'); $qTars = (Split-Path $TarsRoot -Qualifier).TrimEnd(':')
foreach ($l in @($qNew, $qTars)) { if (-not (Test-Path "${l}:\")) { Fail "Unidade ${l}: não existe." } }
foreach ($l in @($qNew, $qTars) | Select-Object -Unique) {
    try {
        $disk = Get-Partition -DriveLetter $l -ErrorAction Stop | Get-Disk -ErrorAction Stop
        $pd = Get-PhysicalDisk | Where-Object { $_.DeviceId -eq [string]$disk.Number } | Select-Object -First 1
        Write-Ok "${l}: = $($disk.FriendlyName) ($(Get-Prop $pd 'MediaType'), $(Get-Prop $pd 'BusType'))"
        if ((Get-Prop $pd 'MediaType') -eq 'HDD') { Write-Warn2 "${l}: parece ser HDD, não SSD." }
    } catch { Write-Warn2 "Não identifiquei o tipo de disco de ${l}: ($_)" }
}

$dataBytes = (Get-ChildItem $OldData -Recurse -Force -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
$freeNew = (Get-PSDrive $qNew).Free; $freeTars = (Get-PSDrive $qTars).Free
Write-Ok ('runtime atual {0:N1} GB (+ modelos do Ollama no Docker); livre: {1}: {2:N1} GB, {3}: {4:N1} GB' -f ($dataBytes/1GB), $qNew, ($freeNew/1GB), $qTars, ($freeTars/1GB))
if ($freeNew -lt 10GB) { Fail "Menos de 10 GB livres em ${qNew}:." }
# backup do runtime + cópia na distro + modelos do Ollama (~5-10 GB) + folga
if ($freeTars -lt ($dataBytes * 2 + 20GB)) { Fail "Pouco espaço livre em ${qTars}:." }

if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) { Fail 'WSL não está instalado.' }
& docker info --format '{{.ServerVersion}}' | Out-Null
if ($LASTEXITCODE -ne 0) { Fail 'Docker Desktop não está rodando.' }
& docker image inspect $HelperImage --format '{{.Id}}' | Out-Null
if ($LASTEXITCODE -ne 0) { Fail "Imagem $HelperImage não encontrada. Faça o build antes (docker compose build gateway)." }
Write-Ok 'WSL, Docker Desktop e imagem do Hermes presentes'

$composeText = Get-Content (Join-Path $OldRepo $ComposeFile) -Raw
if ($composeText -notmatch 'TARS_TOR_DATA:\?') { Fail "$ComposeFile ainda não é a versão da distro tars (sem TARS_TOR_DATA)." }
foreach ($f in @('scripts\tars.ps1', 'docker\tars-paths.env.example')) {
    if (-not (Test-Path (Join-Path $OldRepo $f))) { Fail "Falta $f no repositório." }
}
Write-Ok "$ComposeFile e scripts\tars.ps1 prontos"

$distroExists = (Get-DistroList) -contains $Distro
if ($distroExists) {
    $existing = (& wsl.exe -d $Distro -u root -e find "$Srv/hermes" -mindepth 1 -maxdepth 1 -print -quit 2>$null) | Out-String
    if ($existing.Trim()) { Fail "A distro '$Distro' já tem dados em $Srv/hermes. Não vou sobrescrever." }
    Write-Ok "distro '$Distro' já existe e está vazia; será reutilizada"
}

$oldStatus = @(& git -C $OldRepo status --porcelain=v1)
Write-Ok "branch $((& git -C $OldRepo branch --show-current)); $($oldStatus.Count) arquivos alterados/não rastreados (serão preservados)"
Write-Warn2 'Pasta comum das demais aplicações Docker: mova o disco do Docker Desktop para D:\Docker em'
Write-Warn2 '  Settings > Resources > Advanced > Disk image location (Apply & restart). Imagens e containers de todos os apps'
Write-Warn2 '  ficam lá; os dados do TARS ficam em D:\TARS\wsl. Pode ser feito antes ou depois da migração.'
Write-Warn2 'Pause a sincronização do OneDrive durante a migração (ícone do OneDrive > Pausar > 2 horas).'
Confirm-Step 'Iniciar a migração?'
if (-not $DryRun) { New-Item -ItemType Directory -Force -Path $BackupDir, $WslDir | Out-Null }

# ================================================================ 1. Distro tars
Write-Step "1. Distro WSL '$Distro' em $WslDir"
if (-not $distroExists) {
    $rootfs = Join-Path $env:TEMP "tars-rootfs-$Stamp.tar"
    Invoke-Native -Exe 'docker' -ArgList @('pull', $BaseImage) | Out-Null
    Invoke-Native -Exe 'docker' -ArgList @('create', '--name', "tars-rootfs-$Stamp", $BaseImage, 'true') | Out-Null
    Invoke-Native -Exe 'docker' -ArgList @('export', '-o', $rootfs, "tars-rootfs-$Stamp") | Out-Null
    Invoke-Native -Exe 'docker' -ArgList @('rm', "tars-rootfs-$Stamp") | Out-Null
    Invoke-Native -Exe 'wsl.exe' -ArgList @('--import', $Distro, $WslDir, $rootfs, '--version', '2') | Out-Null
    if (-not $DryRun) { Remove-Item -LiteralPath $rootfs -Force }   # arquivo temporário criado acima
    Write-Ok "distro criada; disco: $WslDir\ext4.vhdx"
}
# A imagem slim não traz certificados de CA; sem eles o docker CLI da distro não obtém tokens dos
# registries durante o build (x509: certificate signed by unknown authority).
Invoke-Tars @('sh', '-c', 'test -s /etc/ssl/certs/ca-certificates.crt || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ca-certificates)') | Out-Null
Write-Ok "certificados de CA presentes na distro '$Distro'"
Write-Warn2 "Ligue a integração do Docker na distro: Docker Desktop > Settings > Resources > WSL integration > '$Distro' > Apply & restart."
if (-not $DryRun) {
    do {
        Confirm-Step "Integração ligada para '$Distro'?"
        & wsl.exe -d $Distro -e docker version --format '{{.Server.Version}}' | Out-Null
        $ok = ($LASTEXITCODE -eq 0)
        if (-not $ok) { Write-Warn2 "O docker ainda não responde dentro de '$Distro'. Confira a integração e tente de novo." }
    } while (-not $ok)
}
Write-Ok "docker disponível dentro de '$Distro'"

# ================================================================ 2. Parar containers
Write-Step '2. Parando os containers (layout antigo)'
Invoke-Native -Exe 'docker' -ArgList @('compose', '-p', $ProjectName, '--project-directory', $OldRepo,
    '-f', (Join-Path $OldRepo $ComposeFile), 'down') | Out-Null
Write-Ok 'containers parados (volumes antigos mantidos para rollback)'

# ================================================================ 3. Backup
Write-Step "3. Backup em $BackupDir"
Invoke-Robocopy $OldData (Join-Path $BackupDir 'hermes-docker') @('/XF', 'gateway.sock')
if (-not $DryRun) {
    & git -C $OldRepo bundle create (Join-Path $BackupDir 'hermes-agent.bundle') --all
    if ($LASTEXITCODE -ne 0) { Fail 'git bundle falhou' }
    & git -C $OldRepo diff HEAD --binary "--output=$(Join-Path $BackupDir 'mudancas-nao-commitadas.patch')"
    $oldStatus | Set-Content -Path (Join-Path $BackupDir 'git-status.txt')
    foreach ($f in @(& git -C $OldRepo ls-files --others --exclude-standard)) {
        $dst = Join-Path (Join-Path $BackupDir 'nao-rastreados') $f
        New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
        Copy-Item -LiteralPath (Join-Path $OldRepo $f) -Destination $dst -Force
    }
}
Write-Ok 'runtime, git bundle, patch e arquivos não rastreados salvos'

# ================================================================ 4. Repositório
Write-Step "4. Copiando o repositório para $NewRepo"
# Sem o runtime antigo e sem o .env do layout antigo: no novo repo o compose só roda via scripts\tars.ps1.
Invoke-Robocopy $OldRepo $NewRepo @('/XD', $OldData, (Join-Path $OldRepo '.pytest-cache'), (Join-Path $OldRepo '.pytest_cache'),
    '/XF', (Join-Path $OldRepo '.env'), 'gateway.sock')
if (-not $DryRun) {
    $newStatus = @(& git -C $NewRepo status --porcelain=v1)
    if (($oldStatus -join "`n") -eq ($newStatus -join "`n")) { Write-Ok 'git status idêntico ao antigo (mudanças locais preservadas)' }
    else { Write-Warn2 "git status do novo repo difere do antigo (pode ser só fim de linha):`n$($newStatus -join "`n")" }
}

# ================================================================ 5. /srv/tars
Write-Step "5. Montando $Srv na distro"
$prep = @'
#!/bin/sh
# Prepara /srv/tars a partir do backup do .hermes-docker. Gerado por migrar-tars-ssd.ps1.
set -eu
SRC="$1"
SRV=/srv/tars
mkdir -p "$SRV/hermes" "$SRV/config/searxng" "$SRV/ollama" "$SRV/mcp-brasil" "$SRV/searxng" "$SRV/tor"

# Estado do Hermes: tudo menos o que vira config, datasets (pasta própria) e arquivos de processo.
cd "$SRC"
tar -cf - --exclude=./mcp-brasil-datasets --exclude=./searxng --exclude=./mcp-brasil.env \
    --exclude=./gateway.sock --exclude=./gateway.pid . | tar -xf - -C "$SRV/hermes"

[ -d "$SRC/mcp-brasil-datasets" ] && cp -a "$SRC/mcp-brasil-datasets/." "$SRV/mcp-brasil/"
cp "$SRC/mcp-brasil.env" "$SRV/config/mcp-brasil.env"
cp "$SRC/searxng/settings.yml" "$SRV/config/searxng/settings.yml"

cat > "$SRV/config/compose.env" <<EOF
# Caminhos do runtime do TARS (veja docker/tars-paths.env.example). Usado por scripts/tars.ps1.
TARS_DATA=$SRV/hermes
TARS_CONFIG_DIR=$SRV/config
TARS_OLLAMA_MODELS=$SRV/ollama
TARS_MCP_DATASETS=$SRV/mcp-brasil
TARS_SEARXNG_CACHE=$SRV/searxng
TARS_TOR_DATA=$SRV/tor
EOF

# Donos: hermes (10000) no estado, mcp-brasil (10001) nos datasets. Os .env de config (chaves) só
# para root, que é quem roda o compose; o settings.yml fica legível para o SearXNG.
chown -R 10000:10000 "$SRV/hermes"
# Vindo do Windows tudo chega 777; o Hermes recusa iniciar o CLI com HERMES_HOME gravável por outros.
chmod -R go-w "$SRV/hermes"
chown -R 10001:10001 "$SRV/mcp-brasil"
chmod 755 "$SRV/config" "$SRV/config/searxng"
chmod 600 "$SRV/config/mcp-brasil.env" "$SRV/config/compose.env"
chmod 644 "$SRV/config/searxng/settings.yml"
chmod 1777 "$SRV/searxng"
du -sh "$SRV"/* 2>/dev/null || true
'@
$prepPath = Join-Path $BackupDir 'preparar-srv-tars.sh'
if (-not $DryRun) {
    Write-LinuxScript $prepPath $prep
    $wslPrep = ConvertTo-WslPath $prepPath
    $wslSrc  = ConvertTo-WslPath (Join-Path $BackupDir 'hermes-docker')
    Invoke-Tars @('sh', $wslPrep, $wslSrc) | Out-Null
    Write-Ok "estado, config e datasets em $Srv"
} else { Write-Host "    [dry-run] geraria e rodaria $prepPath" -ForegroundColor DarkGray }

# Modelos do Ollama e estado do Tor: dos volumes antigos para /srv/tars (os volumes ficam até o -Cleanup).
foreach ($pair in @(@("${ProjectName}_ollama-models", "$Srv/ollama"), @("${ProjectName}_tor-data", "$Srv/tor"))) {
    $vol = $pair[0]; $dst = $pair[1]
    if ($DryRun) { Write-Host "    [dry-run] copiaria $vol -> $dst" -ForegroundColor DarkGray; continue }
    if (Test-DockerVolume $vol) {
        Invoke-Tars @('docker', 'run', '--rm', '--user', '0:0', '--entrypoint', '/bin/sh',
            '-v', "${vol}:/src:ro", '-v', "${dst}:/dst", $HelperImage, '-c', 'cp -a /src/. /dst/ && du -sh /dst') | Out-Null
        Write-Ok "$vol copiado para $dst"
    } else { Write-Warn2 "volume $vol não existe; $dst começa vazio" }
}
# Dono/modo do diretório do Tor: ajustados pelo entrypoint da imagem tars-tor a cada início.

# ================================================================ 6. Subir e verificar
Write-Step "6. Nova build e subida do TARS a partir de $NewRepo"
$tars = Join-Path $NewRepo 'scripts\tars.ps1'
$startUtc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-dd HH:mm:ss')
if ($DryRun) { Write-Host "    [dry-run] $tars build --pull ; $tars up -d" -ForegroundColor DarkGray; return }
# Build do gateway/dashboard (hermes-agent:fork) e do mcp-brasil a partir do novo diretório, com imagens base atualizadas.
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $tars build --pull
if ($LASTEXITCODE -ne 0) { Fail "A build falhou. Os dados já estão em $Srv; corrija e rode: $tars build ; $tars up -d" }
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $tars up -d
if ($LASTEXITCODE -ne 0) { Fail "Falha ao subir. Rollback: docker compose -p $ProjectName --project-directory `"$OldRepo`" -f `"$OldRepo\$ComposeFile`" up -d" }

$wslNew = ConvertTo-WslPath $NewRepo
function TarsCompose([string[]]$a) { & wsl.exe -d $Distro --cd $wslNew -e docker compose --env-file "$Srv/config/compose.env" -f $ComposeFile @a }

Write-Host '    aguardando os serviços (até 5 min)...'
$deadline = (Get-Date).AddMinutes(5)
do {
    Start-Sleep -Seconds 10
    $ps = @(TarsCompose @('ps', '--format', 'json') | Where-Object { $_ -match '^\s*[\[{]' } | ForEach-Object { $_ | ConvertFrom-Json } | ForEach-Object { $_ })
    $pending = @($ps | Where-Object { (Get-Prop $_ 'State') -ne 'running' -or ((Get-Prop $_ 'Health') -and (Get-Prop $_ 'Health') -ne 'healthy') })
} while ($pending.Count -gt 0 -and (Get-Date) -lt $deadline)
foreach ($s in @('gateway', 'ollama', 'mcp-brasil', 'searxng', 'tor', 'onion-proxy', 'dashboard')) {
    $c = $ps | Where-Object { (Get-Prop $_ 'Service') -eq $s } | Select-Object -First 1
    $h = Get-Prop $c 'Health'
    if (-not $c) { Write-Warn2 "$s não está rodando" }
    elseif ($h -and $h -ne 'healthy') { Write-Warn2 "$s : $(Get-Prop $c 'State') / $h" }
    else { Write-Ok "$s : $(Get-Prop $c 'State') $h" }
}

function Probe([string]$label, [string]$py) {
    $out = (TarsCompose @('exec', '-T', 'gateway', 'python3', '-c', $py)) | Out-String
    if ($LASTEXITCODE -eq 0) { Write-Ok "$label : $($out.Trim())" } else { Write-Warn2 "$label falhou: $($out.Trim())" }
}
Write-Step 'Verificações de dentro do gateway'
Probe 'Ollama (modelos)' "import json,urllib.request as u; print([m['name'] for m in json.load(u.urlopen('http://ollama:11434/api/tags',timeout=10))['models']])"
Probe 'MCP Brasil /health' "import urllib.request as u; print(u.urlopen('http://mcp-brasil:8061/health',timeout=10).status)"
Probe 'SearXNG (json)' "import json,urllib.request as u; print(len(json.load(u.urlopen('http://searxng:8080/search?q=teste&format=json',timeout=30))['results']),'resultados')"
Probe 'Memória e persona' "import os; p='/opt/data'; print({f: os.path.exists(os.path.join(p,f)) for f in ['SOUL.md','memories','config.yaml','.env','state.db','cron','skills']})"
# Tor só para .onion: um site .onion abre pelo onion-proxy, e um site comum sai direto (IsTor false).
# Os endereços abaixo são do próprio Tor Project. O urllib usa HTTP(S)_PROXY/NO_PROXY do container.
Probe 'Onion via Tor' "import urllib.request as u; print(u.urlopen('http://2gzyxa5ihm7nsggfxnu52rck2vv4rvmdlkiu3zzui5du4xyclen53wid.onion/',timeout=60).status)"
Probe 'Web comum direto (IsTor deve ser False)' "import json,urllib.request as u; print('IsTor =', json.load(u.urlopen('https://check.torproject.org/api/ip',timeout=30))['IsTor'])"

Write-Step 'Logs desde a subida'
Start-Sleep -Seconds 20
$logs = @(TarsCompose @('exec', '-T', 'gateway', 'sh', '-c', 'tail -n 2000 /opt/data/logs/gateway.log; tail -n 500 /opt/data/logs/errors.log'))
$recent = @($logs | Where-Object { $_.Length -ge 19 -and $_.Substring(0, 19) -ge $startUtc })
$tg   = @($recent | Where-Object { $_ -match '(?i)telegram' -and $_ -match '(?i)connected' -and $_ -notmatch '(?i)disconnected' })
$mcp  = @($recent | Where-Object { $_ -match '(?i)mcp' -and $_ -match '(?i)\b(error|failed)\b' })
$wal  = @($recent | Where-Object { $_ -match 'cross-VM filesystem' })
$perm = @($recent | Where-Object { $_ -match 'Operation not permitted' })
if ($tg.Count)   { Write-Ok 'Telegram conectado' } else { Write-Warn2 'Não vi o Telegram conectar nos logs; mande uma mensagem ao bot para testar.' }
if ($mcp.Count)  { Write-Warn2 "Erros de MCP:`n$($mcp -join "`n")" } else { Write-Ok 'Nenhum erro de MCP desde a subida' }
if ($wal.Count)  { Write-Warn2 'Ainda há avisos de SQLite em sistema de arquivos entre VMs.' } else { Write-Ok 'Sem avisos de SQLite/WAL' }
if ($perm.Count) { Write-Warn2 "Erros de permissão:`n$($perm -join "`n")" } else { Write-Ok 'Sem erros de permissão em /opt/data' }

# ================================================================ 7. Início automático
Write-Step '7. Início automático no logon'
$a = if ($Yes) { 's' } else { Read-Host "Criar a tarefa agendada 'TARS' que sobe o agente quando você entra no Windows? [s/N]" }
if ($a -match '^(s|sim|y|yes)$') {
    $action  = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$tars`" autostart"
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
    $set     = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 20)
    Register-ScheduledTask -TaskName 'TARS' -Action $action -Trigger $trigger -Settings $set -Description 'Sobe o runtime Docker do TARS (distro WSL tars)' -Force | Out-Null
    Write-Ok "tarefa 'TARS' criada"
}

Write-Step 'Pronto'
Write-Host @"
    Repositório      : $NewRepo   (abra este no VS Code / GitHub Desktop)
    Dados do agente  : $Srv na distro '$Distro'   (Explorer: \\wsl.localhost\$Distro$($Srv -replace '/', '\'))
    Disco da distro  : $WslDir\ext4.vhdx
    Backups          : $BackupRoot    (backup diário: .\scripts\tars.ps1 backup)
    Comandos         : .\scripts\tars.ps1 up -d | ps | logs -f gateway | down

    Nada foi apagado. Rollback: .\scripts\tars.ps1 down, e no repositório antigo:
      docker compose -p $ProjectName --project-directory "$OldRepo" -f "$OldRepo\$ComposeFile" up -d
    Depois de alguns dias funcionando, remova as cópias antigas (volumes do Docker e a pasta do OneDrive):
      powershell -ExecutionPolicy Bypass -File "$NewRepo\scripts\migrar-tars-ssd.ps1" -Cleanup
"@
