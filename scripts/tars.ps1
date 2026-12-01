<#
.SYNOPSIS
  Atalho para o runtime Docker do TARS. Roda o docker compose dentro da distro WSL "tars",
  onde ficam todos os dados do agente (/srv/tars), com o env file /srv/tars/config/compose.env.

.EXAMPLE
  .\scripts\tars.ps1 up -d
  .\scripts\tars.ps1 ps
  .\scripts\tars.ps1 logs -f gateway
  .\scripts\tars.ps1 exec gateway hermes status
  .\scripts\tars.ps1 down
  .\scripts\tars.ps1 backup              # para o gateway, compacta /srv/tars em D:\TARS\backups e sobe de novo
  .\scripts\tars.ps1 autostart           # espera o Docker Desktop e sobe tudo (usado pela tarefa de logon)
#>
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$ComposeArgs
)

# Continue: com Stop, o PowerShell 5.1 transforma o stderr redirecionado de comandos nativos em erro.
$ErrorActionPreference = 'Continue'
$Distro     = 'tars'
$EnvFile    = '/srv/tars/config/compose.env'
$Compose    = 'docker-compose.windows.yml'
$BackupDir  = 'D:\TARS\backups'

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$wslRepo = ((& wsl.exe -d $Distro -e wslpath -a ($repo -replace '\\', '/')) | Out-String).Trim()
if (-not $wslRepo) { throw "Distro WSL '$Distro' não encontrada. Rode scripts\migrar-tars-ssd.ps1 primeiro." }

# Chamada como instrução (sem capturar a saída) para o compose falar direto com o console (TTY em exec/logs).
function Invoke-TarsCompose([string[]]$a) {
    & wsl.exe -d $Distro --cd $wslRepo -e docker compose --env-file $EnvFile -f $Compose @a
    $script:TarsExit = $LASTEXITCODE
}
$script:TarsExit = 0

if (-not $ComposeArgs -or $ComposeArgs.Count -eq 0) { $ComposeArgs = @('ps') }

switch ($ComposeArgs[0]) {
    'autostart' {
        $deadline = (Get-Date).AddMinutes(10)
        do {
            & wsl.exe -d $Distro -e docker info --format '{{.ServerVersion}}' *> $null
            if ($LASTEXITCODE -eq 0) { break }
            Start-Sleep -Seconds 10
        } while ((Get-Date) -lt $deadline)
        Invoke-TarsCompose @('up', '-d')
        exit $script:TarsExit
    }
    'backup' {
        New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        $wslBackup = ((& wsl.exe -d $Distro -e wslpath -a ($BackupDir -replace '\\', '/')) | Out-String).Trim()
        # Para quem escreve nos bancos SQLite, para a cópia ficar consistente.
        Invoke-TarsCompose @('stop', 'gateway', 'dashboard')
        try {
            # Modelos e datasets são grandes e baixáveis de novo; ficam fora do backup diário.
            & wsl.exe -d $Distro -u root -e tar -czf "$wslBackup/tars-$stamp.tgz" -C /srv `
                --exclude=tars/ollama --exclude=tars/mcp-brasil --exclude=tars/searxng tars
            if ($LASTEXITCODE -ne 0) { throw 'tar falhou' }
            Write-Host "Backup: $BackupDir\tars-$stamp.tgz"
        } finally {
            Invoke-TarsCompose @('start', 'gateway', 'dashboard')
        }
    }
    default {
        Invoke-TarsCompose $ComposeArgs
        exit $script:TarsExit
    }
}
