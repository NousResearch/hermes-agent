<#
.SYNOPSIS
  Inventário do Docker Desktop e do WSL. SOMENTE LEITURA: não para, remove nem altera nada.
  Gera docker-inventario.txt na raiz do repositório para análise.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\scripts\docker-inventario.ps1
#>
$ErrorActionPreference = 'Continue'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$out  = Join-Path $repo 'docker-inventario.txt'

function Section([string]$title, [scriptblock]$body) {
    "`n===== $title =====" | Out-File $out -Append -Encoding utf8
    try { & $body 2>&1 | Out-String -Width 400 | Out-File $out -Append -Encoding utf8 }
    catch { "ERRO: $_" | Out-File $out -Append -Encoding utf8 }
}

"Inventário Docker - $(Get-Date -Format 's') - $env:COMPUTERNAME" | Out-File $out -Encoding utf8

Section 'docker version' { docker version --format 'client {{.Client.Version}} / server {{.Server.Version}} / {{.Server.Os}}' }
Section 'docker system df -v (tamanhos de imagens, containers, volumes, build cache)' { docker system df -v }
Section 'containers (todos)' {
    docker ps -a --size --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Size}}\t{{.Label "com.docker.compose.project"}}\t{{.Label "com.docker.compose.project.working_dir"}}'
}
Section 'imagens' { docker images --format 'table {{.Repository}}:{{.Tag}}\t{{.ID}}\t{{.CreatedSince}}\t{{.Size}}' }
Section 'imagens sem tag (dangling)' { docker images -f dangling=true --format 'table {{.ID}}\t{{.CreatedSince}}\t{{.Size}}' }
Section 'volumes (projeto compose e uso)' {
    foreach ($v in @(docker volume ls -q)) {
        $proj = docker volume inspect $v --format '{{index .Labels "com.docker.compose.project"}}'
        $users = @(docker ps -a --filter "volume=$v" --format '{{.Names}}') -join ','
        "{0}`tprojeto={1}`tusado_por={2}" -f $v, $proj, $(if ($users) { $users } else { '(nenhum container)' })
    }
}
Section 'volumes órfãos (dangling)' { docker volume ls -f dangling=true }
Section 'redes' { docker network ls --format 'table {{.Name}}\t{{.Driver}}\t{{.Label "com.docker.compose.project"}}' }
Section 'build cache' { docker buildx du --verbose 2>&1 | Select-Object -First 60 }
Section 'projetos compose' { docker compose ls -a }
Section 'distros WSL' { wsl.exe -l -v | ForEach-Object { $_ -replace "`0", '' } }
Section 'disco do Docker Desktop (configuração)' {
    foreach ($f in @("$env:APPDATA\Docker\settings-store.json", "$env:APPDATA\Docker\settings.json")) {
        if (Test-Path $f) {
            "arquivo: $f"
            (Get-Content $f -Raw | ConvertFrom-Json).PSObject.Properties |
                Where-Object { $_.Name -match '(?i)dir|folder|disk|data|wsl|vhd' } |
                ForEach-Object { "  $($_.Name) = $($_.Value)" }
        }
    }
    Get-ChildItem "$env:LOCALAPPDATA\Docker\wsl" -Recurse -Filter *.vhdx -ErrorAction SilentlyContinue |
        ForEach-Object { '{0}  {1:N1} GB' -f $_.FullName, ($_.Length / 1GB) }
}
Section 'unidades' { Get-PSDrive -PSProvider FileSystem | Select-Object Name, @{n='LivreGB';e={[math]::Round($_.Free/1GB,1)}}, @{n='UsadoGB';e={[math]::Round($_.Used/1GB,1)}} }

Write-Host "Inventário salvo em $out (nada foi alterado)."
