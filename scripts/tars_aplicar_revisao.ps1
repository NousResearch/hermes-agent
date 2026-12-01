[CmdletBinding()]
param(
    # Container do gateway; vazio = descobre pelo serviço `gateway` do compose.
    [string]$Container = '',
    # Mostra o que mudaria no runtime, sem alterar nada.
    [switch]$DryRun,
    # Não roda scripts/tars_setup.ps1 (workspace, config e rotinas TARS pausadas).
    [switch]$SkipTarsSetup,
    # Não instala o plugin de memória holographic.
    [switch]$SkipHolographic
)

# Aplica no runtime os ajustes da revisão de MCPs, tools e skills (01/12/2026).
# Rode DEPOIS da migração para o disco D / WSL, com o compose do TARS no ar, a partir da raiz do repo:
#
#   docker compose -f docker-compose.windows.yml up -d --build gateway mcp-brasil
#   .\scripts\tars_aplicar_revisao.ps1 -DryRun
#   .\scripts\tars_aplicar_revisao.ps1
#
# O que faz (tudo com backup em $HERMES_HOME/backups/revisao-<data>/, nada é apagado):
#   1. config.yaml: aliases de busca do MCP Brasil corrigidos e keepalive 60 s;
#   2. SOUL.md: regras longas do MCP Brasil viram a skill mcp-brasil (fica um resumo) + regra da tool memory;
#   3. memories/USER.md: entradas velhas (OpenRouter) e repetidas enxugadas;
#   4. skills: mcp-brasil, tars-missao, tars-relatorio, scheduled-autonomy, grounded-citations e as 9
#      custom-modes atualizadas; public-data-retrieval-workflow aposentada (movida para o backup);
#   5. cron: boletins ganham scheduled-autonomy (e grounded-citations em Economia/Política), 45 min de
#      tolerância e "busca na web" no lugar de "no SearXNG";
#   6. snapshot seguro (docker/hermes-runtime-config.json): cron.mirror_delivery, memory.provider,
#      skills.creation_nudge_interval etc., via docker_runtime_config_sync.ps1 Import;
#   7. plugin holographic instalado e ativado; 8. tars_setup.ps1 (workspace, config, rotinas pausadas).

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$composeFile = Join-Path $repoRoot 'docker-compose.windows.yml'
if (-not $Container) {
    $Container = (& docker compose -f $composeFile ps -q gateway 2>$null | Select-Object -First 1)
    if (-not $Container) { throw "O serviço gateway de '$composeFile' não está rodando. Suba o compose ou passe -Container." }
    $Container = "$Container".Trim()
}
$python = '/opt/hermes/.venv/bin/python'
$stage = '/opt/data/tmp/revisao-stage'

function Invoke-Hermes {
    param([string[]]$Arguments, [switch]$AllowFailure)
    $output = & docker exec -u hermes $Container @Arguments 2>&1
    if ($LASTEXITCODE -ne 0 -and -not $AllowFailure) { throw "'$($Arguments -join ' ')' falhou: $output" }
    return [pscustomobject]@{ ExitCode = $LASTEXITCODE; Text = ($output | Out-String) }
}

Write-Host '== Verificando o código na imagem'
$catalog = Invoke-Hermes -Arguments @('grep', '-c', 'search_aliases', '/opt/hermes/tools/tool_search_catalog.py') -AllowFailure
if ($catalog.ExitCode -ne 0) {
    Write-Warning 'A imagem do gateway não tem o suporte a search_aliases (PR #2). Reconstrua: docker compose -f docker-compose.windows.yml up -d --build gateway'
}

Write-Host '== Copiando arquivos do repositório para o container'
Invoke-Hermes -Arguments @('rm', '-rf', $stage) | Out-Null
Invoke-Hermes -Arguments @('mkdir', '-p', "$stage/skills/tars", "$stage/skills/productivity", "$stage/skills/research") | Out-Null
$copies = @(
    @{ From = 'docker\mcp-brasil\search-aliases.yaml'; To = "$stage/search-aliases.yaml" },
    @{ From = 'docker\tars\custom-modes'; To = "$stage/custom-modes" },
    @{ From = 'docker\tars\skills\mcp-brasil'; To = "$stage/skills/tars/mcp-brasil" },
    @{ From = 'docker\tars\skills\tars-missao'; To = "$stage/skills/tars/tars-missao" },
    @{ From = 'docker\tars\skills\tars-relatorio'; To = "$stage/skills/tars/tars-relatorio" },
    @{ From = 'skills\productivity\scheduled-autonomy'; To = "$stage/skills/productivity/scheduled-autonomy" },
    @{ From = 'skills\research\grounded-citations'; To = "$stage/skills/research/grounded-citations" }
)
foreach ($copy in $copies) {
    & docker cp (Join-Path $repoRoot $copy.From) "${Container}:$($copy.To)"
    if ($LASTEXITCODE -ne 0) { throw "docker cp $($copy.From) falhou." }
}
& docker exec $Container chown -R hermes:hermes $stage
if ($LASTEXITCODE -ne 0) { throw "chown do stage falhou." }

Write-Host '== Ajustes no runtime'
$runtimeArgs = @('exec', '-u', 'hermes', '-i', $Container, $python, '-', $stage)
if ($DryRun) { $runtimeArgs += '--dry-run' }
# PowerShell 5.1 manda ASCII para programas externos por padrão; o script tem acentos.
$OutputEncoding = New-Object System.Text.UTF8Encoding $false
Get-Content -Raw -Encoding UTF8 (Join-Path $PSScriptRoot 'tars_revisao_runtime.py') | & docker @runtimeArgs
if ($LASTEXITCODE -ne 0) { throw 'tars_revisao_runtime.py falhou; nada depois dele foi aplicado.' }

if ($DryRun) {
    Write-Host ''
    Write-Host 'Simulação: snapshot, plugin holographic e tars_setup não foram tocados. Rode sem -DryRun para aplicar.'
    exit 0
}

Write-Host '== Snapshot seguro de configuração'
& (Join-Path $PSScriptRoot 'docker_runtime_config_sync.ps1') -Direction Import -Container $Container

if (-not $SkipHolographic) {
    Write-Host '== Memória de longo prazo (holographic)'
    $plugins = Invoke-Hermes -Arguments @('hermes', 'plugins', 'list') -AllowFailure
    if ($plugins.Text -match '(?m)^\W*holographic\b') {
        Write-Host 'holographic: já instalado.'
    }
    else {
        $install = Invoke-Hermes -Arguments @('hermes', 'plugins', 'install', 'holographic', '--enable') -AllowFailure
        if ($install.ExitCode -ne 0) {
            Write-Warning "holographic não instalou; a memória embutida segue funcionando. Saída: $($install.Text.Trim())"
        }
        else { Write-Host 'holographic: instalado e ativado.' }
    }
}

if (-not $SkipTarsSetup) {
    Write-Host '== TARS: workspace, config e rotinas (pausadas)'
    & (Join-Path $PSScriptRoot 'tars_setup.ps1') -Container $Container -SkipSoul -SkipMemory -SkipSkills
}

Invoke-Hermes -Arguments @('rm', '-rf', $stage) -AllowFailure | Out-Null

Write-Host ''
Write-Host 'Pronto. Agora:'
Write-Host '  1. docker compose -f docker-compose.windows.yml restart gateway mcp-brasil'
Write-Host '  2. No Telegram, mande /new para a próxima conversa carregar o SOUL.md e as skills novas.'
Write-Host '  3. Teste: "qual a população de Belo Horizonte?" e "hermes cron run <id>" de um boletim.'
