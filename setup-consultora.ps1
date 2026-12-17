# Setup da Consultora de Cardápio (Windows). Rode uma vez, da raiz do repositório:
#   .\setup-consultora.ps1
# Depois preencha as chaves em hermes_home\.env e converse com: .\consultora.ps1
#
# O que faz (ADRs 0002, 0007 e 0010):
#   1. prepara o ambiente do Hermes deste repositório, com HERMES_HOME em hermes_home\
#      e as ferramentas baixadas fora do repositório;
#   2. instala as dependências do servidor MCP em consultora\.venv, pelo uv.lock;
#   3. cria hermes_home\.env a partir do exemplo e grava nele os caminhos absolutos.
$ErrorActionPreference = 'Stop'

$repo = $PSScriptRoot
$consultora = Join-Path $repo 'consultora'
$hermesHome = Join-Path $repo 'hermes_home'
$runtime = if ($env:HERMES_RUNTIME_DIR) { $env:HERMES_RUNTIME_DIR } else { Join-Path $env:LOCALAPPDATA 'consultora-cardapio\runtime' }

$env:HERMES_HOME = $hermesHome
$env:HERMES_RUNTIME_DIR = $runtime
New-Item -ItemType Directory -Force -Path $runtime | Out-Null

Write-Host '1/3 Ambiente do Hermes (a primeira vez leva alguns minutos)...' -ForegroundColor Cyan
$shell = (Get-Process -Id $PID).Path
& $shell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File (Join-Path $repo 'setup-hermes.ps1') -RuntimeOnly
if ($LASTEXITCODE -ne 0) { throw 'O setup do Hermes falhou; veja a saída acima.' }

Write-Host '2/3 Dependências do servidor MCP...' -ForegroundColor Cyan
$uv = Get-ChildItem -LiteralPath $runtime -Directory -Filter 'uv-*' | Sort-Object Name | Select-Object -Last 1
if (-not $uv) { throw "O uv do Hermes não foi encontrado em $runtime." }
& (Join-Path $uv.FullName 'uv.exe') sync --project $consultora --frozen
if ($LASTEXITCODE -ne 0) { throw 'A instalação das dependências da consultora falhou.' }

Write-Host '3/3 Arquivo de ambiente...' -ForegroundColor Cyan
$envFile = Join-Path $hermesHome '.env'
if (-not (Test-Path -LiteralPath $envFile)) {
    Copy-Item -LiteralPath (Join-Path $hermesHome '.env.example') -Destination $envFile
}
# Barras normais: o caminho vale igual no Windows e não depende de escape no .env.
$caminhos = [ordered]@{
    CONSULTORA_DIR    = $consultora
    CONSULTORA_PYTHON = Join-Path $consultora '.venv\Scripts\python.exe'
    ESTADO_PATH       = Join-Path $consultora 'var\estado.json'
    DESPENSA_XLSX     = Join-Path $repo 'docs\despensa_dona_maria.xlsx'
}
$linhas = @(Get-Content -LiteralPath $envFile -Encoding UTF8 | Where-Object {
    $nome = ($_ -split '=', 2)[0].Trim()
    -not $caminhos.Contains($nome)
})
foreach ($nome in $caminhos.Keys) { $linhas += "$nome=$($caminhos[$nome] -replace '\\', '/')" }
[System.IO.File]::WriteAllLines($envFile, $linhas, (New-Object System.Text.UTF8Encoding($false)))

Write-Host ''
Write-Host 'Pronto.' -ForegroundColor Green
Write-Host "  1. Preencha OPENAI_API_KEY (e TAVILY_API_KEY) em $envFile"
Write-Host '  2. Converse com a consultora:  .\consultora.ps1'
