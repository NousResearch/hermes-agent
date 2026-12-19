# Abre a conversa com a consultora (ou repassa argumentos ao hermes):
#   .\consultora.ps1                  conversa interativa
#   .\consultora.ps1 tools --summary  qualquer comando do hermes
# Roda o Hermes deste repositório com hermes_home\ e a partir da raiz (ADRs 0007 e 0009).
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot 'consultora\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Ambiente não encontrado. Rode .\setup-consultora.ps1 primeiro.' }
& $python (Join-Path $PSScriptRoot 'consultora\hermes_local.py') @args
exit $LASTEXITCODE
