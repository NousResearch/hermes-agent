# ADR 0001: Módulo Go em `jarvis/`

**Status:** aceito · 29/12/2026

## Contexto

O fork mantém o Hermes. A raiz já tem `Dockerfile`, `docker-compose.yml`, `.env.example`, `agent/`,
`gateway/`, `tools/` e um `.gitignore` que ignora `/bin/`, `data/` e `logs/`.

## Decisão

O código Go vive em `jarvis/`, com `go.mod` próprio
(`github.com/gustavoz65/hermes-agent/jarvis`). A documentação da migração fica em `docs/`, na raiz.

## Consequências

- Nenhum arquivo do Hermes muda; sincronizar com o upstream não gera conflito.
- Na Vercel, o *Root Directory* do projeto é `jarvis`.
- Se o Python for removido no futuro, mover `jarvis/` para a raiz é um commit mecânico.
