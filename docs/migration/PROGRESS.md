# Progresso

Atualizado a cada fase. O detalhe por componente está em [FEATURE_PARITY.md](FEATURE_PARITY.md).

| Fase | Situação |
|---|---|
| 0. Engenharia reversa | Concluída |
| 1. Fundação Go | Concluída |
| 2. Agent Core | Concluída, exceto a validação com o modelo real |
| 3. Tool Engine | Concluída |
| 4. Memória | Concluída |
| 5. Autonomia | Concluída |
| 6. Automação | Concluída no que é software. Falta provar com hardware real; não há firmware |
| 7. Consolidação | Em andamento: falta usar com o modelo real antes de remover qualquer Python |

## O que falta provar

| Item | O que impede | Como provar |
|---|---|---|
| Kimi K3.1 Pro pela NVIDIA | Falta a chave neste ambiente | `JARVIS_LIVE_TEST=1 NVIDIA_API_KEY=… go test -run Live ./internal/llm/nvidia` e uma conversa pela CLI |
| Neon | Rede bloqueada aqui; os testes usam PostgreSQL 16 local e o Compose usa o 17 | `jarvis migrate` e a API apontando para ele |
| Vercel | Rede bloqueada aqui; o handler foi testado localmente | Deploy com `jarvis/` como raiz |
| Wake-on-LAN e desligamento | Nenhum computador real disponível | Um gateway na rede de casa |

## Como foi verificado (29/12/2026)

- `go vet`, `golangci-lint` e `go test -race ./...`, com PostgreSQL e Chromium reais.
- `tests/e2e_test.go`: os quatro binários juntos, do banco vazio até a lâmpada acesa, incluindo recusa e
  aprovação pelo chat, encerramento limpo e worker morto com `kill -9` no meio de um run.
- Imagem Docker construída, e a stack do Compose migrou, conversou e gravou um arquivo aprovado.

## Remoção do Python

Nada foi removido. O critério do [plano](MIGRATION_PLAN.md#quando-remover-python) exige validação com
provedor real, e o Python restante (`gateway`, `cron`, `hermes_cli`) importa os componentes já reescritos.

## Verificado sobre o ambiente externo (29/12/2026)

- `GET https://integrate.api.nvidia.com/v1/models` lista `moonshotai/kimi-k3.1-pro`.
- Sem chave, `POST /v1/chat/completions` responde `401` com corpo de **texto puro**
  (`Unauthorized access`), não JSON. O cliente precisa aceitar isso.
