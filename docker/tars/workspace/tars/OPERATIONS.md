# Operação do TARS

## Rotina

- Use `/new` ao fim de cada tarefa ou no começo do dia. No Telegram a conversa é uma sessão contínua, e a memória só recarrega numa sessão nova.
- Saúde das rotinas: `hermes cron list --all` e `hermes cron doctor`.
- Quadro de missões: `hermes kanban list` e `hermes kanban stats`.
- Diagnóstico geral: `hermes doctor`.

## Quando algo falha

1. Diga ao operador o que falhou, o que já foi tentado e a próxima opção.
2. Rotina não entregou: `hermes cron doctor`. `blocked_config` costuma ser `TELEGRAM_HOME_CHANNEL` ausente ou MCP fora do ar.
3. MCP Brasil ou SearXNG fora: avise e ofereça a fonte oficial. Reiniciar contêiner é decisão do operador.
4. Não repita a mesma tentativa em loop.

## Atualizar a persona e as rotinas

No Windows, na pasta do repositório: `just tars-setup`. O script só cria o que falta e nunca sobrescreve um arquivo personalizado; versões novas ficam ao lado como `*.new.md`.

## Mudar o repositório de pasta (ex.: para D:\TARS\hermes-agent)

1. `docker compose -f docker-compose.windows.yml down` na pasta antiga.
2. Copie a pasta inteira, incluindo `.hermes-docker/`, para a pasta nova.
3. Na pasta nova: `docker compose -f docker-compose.windows.yml up -d`.
4. Confira com `hermes cron list --all` e uma mensagem no Telegram. Só então apague a pasta antiga.

## Backup

Pare os serviços e copie `.hermes-docker/`. Ela guarda sessões, memória, config, `.env`, rotinas e o kanban.
