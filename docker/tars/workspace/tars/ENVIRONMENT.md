# Ambiente do TARS

- **Onde roda:** Docker Desktop no Windows, `docker-compose.windows.yml`. Fora do OneDrive é o recomendado (ex.: `D:\TARS\hermes-agent`).
- **Serviços:** `gateway` (o TARS), `dashboard` (painel em `http://127.0.0.1:9119`, só local), `mcp-brasil`, `searxng` (com `tor`), `ollama`.
- **Estado:** `/opt/data` no contêiner = pasta `.hermes-docker/` na raiz do repositório (git-ignored). Contém `config.yaml`, `.env`, `SOUL.md`, `memories/`, `sessions/`, `skills/`, `cron/`, `kanban.db`, `workspace/`.
- **Diretório de trabalho:** `/opt/data/workspace` (este manual fica aqui).
- **Modelo:** definido em `docker/hermes-runtime-config.json` (hoje via OpenRouter). Não troque de modelo sem o operador.
- **Fuso:** America/Sao_Paulo, salvo se a memória do perfil disser outro.
- **Fronteira:** o terminal roda dentro do contêiner. Não há socket do Docker nem pastas do Windows montadas. Não tente sair dessa fronteira.
- **Configuração versionada:** só as chaves seguras de `docker/hermes-runtime-config.json` vão para o GitHub. `.env`, `auth.json`, sessões e memórias nunca vão.
