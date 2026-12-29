# Jarvis

Agente de IA pessoal em Go: conversa, usa ferramentas, lembra, trabalha em segundo plano e controla
dispositivos da casa. É a reengenharia do núcleo do [Hermes Agent](../README.md); o Python continua no
repositório e não é usado por este módulo.

| Quero saber | Leia |
|---|---|
| O que já funciona e o que falta | [Paridade](../docs/migration/FEATURE_PARITY.md) e [progresso](../docs/migration/PROGRESS.md) |
| Como está organizado | [Arquitetura](../docs/architecture/GO_TARGET_ARCHITECTURE.md) |
| Como um run é executado | [Agent Engine](../docs/architecture/AGENT_ENGINE.md) |
| O que protege o sistema | [Modelo de segurança](../docs/architecture/SECURITY_MODEL.md) |

## Começar com Docker

Requer uma chave da NVIDIA ([build.nvidia.com](https://build.nvidia.com)), ou um Ollama local
(`JARVIS_LLM_PROVIDER=ollama`).

```bash
cp .env.example .env   # preencha NVIDIA_API_KEY
docker compose up --build -d
docker compose run --rm --entrypoint jarvis api user create -name voce
docker compose run --rm --entrypoint jarvis api token issue -user ID_DO_USUARIO
```

O token aparece uma única vez. Com ele, converse:

```bash
go build -o jarvis ./cmd/cli
export JARVIS_URL=http://localhost:8080 JARVIS_TOKEN=jvu_...
./jarvis chat
```

Ações que mudam algo aparecem com os argumentos exatos e esperam o seu `y`.

## Começar sem Docker

Requer Go (versão em [`go.mod`](go.mod)) e PostgreSQL 15 ou mais novo, com `unaccent`. O pgvector é
opcional.

```bash
export DATABASE_URL='postgres://jarvis:jarvis@localhost:5432/jarvis?sslmode=disable'
export NVIDIA_API_KEY=...
go run ./cmd/cli migrate
JARVIS_EMBEDDED_WORKER=true go run ./cmd/api
```

| Binário | Papel |
|---|---|
| `cmd/api` | API HTTP e streaming (SSE) |
| `cmd/worker` | Runs em fila, tarefas, agendamentos e manutenção. Pode rodar em várias cópias |
| `cmd/gateway` | Fica na rede de casa e executa comandos de dispositivos |
| `cmd/cli` | Conversa e administração. Sem argumentos, lista os comandos |

Todas as variáveis estão em [`.env.example`](.env.example). Valor inválido impede a inicialização.

## Ferramentas

| Grupo | Como ligar |
|---|---|
| Arquivos | `JARVIS_WORKSPACE=/caminho`: o agente não sai desse diretório |
| Terminal | Também `JARVIS_TERMINAL_ENABLED=true`, e a permissão `terminal:exec` no usuário |
| Navegador | `JARVIS_BROWSER_ENABLED=true`, a permissão `browser:use` e um Chromium instalado |
| Web, memória, plano, skills, subagentes, agendamentos | Ligadas por padrão |
| Dispositivos | Aparecem quando um gateway anuncia algum |

Permissões mudam com `jarvis user permit`. A API e o worker executam runs, então precisam da mesma
configuração e do mesmo workspace. A imagem Docker não traz Chromium: para o navegador, rode os
binários no sistema ou monte a sua imagem.

Um comando de terminal aprovado roda com o usuário do processo. O contêiner é o isolamento; não monte
nele o que o agente não deve ler.

As skills do Hermes são lidas sem alteração:
`JARVIS_SKILL_DIRS=/caminho/hermes-agent/skills,/caminho/hermes-agent/optional-skills`.

## Dispositivos

Em uma máquina da rede de casa, que pode ser um Raspberry Pi:

```bash
jarvis gateway add -user ID_DO_USUARIO -name casa     # na instalação do servidor; mostra o token uma vez
JARVIS_URL=https://sua-api JARVIS_GATEWAY_TOKEN=jvg_... JARVIS_GATEWAY_CONFIG=casa.yaml gateway
```

O formato de `casa.yaml` e o contrato para aparelhos próprios (ESP32) estão em
[Protocolo de dispositivos](../docs/architecture/DEVICE_PROTOCOL.md).

## Vercel e Neon

`vercel.json` publica o mesmo handler como função; use `jarvis/` como diretório raiz do projeto.
**Este caminho foi testado só localmente**, chamando o handler: nenhum deploy real foi feito.

- Configure `DATABASE_URL` (a string com pool do Neon) e `NVIDIA_API_KEY` no projeto. Rode
  `jarvis migrate` da sua máquina, com a string direta, sem pool.
- Uma função é cortada em 60 s, então cada run é fatiado em 50 s e continua em outra requisição. Tarefas,
  agendamentos e runs em segundo plano precisam de um `cmd/worker` em algum lugar.
- Não há disco persistente: deixe arquivos, terminal e navegador desligados, na função e no worker que
  a acompanha.

## Privacidade

Os endpoints de build.nvidia.com são para prototipagem: leia os termos vigentes antes de enviar dado
pessoal ou confidencial. Segredos reconhecíveis e dados como e-mail, telefone, CPF e cartão são
mascarados antes do envio, mas isso é heurística. Para conversas sensíveis, use um modelo local.

## Desenvolvimento

Os testes usam PostgreSQL de verdade; sem `JARVIS_TEST_DATABASE_URL` eles são pulados. O usuário precisa
poder criar bancos.

```bash
docker compose up -d db
export JARVIS_TEST_DATABASE_URL='postgres://jarvis:jarvis@localhost:5433/jarvis?sslmode=disable'
export JARVIS_TEST_CHROME=/usr/bin/google-chrome   # opcional
go vet ./... && go test -race ./...
```

Para testar contra o modelo real, que consome a sua cota:
`JARVIS_LIVE_TEST=1 NVIDIA_API_KEY=... go test -run Live ./internal/llm/nvidia`.

Uma ferramenta nova implementa `tools.Tool` e é registrada em `internal/app`; o motor não muda.

## Licença

MIT, como o projeto original. Os avisos estão em [`LICENSE`](LICENSE) e [`NOTICE`](NOTICE).
