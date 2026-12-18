# ADR 0002 — Tools de conta e de estado como servidor MCP

- **Status:** Proposto
- **Data:** 2026-12-16
- **Revisão:** 2026-12-16, reescrito com o Hermes instalado e a fatia 0 rodada
- **Fecha na spec:** ponto D (tools/MCP)
- **Relacionados:** [0003](0003-armazenamento-do-estado.md), [0007](0007-empacotamento-e-superficie-de-tools.md), [0010](0010-entrega-como-fork-do-hermes.md), [0011](0011-barreiras-contra-acao-indevida.md)

## Contexto

A spec põe toda conta e toda regra de estado em código determinístico (RNF-01, CA-19b) e exige que a trava da lista de compras seja aplicada pela tool, não pelo modelo (CA-09b, RNF-00). Essas tools precisam:

- ser testadas sem rede e sem modelo, com testes escritos antes (RNF-09);
- estar no repositório, para o avaliador subir tudo seguindo o README (CA-24);
- devolver as parcelas da conta e erros que o modelo consiga repassar (RNF-01c, RNF-01d).

O Hermes oferece três formas de adicionar tools ([mcp](../../apps/docs/content/en/user-guide/features/mcp.md), [plugins](../../apps/docs/content/en/user-guide/features/plugins.md), [adding-tools](../../apps/docs/content/en/developer-guide/adding-tools.md)): servidor MCP declarado em `mcp_servers`, plugin Python com `register(ctx)`, ou tool no core.

## Decisão

Implementar as tools em um **servidor MCP em Python, por stdio**, que é um **projeto Python próprio em `consultora/`**, com `pyproject.toml` e `uv.lock` separados dos do Hermes.

```yaml
mcp_servers:
  cardapio:
    command: "${CONSULTORA_PYTHON}"
    args: ["-m", "cardapio.servidor"]
    cwd: "${CONSULTORA_DIR}"
    env:
      ESTADO_PATH: "${ESTADO_PATH}"
      DESPENSA_XLSX: "${DESPENSA_XLSX}"
    tools:
      resources: false
      prompts: false
```

1. **Duas camadas.** O **núcleo** são funções puras (unidades, custo unitário, comparação com o estoque, CMV, preço, regras do estado), sem importar nada de MCP nem de Hermes; é o que os testes do RNF-09 exercitam. O **servidor** (`consultora/cardapio/servidor.py`) é uma camada fina que valida a entrada, chama o núcleo e devolve JSON com resultado, parcelas e, em caso de recusa, o motivo e o que falta perguntar.
2. **Projeto separado do Hermes.** Na raiz, `uv run` usaria o projeto do Hermes, onde `mcp` e `openpyxl` são extras opcionais. O servidor roda com o Python de `consultora/.venv`, sem `uv` em tempo de execução.
3. **Caminhos absolutos no `.env`.** As quatro variáveis (`CONSULTORA_PYTHON`, `CONSULTORA_DIR`, `ESTADO_PATH`, `DESPENSA_XLSX`) são gravadas em `hermes_home/.env` pelo script de setup. O Hermes não resolve caminho relativo e o gateway não enxerga o ambiente do shell de quem chama (ver Consequências).
4. **Sem tools utilitárias.** O servidor não tem recursos nem prompts. Com `tools.resources: false` e `tools.prompts: false`, o Hermes deixa de registrar quatro tools a mais (`list_resources`, `read_resource`, `list_prompts`, `get_prompt`).
5. **Nomes.** Para o modelo, cada tool se chama `mcp__cardapio__<tool>`, com dois sublinhados. O toolset atende por `cardapio` e por `mcp-cardapio`; a configuração e os ADRs usam `cardapio`.
6. **SDK.** `mcp==2.3.0`, a mesma versão que o Hermes fixa. Nela a classe do servidor é `MCPServer` (`mcp.server.mcpserver`).

As tools cobrem os grupos do RNF-01: ler e validar a planilha; consultar e gravar o estado da cozinha; registrar requisitos de um prato; comparar receita com estoque; montar a lista de compras, com a trava; calcular CMV; calcular preço mínimo e cenários; resumir o cardápio. Nomes e assinaturas são definidos na fatia que cria cada tool e anotados no [plano de implementação](../plano-de-implementacao.md). Hoje existem cinco: `consultar_estado`, `ler_despensa`, `informar_embalagem`, `corrigir_item_da_despensa` e `registrar_cozinha` (fatia 2).

## Alternativas consideradas

| Alternativa | Por que não |
|---|---|
| Plugin do Hermes | O plugin local ao projeto (`./.hermes/plugins/`) só carrega com `HERMES_ENABLE_PROJECT_PLUGINS=1`; sem isso, teria de morar no `HERMES_HOME`. Nos dois casos o código fica acoplado à API de plugins. O ganho seria registrar hooks, que não são necessários aqui. |
| Tool no core do Hermes | Mexer no core cria conflito a cada sincronização com o projeto original e mistura código da consultora com o do Hermes ([ADR 0010](0010-entrega-como-fork-do-hermes.md)). O guia do próprio Hermes pede plugin ou MCP em vez de tool nova no core. |
| Deixar o modelo calcular com `execute_code` ou terminal | Proibido pela spec: o número tem de sair de uma tool (CA-19b), e a trava não pode depender do modelo (RNF-00). Essas tools ficam desligadas ([ADR 0007](0007-empacotamento-e-superficie-de-tools.md)). |
| Servidor MCP por HTTP | Mais uma coisa para o avaliador subir e manter de pé. Stdio é iniciado pelo próprio Hermes. |
| `uv run python -m cardapio.servidor` a partir da raiz | Era a primeira proposta. Usa o projeto do Hermes e põe o `uv` no caminho de cada início do servidor. |

## Consequências

- O núcleo roda e é testado sem Hermes instalado. Os testes da trava e da invariante (RNF-00, RNF-05a) não dependem de modelo.
- **As variáveis precisam estar no `.env`, não no shell.** O gateway do Hermes atende vários perfis por padrão. Um perfil secundário só enxerga o próprio `.env`; o perfil de partida enxerga o `.env` e o ambiente congelado no momento em que o gateway subiu. Uma variável exportada no shell que chama `hermes` não chega a um gateway que já está rodando. Variável não resolvida vai para o servidor como o texto `${VAR}`, e o servidor recusa subir com mensagem clara.
- **Um processo do servidor por perfil**, que vive enquanto o gateway viver, não um por sessão. Dois perfis com a mesma rota (mesmo comando, argumentos, ambiente e diretório) dividem o mesmo processo. Os roteiros não são afetados, porque cada perfil tem `ESTADO_PATH` próprio ([ADR 0008](0008-roteiros-de-conversa.md)).
- **Servidor que não sobe não derruba a conversa.** O Hermes registra o erro no log e segue sem as tools de domínio. Na fatia 0 a consultora conversou assim: disse que a ferramenta não estava disponível e não inventou nada, mas a Dona Maria teria ficado com uma consultora sem função. Mitigação, desde 17/12/2026: o lançador confere o servidor antes de abrir a conversa (ver "Em aberto", item resolvido).
- O servidor não recebe o ambiente inteiro do Hermes: recebe o `env` declarado e um conjunto básico (`PATH`, `HOME`, `LANG`, `TERM`, variáveis `XDG_*`, `HERMES_HOME` e as de sistema do Windows). Toda variável de que o servidor depende tem de estar em `env`.
- Sem a chave `trust`, o servidor é tratado como confiável e não há aprovação por chamada. Qualquer outro valor, inclusive um erro de digitação, vira não confiável.
- O mesmo servidor serve a outro cliente MCP, se um dia o canal mudar.
- Há um processo a mais e três dependências fixadas em `consultora/uv.lock`: `mcp`, `openpyxl` e `pydantic` (RNF-06).

## Evidências

Lido no código do fork (commit `3276cd5b`):

- Nome `mcp__<servidor>__<tool>` (`tools/mcp/schema.py:169`, `:182-193`).
- Toolset `mcp-<servidor>` com o nome do servidor como apelido (`tools/mcp/handlers.py:1092`, `:1305`).
- `tools.resources`, `tools.prompts`, `tools.include` e `tools.exclude` por servidor (`tools/mcp/handlers.py:1140-1167`, `:1201-1210`).
- `${VAR}` é trocada em todo texto da entrada do servidor (`tools/mcp/transport.py:1303-1326`); uma entrada de `env` que seja só uma `${VAR}` indefinida é omitida (`tools/mcp/transport.py:972-979`).
- De onde vem o valor de `${VAR}` e por que o ambiente do processo não vale com vários perfis (`agent/secret_scope.py:245-276`, `tools/mcp/manager.py:123-140`); o atendimento a vários perfis é o padrão (`gateway.multiplex_profiles`, `hermes_cli/config_defaults.py:2115`).
- `cwd` vai como está para o processo filho (`tools/mcp/transport.py:208-214`).
- Ambiente básico repassado ao servidor (`tools/mcp/transport.py:892-903`, `:949-981`).
- Conexão por perfil, e perfil com rota idêntica reaproveitando a conexão (`tools/mcp/models.py:119-131`, `tools/mcp/manager.py:1059-1135`).
- Confiança: sem `trust` vale `full` (`tools/mcp/policy.py:160-177`, `tools/mcp/models.py:481`).
- Plugin local ao projeto só com `HERMES_ENABLE_PROJECT_PLUGINS` (`hermes_cli/plugins_discovery.py:209-214`).

Rodado na fatia 0 (Windows 11, 16/12/2026):

- `hermes_home/logs/agent.log`, 18:51:27: `MCP server 'cardapio' (stdio): registered 1 tool(s): mcp__cardapio__consultar_estado`.
- `hermes mcp test cardapio` conectou e listou a tool (`✓ Connected (9396ms)`, `✓ Tools discovered: 1`). Repetido depois da revisão da configuração, pelo lançador: `✓ Connected (3598ms)`, `✓ Tools discovered: 1`, `consultar_estado`.
- `hermes_home/logs/mcp-stderr.log`, 18:44:59: com `ESTADO_PATH` só no ambiente do shell e dois perfis atendidos, o servidor falhou com `ConfiguracaoInvalida: A variável ESTADO_PATH não está definida`.
- `hermes_home/logs/errors.log`, 18:49:54: com `CONSULTORA_PYTHON` fora do `.env`, `Failed to connect to MCP server 'cardapio' (command=${CONSULTORA_PYTHON})`.
- `hermes_home/logs/agent.log`: `MCP tool discovery starting for profile 'default'` seguido da mesma linha para o perfil do roteiro, ou seja, um gateway e uma descoberta por perfil.
- `uv run --project . pytest`, a partir de `consultora/`: 43 testes passando, sem rede e sem modelo.

Rodado na fatia 1 (Windows 11, 17/12/2026):

- `python consultora/hermes_local.py mcp test cardapio`: `✓ Connected (3283ms)`, `✓ Tools discovered: 4`.
- 176 testes passando em `consultora/`, sem rede e sem modelo.
- Uma exceção levantada dentro de uma tool chega ao cliente como `Error executing tool <nome>`, sem a mensagem original (`mcp==2.3.0`, conferido com um servidor de teste em memória). Por isso entrada inválida é devolvida no campo `erro` da resposta, com `is_error` falso, e não como exceção.
- A resposta de `ler_despensa` para a planilha real tem cerca de 13.500 caracteres. Entra na conta de custo do [ADR 0001](0001-modelo-e-provedor.md).

## Em aberto

- ~~**Checar o servidor antes de abrir a conversa.**~~ Decidido pelo dono e implementado em 17/12/2026. O lançador `consultora/hermes_local.py` roda `hermes mcp test cardapio` antes de abrir a conversa e, se o comando sair com código diferente de zero ou não terminar em 60 s, não abre: imprime o motivo que o Hermes deu e sai com código 1 (RNF-08). Vale quando o lançador é chamado sem subcomando ou com `chat`; os outros comandos (`tools`, `skills`, `mcp`, `gateway`) passam direto. Os roteiros não passam pela checagem, porque o executor chama o Hermes sem o `main` do lançador. Evidência (Windows 11): `consultora/tests/test_hermes_local.py`, escrito antes do código; contra o Hermes real, a checagem levou 12,1 s na primeira chamada e 5,5 s na segunda, e com `CONSULTORA_PYTHON` apontando para um arquivo que não existe, em um perfil descartável, recusou em 4,9 s com `✗ Connection failed (1.8s): [WinError 2] O sistema não pode encontrar o arquivo especificado`. O preço é esse tempo a mais em toda abertura de conversa. A checagem só vê o servidor no início: um servidor que cai no meio da conversa continua no caso do item "Servidor que não sobe não derruba a conversa".
- Quando houver mais tools, decidir se `tools.include` entra como lista explícita, para que uma tool nova no servidor não chegue ao modelo sem passar pela configuração.

## Como verificar

- `uv run --project . pytest`, a partir de `consultora/`, passa sem rede, sem chave de API e sem Hermes.
- `.\consultora.ps1 mcp test cardapio` conecta e lista as tools.
- Com o servidor impedido de subir (por exemplo, `CONSULTORA_PYTHON` errado no `.env`), `.\consultora.ps1` não abre a conversa e mostra o motivo.
- Teste nomeado: pedir a lista de compras com estado incompleto devolve recusa com a lista do que falta perguntar (CA-09b). Entra na fatia 4.
