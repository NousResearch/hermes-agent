# Modelo de segurança

## Premissa

O modelo de linguagem é um **solicitante não confiável**. Ele pode ser manipulado por uma página, um
arquivo ou o resultado de uma ferramenta. Quem decide é o código, com base no principal autenticado e
na política, nunca no texto.

A fronteira forte continua sendo o isolamento do sistema operacional, como no Hermes
(`SECURITY.md` §2.2). O que está neste documento reduz risco; não substitui um contêiner.

## Fronteiras

| Fronteira | Controle |
|---|---|
| Cliente → API | Bearer token de 256 bits; só o SHA-256 fica no banco. Escopos por token |
| Usuário → usuário | Toda consulta filtra por `user_id`. Recurso alheio responde 404 |
| Modelo → ferramenta | Schema, permissão, política, aprovação, auditoria |
| Subagente → pai | Permissões = interseção com o pai; aprovações sempre negadas |
| Nuvem → casa | Só conexões de saída do gateway; token próprio, preso aos dispositivos dele |
| Conteúdo externo → contexto | Delimitado, com delimitadores neutralizados e aviso de que é dado |
| Sistema → provedor de LLM | Segredos redigidos antes do envio; dados pessoais também, se configurado |

## Política de ferramentas

A decisão mais restritiva vence: `deny` > `ask` > `allow`.

1. **Bloqueio fixo.** Comandos catastróficos são negados sempre. Não há configuração que os libere.
2. **Permissão.** O principal precisa ter todas as permissões da ferramenta.
3. **Regra do usuário** em `tool_policies`, por ferramenta.
4. **Padrão por efeito:** `read` e `internal` → allow, `write` e `destructive` → ask.
5. **Risco dinâmico** só pode endurecer a decisão.

Sem humano presente (agendamentos, subagentes), `ask` vira `deny`. `destructive` pede aprovação a
cada chamada, mesmo com regra `allow` do usuário.

## Terminal

Desligado por padrão (`JARVIS_TERMINAL_ENABLED`). Quando ligado:

- O comando é analisado por um parser de shell (`mvdan.cc/sh`) e a decisão usa a árvore sintática, não
  regex sobre texto. Aspas, variáveis, substituições e wrappers (`sudo`, `env`, `xargs`, `sh -c`) são
  vistos como estrutura. O que não pode ser analisado, ou cujo nome de comando é dinâmico, exige
  aprovação.
- Só uma lista curta de comandos de leitura roda sem aprovação.
- O ambiente do processo filho é montado do zero: nenhuma variável do agente (chaves, URL do banco) é
  herdada.
- Diretório de trabalho preso ao workspace, grupo de processos próprio morto no cancelamento, saída
  limitada.

Isso **não é** um sandbox: um comando aprovado roda com o usuário do processo. Em servidor, rode o
worker em contêiner, sem root e sem montar o que ele não deve ler.

## Arquivos

`os.Root` (Go ≥ 1.24) resolve caminhos dentro do workspace no kernel; `..` e links simbólicos que
escapam são recusados sem a corrida entre verificar e usar. Arquivos que costumam guardar segredos
(`.env`, `id_rsa`, `.netrc`, ...) são negados para leitura e escrita.

## Rede

`web.fetch` valida o IP **no momento da conexão**, já resolvido, e a cada redirecionamento. Isso cobre
DNS rebinding. Faixas privadas, loopback, link-local (inclusive metadados de nuvem) e CGNAT são
negadas. O navegador passa pelo mesmo filtro, por um proxy local.

## Prompt injection

- Resultados marcados `Untrusted` são envolvidos em `<untrusted_tool_result>`.
- Um scanner classifica o conteúdo e registra o achado na auditoria. Em conteúdo que vira
  **persistente** (memória, skill, agendamento), o achado bloqueia a gravação.
- A defesa principal é a política: mesmo convencido, o modelo não ganha permissão.

## Privacidade na NVIDIA

Os endpoints de `build.nvidia.com` são de prototipagem. Confira os termos vigentes antes de enviar
dados pessoais ou confidenciais. Por isso, com `nvidia`:

- segredos reconhecíveis são sempre redigidos na saída;
- `JARVIS_LLM_REDACT_PII=true` (padrão) também mascara e-mail, telefone, CPF, CNPJ e cartão;
- para dados sensíveis, troque o provedor (Ollama local, ou NIM próprio) sem mexer no resto.

Redação por padrão é heurística e não substitui a decisão de não enviar o dado.

## Dispositivos

- Comando tem prazo de validade: um "desligar" que ficou na fila não executa horas depois.
- O sucesso é o **estado observado**. Enviar o pacote Wake-on-LAN não basta: só a máquina respondendo
  gera `succeeded`. O que não pôde ser observado termina como `unknown`, nunca como sucesso.
- `computer.shutdown` e `computer.restart` são `destructive`.

## Auditoria

`audit_log` registra decisões de aprovação, mudanças de regra, parada de emergência, suspeitas de injeção,
skills aprovadas ou recusadas e gateways criados ou revogados. O usuário lê a própria trilha em
`GET /v1/audit` (escopo `manage`). As chamadas de ferramenta de cada run, inclusive as negadas, ficam em
`GET /v1/runs/{id}/calls`, com argumentos e resultado.

## Segredos

Somente por variável de ambiente ou arquivo (`*_FILE`, para Docker secrets). A configuração implementa
`slog.LogValuer` e nunca se imprime por inteiro. O banco não guarda credencial em texto puro.

## Limitações conhecidas

- O limitador de taxa é por processo. Em várias réplicas ou em serverless o limite efetivo se
  multiplica; use também o do provedor de borda.
- Não há criptografia em nível de coluna: o conteúdo das conversas depende da criptografia em repouso
  do provedor do banco.
- O sandbox do Chromium não funciona como root: nesse caso ele é desligado e um aviso vai para o log.
  Rode o processo sem root.
