# Tool Engine

Pacote `jarvis/internal/tools`.

```go
type Tool interface {
    Definition() Definition
    Execute(ctx context.Context, call Call) (Result, error)
}
```

`Call` leva os argumentos já validados, o ID da chamada (usado como chave de idempotência) e o
principal. Interfaces opcionais acrescentam capacidade sem engordar a principal:

| Interface | Para quê |
|---|---|
| `Assessor` | Risco dinâmico a partir dos argumentos (o terminal analisa o comando) |
| `Scoper` | Recursos lidos e escritos, para o planejador de paralelismo |
| `Availability` | A ferramenta só aparece se fizer sentido para o usuário (ex.: ele tem um dispositivo) |

## Definição

| Campo | Uso |
|---|---|
| `ID` | Identificador estável, com namespace: `computer.power_on` |
| `Name` | Nome enviado ao modelo: `computer_power_on` (as APIs não aceitam ponto) |
| `Parameters` | JSON Schema, compilado no registro. Schema inválido impede a inicialização |
| `Permissions` | Permissões exigidas, ex.: `fs:write` |
| `Effect` | `read`, `internal` (só mexe em registros do próprio agente), `write` ou `destructive`; define a política padrão |
| `Location` | `local`, `remote` ou `device` |
| `Idempotent` | Pode ser repetida após uma queda |
| `Untrusted` | O resultado traz conteúdo de terceiros e será delimitado |
| `Timeout`, `MaxResultBytes` | Limites de execução e de contexto |

## Pipeline do Executor

```text
resolver nome → validar schema → avaliar risco → política (allow / ask / deny)
  → reservar execução (idempotência) → executar com timeout e recuperação de panic
  → redigir segredos → delimitar conteúdo não confiável → limitar tamanho → auditar
```

- **Nada roda sem registro.** A linha em `tool_executions` é gravada como `running` antes do handler.
  A chave única é `(run_id, tool_call_id)`.
- **Aprovação** não bloqueia uma goroutine: o executor devolve `ApprovalRequired`, o run passa a
  `waiting_approval` e continua depois, possivelmente em outro processo.
- **A aprovação vale para os argumentos exatos.** Ela guarda o digest dos argumentos; argumentos
  diferentes pedem nova aprovação.
- **Resultado grande** entra no contexto com começo e fim, e o texto completo fica no banco; o modelo
  lê o restante com `tool_output_read`.
- **Erro de ferramenta é dado, não falha do run:** volta ao modelo como
  `{"error": ..., "kind": ...}`.

## Ferramentas desta versão

| ID | Permissão | Efeito | Observação |
|---|---|---|---|
| `fs.read`, `fs.list`, `fs.search` | `fs:read` | read | Presas à raiz configurada por `os.Root` |
| `fs.write`, `fs.patch` | `fs:write` | write | Mesma raiz; pedem aprovação por padrão |
| `terminal.run` | `terminal:exec` | dinâmico | Desligada por padrão; ver o modelo de segurança |
| `web.fetch` | `net:fetch` | read | Proteção contra SSRF no nível do dial |
| `browser.navigate`, `browser.extract`, `browser.click`, `browser.type` | `browser:use` | read / write | Desligadas por padrão; exigem Chromium. O pedido de aprovação diz em qual elemento será o clique |
| `memory.manage`, `memory.search` | `memory:write`, `memory:read` | write / read | Gravações do modelo nascem como não confirmadas |
| `session.search` | `memory:read` | read | Busca textual em conversas anteriores do próprio usuário |
| `skill.list`, `skill.view`, `skill.propose` | `skills:read`, `skills:propose` | read / write | Proposta nunca ativa a skill |
| `todo.update` | — | internal | Plano de trabalho da sessão |
| `agent.delegate` | `agent:delegate` | write | Subagentes |
| `schedule.manage` | `schedule:write` | write | Pede aprovação para criar |
| `computer.status`, `computer.power_on`, `computer.restart`, `computer.shutdown`, `device.list`, `device.status`, `device.turn_on`, `device.turn_off` | `device:read`, `device:control` | read / write / destructive | Só aparecem se houver dispositivo com a capacidade |
| `tool_output.read` | — | read | Continuação de resultado grande |

## Como adicionar uma ferramenta

Implemente `Tool` no pacote do assunto (sob `internal/tools/`, ou junto do domínio, como
`internal/devices/tools.go`) e registre-a em `internal/app/tools.go`. O motor não muda.
