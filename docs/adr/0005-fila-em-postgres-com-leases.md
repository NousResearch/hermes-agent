# ADR 0005: Fila no PostgreSQL, com lease e token de cerca

**Status:** aceito · 29/12/2026

## Contexto

O pedido alerta contra usar o banco como fila sem critério. A carga é a de um assistente pessoal:
dezenas de tarefas por minuto, no máximo, e cada uma dura segundos ou minutos.

## Decisão

Tabela `tasks` com `FOR UPDATE SKIP LOCKED`, lease com validade, `lease_token` monotônico, tentativas
com backoff, estado final `dead` e chave de idempotência. Enfileirar acontece na mesma transação da
mudança de estado que motivou a tarefa.

A tabela guarda o que fazer, não o histórico: tarefas terminadas são apagadas após o período de
retenção.

## Alternativas

- **Redis, SQS ou NATS:** vazão muito maior do que a necessária, mais um serviço para operar, e o
  problema de gravar em dois lugares sem transação.
- **LISTEN/NOTIFY:** não funciona com o pool de conexões do Neon em modo transação. O worker consulta
  a cada segundo.
- **River ou outra biblioteca:** boa opção, mas `runs` já exige lease e cerca próprios; manter dois
  mecanismos seria pior.

## Quando rever

Se a espera na fila passar de alguns segundos com o worker ocioso, ou se a tabela passar de centenas
de inserções por segundo.
