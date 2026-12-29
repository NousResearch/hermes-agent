# ADR 0003: Porta de LLM própria, com streaming como operação básica

**Status:** aceito · 29/12/2026

## Decisão

```go
type Provider interface {
    Name() string
    Complete(ctx context.Context, req Request, onEvent StreamFunc) (*Response, error)
}
```

`onEvent` pode ser nil. O provedor sempre devolve a resposta montada; o streaming é um efeito
adicional. Não há dois métodos para manter coerentes, e retry e fallback são decoradores da mesma
interface.

Erros são `*llm.Error` com `Kind` e dicas (`Retryable`, `Fallback`, `Compress`). O motor decide pela
dica, nunca pelo código HTTP ou pelo texto do fornecedor.

## Alternativas

- **SDK da OpenAI:** esconde o SSE e o corpo do erro, que precisamos ler com cuidado, e traz tipos do
  fornecedor para dentro do domínio.
- **Biblioteca de agentes pronta:** o motor é justamente o que queremos ter.
