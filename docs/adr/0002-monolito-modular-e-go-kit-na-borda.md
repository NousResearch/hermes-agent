# ADR 0002: Monólito modular, com Go kit só na borda

**Status:** aceito · 29/12/2026

## Contexto

O pedido é usar Go kit sem acoplar o domínio. Go kit nasceu para microserviços e não é mais
desenvolvido ativamente (última versão, v0.13.0, de 2023), embora seja estável.

## Decisão

Um módulo, quatro binários. Go kit organiza `internal/api` (endpoints e middlewares) e
`internal/transport/http`. Logs usam `log/slog`, da biblioteca padrão, em vez de `go-kit/log`.

## Alternativas

- **Go kit em todas as camadas:** tipos `endpoint.Endpoint` (`interface{}` na entrada e na saída)
  dentro do domínio jogariam fora a verificação de tipos.
- **Só `net/http`:** seria suficiente, mas contraria o requisito.

## Consequências

Um teste de arquitetura impede importações indevidas. Trocar Go kit afetaria dois pacotes.
