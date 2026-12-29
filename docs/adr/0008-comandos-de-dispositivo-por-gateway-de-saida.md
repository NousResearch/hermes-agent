# ADR 0008: Dispositivos por um gateway local que só faz conexões de saída

**Status:** aceito · 29/12/2026

## Decisão

O gateway doméstico busca comandos por HTTPS (*long polling*) e devolve o resultado. A nuvem nunca abre
conexão para a casa. Cada comando tem lease, validade e chave de idempotência, e o resultado traz o
**estado observado** pelo gateway.

## Alternativas

- **WebSocket:** menor latência, mas não sobrevive em Vercel Functions e exige lógica de reconexão. O
  *long polling* entrega em menos de um segundo com a requisição aberta.
- **MQTT direto na nuvem:** exigiria um broker público. Dentro de casa, entre gateway e ESP32, MQTT faz
  sentido e poderá ser um driver.
- **VPN (Tailscale):** ótima como camada extra, mas não dá fila, validade nem auditoria.
