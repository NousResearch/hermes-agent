# tars-shodan: MCP Shodan (github.com/Cyreslab-AI/shodan-mcp-server, MIT) exposto em HTTP para o gateway.
# Base: imagem do catálogo MCP da Docker, fixada pelo digest (revisão 935f7044 do upstream).
FROM mcp/cyreslab-ai-shodan@sha256:f99f2d2d69555aafcc67229ea7b757db57073d501ed1d60beb47049d3f60e08c

COPY http-bridge.mjs shodan-tools.mjs /bridge/
USER node
EXPOSE 8062
ENTRYPOINT ["node", "/bridge/http-bridge.mjs"]
