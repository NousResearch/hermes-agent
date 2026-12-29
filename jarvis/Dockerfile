# syntax=docker/dockerfile:1
FROM golang:1.27-bookworm AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
ARG VERSION=dev
RUN CGO_ENABLED=0 go build -trimpath -o /out/ \
      -ldflags "-s -w -X github.com/gustavoz65/hermes-agent/jarvis/internal/app.Version=${VERSION} -X main.version=${VERSION}" \
      ./cmd/api ./cmd/worker ./cmd/gateway \
 && CGO_ENABLED=0 go build -trimpath -ldflags "-s -w" -o /out/jarvis ./cmd/cli

RUN mkdir /workspace

# The final image has no shell. The terminal tool therefore only offers what is installed on top.
FROM gcr.io/distroless/static-debian12:nonroot AS runtime
COPY --from=build /out/ /usr/local/bin/
COPY LICENSE NOTICE /licenses/
# A named volume mounted here inherits this owner.
COPY --from=build --chown=nonroot:nonroot /workspace /workspace
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/api"]
