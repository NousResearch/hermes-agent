package browser

import (
	"context"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httputil"
	"sync"
	"time"
)

// Dial opens the connections of the browser.
type Dial func(ctx context.Context, network, address string) (net.Conn, error)

// proxy is the only way out of the browser. Scripts, redirects, images and sockets of a page all go
// through dial, which refuses private addresses after resolving the name.
type proxy struct {
	dial    Dial
	forward *httputil.ReverseProxy
	server  *http.Server
	addr    string
}

func newProxy(dial Dial, log *slog.Logger) (*proxy, error) {
	l, err := new(net.ListenConfig).Listen(context.Background(), "tcp", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	p := &proxy{dial: dial, addr: l.Addr().String()}
	p.forward = &httputil.ReverseProxy{
		Rewrite: func(*httputil.ProxyRequest) {}, // the request already names its destination
		Transport: &http.Transport{Proxy: nil, DialContext: dial, ResponseHeaderTimeout: 30 * time.Second,
			IdleConnTimeout: 30 * time.Second, MaxIdleConns: 16},
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, err error) { refuse(w, err) },
		ErrorLog:     slog.NewLogLogger(log.Handler(), slog.LevelDebug),
	}
	p.server = &http.Server{Handler: p, ReadHeaderTimeout: 10 * time.Second}
	go func() { _ = p.server.Serve(l) }()
	return p, nil
}

func refuse(w http.ResponseWriter, err error) {
	http.Error(w, "The agent's network filter could not open this address: "+err.Error(), http.StatusBadGateway)
}

func (p *proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch {
	case r.Method == http.MethodConnect:
		p.tunnel(w, r)
	case r.URL.Host != "" && r.URL.Scheme == "http":
		p.forward.ServeHTTP(w, r)
	default:
		http.Error(w, "not a proxy request", http.StatusBadRequest)
	}
}

func (p *proxy) tunnel(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 15*time.Second)
	defer cancel()
	far, err := p.dial(ctx, "tcp", r.Host)
	if err != nil {
		refuse(w, err)
		return
	}
	defer far.Close()
	near, buffered, err := http.NewResponseController(w).Hijack()
	if err != nil {
		refuse(w, err)
		return
	}
	defer near.Close()
	if _, err := io.WriteString(near, "HTTP/1.1 200 Connection Established\r\n\r\n"); err != nil {
		return
	}
	var wg sync.WaitGroup
	pipe := func(to, from net.Conn, src io.Reader) {
		_, _ = io.Copy(to, src)
		_ = to.Close() // unblocks the other direction
		_ = from.Close()
	}
	wg.Go(func() { pipe(far, near, buffered) })
	wg.Go(func() { pipe(near, far, far) })
	wg.Wait()
}

func (p *proxy) close() { _ = p.server.Close() }
