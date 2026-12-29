// Package identity knows users and the bearer tokens that authenticate them.
package identity

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"errors"
	"slices"
	"strings"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
)

// Scope limits what a token can do on the API. It does not grant tool permissions, which belong to
// the user.
type Scope string

// API scopes.
const (
	ScopeAgent     Scope = "agent"     // sessions, runs, tasks
	ScopeApprovals Scope = "approvals" // decide on sensitive actions
	ScopeManage    Scope = "manage"    // memories, skills, schedules, devices, tool policies
	ScopeAdmin     Scope = "admin"     // emergency stop
)

// AllScopes is what the owner's own token normally has.
var AllScopes = []Scope{ScopeAgent, ScopeApprovals, ScopeManage, ScopeAdmin}

// User is a person served by the agent.
type User struct {
	ID          uuid.UUID         `json:"id"`
	Name        string            `json:"name"`
	Permissions []string          `json:"permissions"` // tool permissions, e.g. fs:read
	Preferences map[string]string `json:"preferences"`
	CreatedAt   time.Time         `json:"created_at"`
}

// Token is an API credential. The secret itself is never stored.
type Token struct {
	ID         uuid.UUID  `json:"id"`
	UserID     uuid.UUID  `json:"user_id"`
	Name       string     `json:"name"`
	Scopes     []Scope    `json:"scopes"`
	CreatedAt  time.Time  `json:"created_at"`
	ExpiresAt  *time.Time `json:"expires_at,omitempty"`
	LastUsedAt *time.Time `json:"last_used_at,omitempty"`
}

// Caller is an authenticated request.
type Caller struct {
	User  User
	Token Token
}

// Has reports whether the token carries the scope.
func (c Caller) Has(s Scope) bool { return slices.Contains(c.Token.Scopes, s) }

// Store persists users and tokens.
type Store interface {
	CreateUser(ctx context.Context, u User) (User, error)
	CreateToken(ctx context.Context, t Token, hash []byte) (Token, error)
	// CallerByTokenHash returns apperr.ErrNotFound for unknown, expired and revoked tokens.
	CallerByTokenHash(ctx context.Context, hash []byte) (Caller, error)
}

// Service creates and checks credentials.
type Service struct{ store Store }

// NewService builds a Service.
func NewService(store Store) *Service { return &Service{store: store} }

// Token prefixes tell user tokens from device gateway tokens and make leaks recognisable.
const (
	UserTokenPrefix    = "jvu_"
	GatewayTokenPrefix = "jvg_"
)

// NewSecret returns a 256-bit random token with the given prefix and the hash to store.
func NewSecret(prefix string) (secret string, hash []byte) {
	var b [32]byte
	_, _ = rand.Read(b[:]) // never fails since Go 1.24
	secret = prefix + base64.RawURLEncoding.EncodeToString(b[:])
	return secret, HashSecret(secret)
}

// HashSecret hashes a token for lookup. A plain SHA-256 is enough because the input is random.
func HashSecret(secret string) []byte {
	h := sha256.Sum256([]byte(secret))
	return h[:]
}

// CreateUser registers a user.
func (s *Service) CreateUser(ctx context.Context, name string, permissions []string) (User, error) {
	name = strings.TrimSpace(name)
	if name == "" || len(name) > 200 {
		return User{}, apperr.Invalidf("user name must have 1 to 200 characters")
	}
	return s.store.CreateUser(ctx, User{ID: uuid.Must(uuid.NewV7()), Name: name, Permissions: permissions})
}

// IssueToken creates a token and returns its secret, which cannot be read again.
func (s *Service) IssueToken(ctx context.Context, user uuid.UUID, name string, scopes []Scope, ttl time.Duration) (Token, string, error) {
	for _, sc := range scopes {
		if !slices.Contains(AllScopes, sc) {
			return Token{}, "", apperr.Invalidf("unknown scope %q", sc)
		}
	}
	if len(scopes) == 0 {
		return Token{}, "", apperr.Invalidf("a token needs at least one scope")
	}
	t := Token{ID: uuid.Must(uuid.NewV7()), UserID: user, Name: name, Scopes: scopes}
	if ttl > 0 {
		at := time.Now().Add(ttl)
		t.ExpiresAt = &at
	}
	secret, hash := NewSecret(UserTokenPrefix)
	t, err := s.store.CreateToken(ctx, t, hash)
	return t, secret, err
}

// Authenticate resolves a bearer token.
func (s *Service) Authenticate(ctx context.Context, secret string) (Caller, error) {
	if !strings.HasPrefix(secret, UserTokenPrefix) {
		return Caller{}, apperr.ErrUnauthorized
	}
	c, err := s.store.CallerByTokenHash(ctx, HashSecret(secret))
	if errors.Is(err, apperr.ErrNotFound) {
		return Caller{}, apperr.ErrUnauthorized
	}
	return c, err
}
