package main

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/devices"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/repository/postgres"
	"github.com/gustavoz65/hermes-agent/jarvis/migrations"
)

// withStore runs f on the database named by DATABASE_URL. Administration needs no API and no LLM
// configuration.
func withStore(ctx context.Context, env environment, f func(*postgres.Store) error) error {
	url, _ := env.lookup("DATABASE_URL")
	if url == "" {
		return errors.New("DATABASE_URL is required")
	}
	pool, err := postgres.Open(ctx, url, 2)
	if err != nil {
		return err
	}
	defer pool.Close()
	return f(postgres.New(pool))
}

func migrate(ctx context.Context, env environment, _ []string) error {
	return withStore(ctx, env, func(s *postgres.Store) error {
		applied, err := postgres.Migrate(ctx, s.Pool(), migrations.FS)
		for _, name := range applied {
			fmt.Fprintln(env.out, "applied", name)
		}
		if err != nil {
			return err
		}
		if len(applied) == 0 {
			fmt.Fprintln(env.out, "the schema is up to date")
		}
		switch on, err := s.EnsureVector(ctx); {
		case err != nil:
			fmt.Fprintln(env.err, "semantic memory search is unavailable:", err)
		case !on:
			fmt.Fprintln(env.out, "the server has no pgvector; memory search is textual only")
		}
		return nil
	})
}

func userCreate(ctx context.Context, env environment, args []string) error {
	f := newFlags(env, "user create")
	name := f.String("name", "", "user name")
	perms := f.String("permissions", strings.Join(permissions.Defaults(), ","), "comma-separated tool permissions")
	if err := f.Parse(args); err != nil {
		return err
	}
	list, err := parsePermissions(*perms)
	if err != nil {
		return err
	}
	return withStore(ctx, env, func(s *postgres.Store) error {
		u, err := identity.NewService(s).CreateUser(ctx, *name, list)
		if err == nil {
			fmt.Fprintln(env.out, u.ID)
		}
		return err
	})
}

func userList(ctx context.Context, env environment, _ []string) error {
	return withStore(ctx, env, func(s *postgres.Store) error {
		users, err := s.Users(ctx)
		for _, u := range users {
			fmt.Fprintf(env.out, "%s\t%s\t%s\n", u.ID, u.Name, strings.Join(u.Permissions, ","))
		}
		return err
	})
}

func userPermit(ctx context.Context, env environment, args []string) error {
	f := newFlags(env, "user permit")
	user := f.String("user", "", "user ID")
	perms := f.String("permissions", "", "comma-separated tool permissions")
	if err := f.Parse(args); err != nil {
		return err
	}
	id, err := uuid.Parse(*user)
	if err != nil {
		return errors.New("-user must be a user ID")
	}
	list, err := parsePermissions(*perms)
	if err != nil {
		return err
	}
	return withStore(ctx, env, func(s *postgres.Store) error { return s.SetUserPermissions(ctx, id, list) })
}

func parsePermissions(s string) ([]string, error) {
	out := []string{}
	for item := range strings.SplitSeq(s, ",") {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		if !permissions.Known(item) {
			return nil, fmt.Errorf("unknown permission %q; known: %s", item, strings.Join(permissions.All(), ", "))
		}
		out = append(out, item)
	}
	return out, nil
}

func tokenIssue(ctx context.Context, env environment, args []string) error {
	f := newFlags(env, "token issue")
	user := f.String("user", "", "user ID")
	name := f.String("name", "cli", "label of the token")
	scopes := f.String("scopes", "agent,approvals,manage,admin", "comma-separated scopes")
	ttl := f.Duration("ttl", 90*24*time.Hour, "validity; 0 never expires")
	if err := f.Parse(args); err != nil {
		return err
	}
	id, err := uuid.Parse(*user)
	if err != nil {
		return errors.New("-user must be a user ID")
	}
	var list []identity.Scope
	for item := range strings.SplitSeq(*scopes, ",") {
		if item = strings.TrimSpace(item); item != "" {
			list = append(list, identity.Scope(item))
		}
	}
	return withStore(ctx, env, func(s *postgres.Store) error {
		t, secret, err := identity.NewService(s).IssueToken(ctx, id, *name, list, *ttl)
		if err != nil {
			return err
		}
		fmt.Fprintf(env.err, "token %s created; it is shown only now:\n", t.ID)
		fmt.Fprintln(env.out, secret)
		return nil
	})
}

func tokenRevoke(ctx context.Context, env environment, args []string) error {
	f := newFlags(env, "token revoke")
	token := f.String("id", "", "token ID")
	if err := f.Parse(args); err != nil {
		return err
	}
	id, err := uuid.Parse(*token)
	if err != nil {
		return errors.New("-id must be a token ID")
	}
	return withStore(ctx, env, func(s *postgres.Store) error { return s.RevokeToken(ctx, id) })
}

func gatewayAdd(ctx context.Context, env environment, args []string) error {
	f := newFlags(env, "gateway add")
	user := f.String("user", "", "user ID")
	name := f.String("name", "home", "name of the gateway")
	if err := f.Parse(args); err != nil {
		return err
	}
	id, err := uuid.Parse(*user)
	if err != nil {
		return errors.New("-user must be a user ID")
	}
	return withStore(ctx, env, func(s *postgres.Store) error {
		g, secret, err := (&devices.Service{Store: s}).AddGateway(ctx, id, *name)
		if err != nil {
			return err
		}
		fmt.Fprintf(env.err, "gateway %s created; its token is shown only now:\n", g.ID)
		fmt.Fprintln(env.out, secret)
		return nil
	})
}
