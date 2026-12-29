package postgres

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/memory"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools/session"
)

const memoryCols = `m.id, m.user_id, m.kind, m.content, m.origin, m.confirmed_at, m.created_at, m.updated_at`

func scanMemory(row pgx.CollectableRow) (memory.Memory, error) {
	var m memory.Memory
	err := row.Scan(&m.ID, &m.UserID, &m.Kind, &m.Content, &m.Origin, &m.ConfirmedAt, &m.CreatedAt, &m.UpdatedAt)
	return m, err
}

func kindStrings(kinds []memory.Kind) []string {
	out := make([]string, len(kinds))
	for i, k := range kinds {
		out[i] = string(k)
	}
	return out
}

// Memories implements memory.Store. No kinds means all.
func (s *Store) Memories(ctx context.Context, user uuid.UUID, kinds ...memory.Kind) ([]memory.Memory, error) {
	return memories(ctx, s.pool, user, kinds)
}

func memories(ctx context.Context, q querier, user uuid.UUID, kinds []memory.Kind) ([]memory.Memory, error) {
	return many(ctx, q, "memories", scanMemory, `SELECT `+memoryCols+` FROM memories m WHERE m.user_id = $1
		AND (cardinality($2::text[]) = 0 OR m.kind = ANY($2)) ORDER BY m.created_at, m.id`, user, kindStrings(kinds))
}

// UpdateMemories implements memory.Store. Locking the user serialises batches, so budgets hold.
func (s *Store) UpdateMemories(ctx context.Context, user uuid.UUID, edit func([]memory.Memory) ([]memory.Memory, []uuid.UUID, error)) error {
	return s.tx(ctx, func(tx pgx.Tx) error {
		if _, err := one(ctx, tx, "user", pgx.RowTo[uuid.UUID], `SELECT id FROM users WHERE id = $1 FOR UPDATE`, user); err != nil {
			return err
		}
		current, err := memories(ctx, tx, user, nil)
		if err != nil {
			return err
		}
		save, remove, err := edit(current)
		if err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `DELETE FROM memories WHERE user_id = $1 AND id = ANY($2)`, user, remove); err != nil {
			return err
		}
		for i := range save {
			m := &save[i]
			if *m, err = one(ctx, tx, "memory", scanMemory, `INSERT INTO memories AS m (id, user_id, kind, content, origin, confirmed_at) VALUES ($1, $2, $3, $4, $5, $6)
				ON CONFLICT (id) DO UPDATE SET content = excluded.content, origin = excluded.origin, confirmed_at = excluded.confirmed_at, updated_at = now()
				RETURNING `+memoryCols, m.ID, user, m.Kind, clean(m.Content), m.Origin, m.ConfirmedAt); err != nil {
				return err
			}
		}
		return nil
	})
}

// ConfirmMemory implements memory.Store.
func (s *Store) ConfirmMemory(ctx context.Context, user, id uuid.UUID) (memory.Memory, error) {
	return one(ctx, s.pool, "memory", scanMemory, `UPDATE memories m SET confirmed_at = coalesce(m.confirmed_at, now()) WHERE m.id = $1 AND m.user_id = $2 RETURNING `+memoryCols, id, user)
}

// anyOf builds a query that matches any term. Longer terms also match as prefixes, since the index
// does no stemming. Terms hold only letters and digits.
func anyOf(terms []string) string {
	parts := make([]string, len(terms))
	for i, t := range terms {
		parts[i] = t
		if utf8.RuneCountInString(t) > 3 {
			parts[i] += ":*"
		}
	}
	return strings.Join(parts, " | ")
}

// SearchMemories implements memory.Store.
func (s *Store) SearchMemories(ctx context.Context, user uuid.UUID, kinds []memory.Kind, terms []string, limit int) ([]memory.Memory, error) {
	return many(ctx, s.pool, "memories", scanMemory, `SELECT `+memoryCols+` FROM memories m, to_tsquery('simple', $3) q
		WHERE m.user_id = $1 AND m.kind = ANY($2) AND m.search @@ q ORDER BY ts_rank(m.search, q) DESC, m.updated_at DESC LIMIT $4`,
		user, kindStrings(kinds), anyOf(terms), limit)
}

// EnsureVector enables semantic search when the server offers pgvector. It is not a versioned
// migration because not every PostgreSQL has the extension, and the rest works without it.
func (s *Store) EnsureVector(ctx context.Context) (bool, error) {
	if on, err := s.HasVector(ctx); err != nil || on {
		return on, err
	}
	var available bool
	if err := s.pool.QueryRow(ctx, `SELECT EXISTS (SELECT FROM pg_available_extensions WHERE name = 'vector')`).Scan(&available); err != nil || !available {
		return false, err
	}
	err := s.tx(ctx, func(tx pgx.Tx) error {
		// The lock keeps two starting processes from creating the extension at once.
		_, err := tx.Exec(ctx, `SELECT pg_advisory_xact_lock(727401)`)
		if err == nil {
			_, err = tx.Exec(ctx, `CREATE EXTENSION IF NOT EXISTS vector`)
		}
		if err == nil {
			_, err = tx.Exec(ctx, `CREATE TABLE IF NOT EXISTS memory_embeddings (
				memory_id  uuid NOT NULL REFERENCES memories (id) ON DELETE CASCADE,
				model      text NOT NULL,
				digest     text NOT NULL, -- md5 of the text the vector was computed from
				embedding  vector NOT NULL,
				created_at timestamptz NOT NULL DEFAULT now(),
				PRIMARY KEY (memory_id, model))`)
		}
		return err
	})
	if err != nil {
		return false, fmt.Errorf("enable pgvector: %w", err)
	}
	return true, nil
}

// HasVector reports whether semantic search is ready.
func (s *Store) HasVector(ctx context.Context) (bool, error) {
	var on bool
	err := s.pool.QueryRow(ctx, `SELECT to_regclass('memory_embeddings') IS NOT NULL`).Scan(&on)
	return on, err
}

func vectorText(v []float32) string {
	b := []byte{'['}
	for i, f := range v {
		if i > 0 {
			b = append(b, ',')
		}
		b = strconv.AppendFloat(b, float64(f), 'g', -1, 32)
	}
	return string(append(b, ']'))
}

// maxCosineDistance cuts neighbours that are only the least distant of nothing relevant.
const maxCosineDistance = 0.65

// NearestMemories implements memory.VectorStore. The dimension check skips vectors of a model that
// changed its size under the same name.
func (s *Store) NearestMemories(ctx context.Context, user uuid.UUID, kinds []memory.Kind, model string, vector []float32, limit int) ([]memory.Memory, error) {
	return many(ctx, s.pool, "memories", scanMemory, `WITH near AS MATERIALIZED (
			SELECT m.id, e.embedding FROM memories m JOIN memory_embeddings e ON e.memory_id = m.id
			WHERE m.user_id = $1 AND m.kind = ANY($2) AND e.model = $3 AND e.digest = md5(m.content) AND vector_dims(e.embedding) = $5)
		SELECT `+memoryCols+` FROM near n JOIN memories m USING (id) WHERE n.embedding <=> $4::text::vector < $6
		ORDER BY n.embedding <=> $4::text::vector LIMIT $7`,
		user, kindStrings(kinds), model, vectorText(vector), len(vector), maxCosineDistance, limit)
}

// MissingEmbeddings implements memory.VectorStore.
func (s *Store) MissingEmbeddings(ctx context.Context, model string, limit int) ([]memory.Memory, error) {
	return many(ctx, s.pool, "memories", scanMemory, `SELECT `+memoryCols+` FROM memories m
		LEFT JOIN memory_embeddings e ON e.memory_id = m.id AND e.model = $1 WHERE e.digest IS DISTINCT FROM md5(m.content) ORDER BY m.updated_at LIMIT $2`, model, limit)
}

// SaveEmbeddings implements memory.VectorStore. The digest is of the text that was embedded, so a
// memory changed meanwhile is computed again.
func (s *Store) SaveEmbeddings(ctx context.Context, model string, list []memory.Memory, vectors [][]float32) error {
	b := &pgx.Batch{}
	for i, m := range list {
		b.Queue(`INSERT INTO memory_embeddings (memory_id, model, digest, embedding) SELECT id, $2, md5($3), $4::text::vector FROM memories WHERE id = $1
			ON CONFLICT (memory_id, model) DO UPDATE SET digest = excluded.digest, embedding = excluded.embedding, created_at = now()`, m.ID, model, m.Content, vectorText(vectors[i]))
	}
	return s.pool.SendBatch(ctx, b).Close()
}

// SearchMessages implements session.Store.
func (s *Store) SearchMessages(ctx context.Context, user uuid.UUID, except uuid.UUID, terms []string, limit int) ([]session.Hit, error) {
	return many(ctx, s.pool, "messages", func(row pgx.CollectableRow) (h session.Hit, err error) {
		err = row.Scan(&h.Session, &h.Title, &h.Role, &h.At, &h.Excerpt)
		return h, err
	}, `WITH hits AS (
			SELECT DISTINCT ON (m.session_id) m.session_id, m.role, m.created_at, m.content, ts_rank_cd(m.search, q, 1) AS rank
			FROM messages m JOIN sessions s ON s.id = m.session_id, to_tsquery('simple', $3) q
			WHERE s.user_id = $1 AND s.id <> $2 AND s.kind <> 'subagent' AND m.search @@ q
			ORDER BY m.session_id, rank DESC)
		SELECT h.session_id, s.title, h.role, h.created_at, ts_headline('simple', immutable_unaccent(left(h.content, 100000)), to_tsquery('simple', $3), 'MaxFragments=2, MaxWords=60, MinWords=20, StartSel="", StopSel=""')
		FROM hits h JOIN sessions s ON s.id = h.session_id ORDER BY h.rank DESC, h.created_at DESC LIMIT $4`, user, except, anyOf(terms), limit)
}

// Plan implements session.Store.
func (s *Store) Plan(ctx context.Context, id uuid.UUID) ([]session.PlanItem, error) {
	var raw []byte
	err := s.pool.QueryRow(ctx, `SELECT items FROM session_plans WHERE session_id = $1`, id).Scan(&raw)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, nil
	}
	var items []session.PlanItem
	if err == nil {
		err = json.Unmarshal(raw, &items)
	}
	return items, err
}

// SavePlan implements session.Store.
func (s *Store) SavePlan(ctx context.Context, id uuid.UUID, items []session.PlanItem) error {
	raw, err := json.Marshal(items)
	if err != nil {
		return err
	}
	_, err = s.pool.Exec(ctx, `INSERT INTO session_plans (session_id, items) VALUES ($1, $2)
		ON CONFLICT (session_id) DO UPDATE SET items = excluded.items, updated_at = now()`, id, jsonText(raw))
	return translate(err)
}

// Prune deletes run events older than keep, of runs that ended. Transcripts and audit stay.
func (s *Store) Prune(ctx context.Context, keep time.Duration) (int64, error) {
	tag, err := s.pool.Exec(ctx, `DELETE FROM run_events e USING runs r WHERE r.id = e.run_id AND r.finished_at < now() - make_interval(secs => $1)`, keep.Seconds())
	return tag.RowsAffected(), err
}
