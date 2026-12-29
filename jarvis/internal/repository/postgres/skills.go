package postgres

import (
	"context"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/skills"
)

const (
	skillFrom = ` FROM skill_versions v JOIN skills k ON k.id = v.skill_id `
	skillCols = `v.skill_id, k.name, v.version, v.description, v.content, v.origin, v.status, v.reason, v.created_at, v.decided_at`
)

func scanSkill(row pgx.CollectableRow) (skills.Version, error) {
	var v skills.Version
	err := row.Scan(&v.SkillID, &v.Name, &v.Number, &v.Description, &v.Content, &v.Origin, &v.Status, &v.Reason, &v.CreatedAt, &v.DecidedAt)
	return v, err
}

// ActiveSkills implements skills.Store.
func (s *Store) ActiveSkills(ctx context.Context, user uuid.UUID) ([]skills.Version, error) {
	return many(ctx, s.pool, "skills", scanSkill, `SELECT `+skillCols+skillFrom+`WHERE k.user_id = $1 AND v.status = 'active' ORDER BY k.name`, user)
}

// ActiveSkill implements skills.Store.
func (s *Store) ActiveSkill(ctx context.Context, user uuid.UUID, name string) (skills.Version, error) {
	return one(ctx, s.pool, "skill", scanSkill, `SELECT `+skillCols+skillFrom+`WHERE k.user_id = $1 AND k.name = $2 AND v.status = 'active'`, user, name)
}

// SkillVersions implements skills.Store. The content is left out of lists.
func (s *Store) SkillVersions(ctx context.Context, user uuid.UUID, status skills.Status) ([]skills.Version, error) {
	return many(ctx, s.pool, "skills", scanSkill, `SELECT v.skill_id, k.name, v.version, v.description, '', v.origin, v.status, v.reason, v.created_at, v.decided_at`+skillFrom+
		`WHERE k.user_id = $1 AND ($2 = '' OR v.status = $2) ORDER BY k.name, v.version DESC`, user, status)
}

// SkillVersion implements skills.Store.
func (s *Store) SkillVersion(ctx context.Context, user, skill uuid.UUID, version int) (skills.Version, error) {
	return one(ctx, s.pool, "skill version", scanSkill, `SELECT `+skillCols+skillFrom+`WHERE k.user_id = $1 AND k.id = $2 AND v.version = $3`, user, skill, version)
}

// AddSkillVersion implements skills.Store.
func (s *Store) AddSkillVersion(ctx context.Context, user uuid.UUID, v skills.Version) (skills.Version, error) {
	var out skills.Version
	err := s.tx(ctx, func(tx pgx.Tx) error {
		// The upsert also locks the skill, so concurrent versions get different numbers.
		id, err := one(ctx, tx, "skill", pgx.RowTo[uuid.UUID], `INSERT INTO skills (id, user_id, name) VALUES ($1, $2, $3)
			ON CONFLICT (user_id, name) DO UPDATE SET name = excluded.name RETURNING id`, uuid.Must(uuid.NewV7()), user, v.Name)
		if err != nil {
			return err
		}
		var number int
		if err := tx.QueryRow(ctx, `SELECT coalesce(max(version), 0) + 1 FROM skill_versions WHERE skill_id = $1`, id).Scan(&number); err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `INSERT INTO skill_versions (skill_id, version, description, content, origin, status, reason) VALUES ($1, $2, $3, $4, $5, 'draft', $6)`,
			id, number, clean(v.Description), clean(v.Content), v.Origin, clean(v.Reason)); err != nil {
			return err
		}
		if v.Status == skills.Active {
			if err := activate(ctx, tx, id, number); err != nil {
				return err
			}
			if err := audit(ctx, tx, user, "user", "skill_active", v.Name, map[string]any{"version": number}); err != nil {
				return err
			}
		}
		out, err = one(ctx, tx, "skill version", scanSkill, `SELECT `+skillCols+skillFrom+`WHERE k.id = $1 AND v.version = $2`, id, number)
		return err
	})
	return out, err
}

func activate(ctx context.Context, tx pgx.Tx, skill uuid.UUID, version int) error {
	for _, sql := range []string{
		`UPDATE skill_versions SET status = 'retired' WHERE skill_id = $1 AND version <> $2 AND status = 'active'`,
		`UPDATE skill_versions SET status = 'active', decided_at = now() WHERE skill_id = $1 AND version = $2`,
		`UPDATE skills SET active_version = $2 WHERE id = $1`,
	} {
		if _, err := tx.Exec(ctx, sql, skill, version); err != nil {
			return err
		}
	}
	return nil
}

// DecideSkillVersion implements skills.Store. A retired version can be activated again.
func (s *Store) DecideSkillVersion(ctx context.Context, user, skill uuid.UUID, version int, to skills.Status) (skills.Version, error) {
	var out skills.Version
	err := s.tx(ctx, func(tx pgx.Tx) error {
		if _, err := one(ctx, tx, "skill", pgx.RowTo[uuid.UUID], `SELECT id FROM skills WHERE id = $1 AND user_id = $2 FOR UPDATE`, skill, user); err != nil {
			return err
		}
		v, err := one(ctx, tx, "skill version", scanSkill, `SELECT `+skillCols+skillFrom+`WHERE k.id = $1 AND v.version = $2`, skill, version)
		if err != nil {
			return err
		}
		if v.Status != skills.Draft && (v.Status != skills.Retired || to != skills.Active) {
			return apperr.Conflictf("this version is %s", v.Status)
		}
		if to == skills.Active {
			err = activate(ctx, tx, skill, version)
		} else {
			_, err = tx.Exec(ctx, `UPDATE skill_versions SET status = $3, decided_at = now() WHERE skill_id = $1 AND version = $2`, skill, version, to)
		}
		if err != nil {
			return err
		}
		if err := audit(ctx, tx, user, "user", "skill_"+string(to), v.Name, map[string]any{"version": version}); err != nil {
			return err
		}
		out, err = one(ctx, tx, "skill version", scanSkill, `SELECT `+skillCols+skillFrom+`WHERE k.id = $1 AND v.version = $2`, skill, version)
		return err
	})
	return out, err
}

// RetireSkill implements skills.Store.
func (s *Store) RetireSkill(ctx context.Context, user, skill uuid.UUID) error {
	return s.tx(ctx, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `UPDATE skills SET active_version = NULL WHERE id = $1 AND user_id = $2 AND active_version IS NOT NULL`, skill, user)
		if err := mustAffect(tag, err, apperr.NotFoundf("active skill not found")); err != nil {
			return err
		}
		_, err = tx.Exec(ctx, `UPDATE skill_versions SET status = 'retired', decided_at = now() WHERE skill_id = $1 AND status = 'active'`, skill)
		return err
	})
}

// CancelChildren asks the subagents of a run to stop.
func (s *Store) CancelChildren(ctx context.Context, parent uuid.UUID) error {
	_, err := s.pool.Exec(ctx, `UPDATE runs SET cancel_requested = true WHERE parent_run_id = $1 AND status IN ('queued', 'running', 'waiting_approval')`, parent)
	return err
}
