// Package migrations embeds the SQL schema, applied in file name order.
package migrations

import "embed"

// FS holds the migration files. An applied file must never be edited; add a new one.
//
//go:embed *.sql
var FS embed.FS
