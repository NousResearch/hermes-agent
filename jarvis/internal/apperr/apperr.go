// Package apperr holds the error categories shared by the domain and translated at the edges.
package apperr

import (
	"errors"
	"fmt"
)

// Categories. Wrap them with Errorf-style helpers or compare with errors.Is.
var (
	ErrNotFound     = errors.New("not found")
	ErrConflict     = errors.New("conflict")
	ErrInvalid      = errors.New("invalid request")
	ErrUnauthorized = errors.New("unauthorized")
	ErrForbidden    = errors.New("forbidden")
	ErrRateLimited  = errors.New("rate limited")
	ErrUnavailable  = errors.New("temporarily unavailable")
	// ErrLeaseLost means another process owns the work now; the caller must stop writing.
	ErrLeaseLost = errors.New("lease lost")
)

type categorized struct {
	category error
	message  string
}

func (e *categorized) Error() string { return e.message }
func (e *categorized) Unwrap() error { return e.category }

// Invalidf reports input the caller can fix.
func Invalidf(format string, args ...any) error {
	return &categorized{ErrInvalid, fmt.Sprintf(format, args...)}
}

// Conflictf reports a request that is valid but clashes with the current state.
func Conflictf(format string, args ...any) error {
	return &categorized{ErrConflict, fmt.Sprintf(format, args...)}
}

// NotFoundf reports a missing resource, or one the caller may not know exists.
func NotFoundf(format string, args ...any) error {
	return &categorized{ErrNotFound, fmt.Sprintf(format, args...)}
}

// Unavailablef reports a temporary condition worth retrying later.
func Unavailablef(format string, args ...any) error {
	return &categorized{ErrUnavailable, fmt.Sprintf(format, args...)}
}

// Forbiddenf reports an authenticated caller without the required permission.
func Forbiddenf(format string, args ...any) error {
	return &categorized{ErrForbidden, fmt.Sprintf(format, args...)}
}
