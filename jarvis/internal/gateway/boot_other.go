//go:build !linux && !darwin

package gateway

// bootID is unknown here, so the result of a restart stays unknown instead of being guessed.
func bootID() string { return "" }
