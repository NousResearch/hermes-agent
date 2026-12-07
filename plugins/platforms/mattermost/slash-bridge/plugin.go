package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"

	"github.com/mattermost/mattermost/server/public/model"
	"github.com/mattermost/mattermost/server/public/plugin"
)

const (
	// KV store key prefix for registered commands, stored per team.
	// Key format: "cmds_<teamID>" -> JSON array of CommandRegistration.
	kvPrefixCmds = "cmds_"

	// Header used by Hermes to authenticate API calls.
	// The value must be a valid Mattermost personal access token or bot token.
	authHeader = "Authorization"
)

// CommandRegistration holds the data for a single slash command registered by a Hermes instance.
type CommandRegistration struct {
	Trigger      string `json:"trigger"`
	DisplayName  string `json:"display_name"`
	Description  string `json:"description"`
	AutoComplete bool   `json:"auto_complete"`
	Hint         string `json:"hint"`
	TeamID       string `json:"team_id"`
	// OwnerUserID is the bot user ID that registered this command.
	// Used to scope deregistration so bots can only remove their own commands.
	OwnerUserID string `json:"owner_user_id"`
}

// RegisterRequest is the body sent by Hermes to register one or more commands.
type RegisterRequest struct {
	// Commands to register. All will be registered for the given TeamID.
	Commands []CommandRegistration `json:"commands"`
}

// DeregisterRequest is the body sent by Hermes to remove its commands.
type DeregisterRequest struct {
	// Triggers to remove. Only commands owned by the calling bot will be removed.
	Triggers []string `json:"triggers"`
	// TeamID scopes the removal.
	TeamID string `json:"team_id"`
}

// Plugin implements the Mattermost plugin interface.
type Plugin struct {
	plugin.MattermostPlugin

	// mu guards in-memory command registry (mirrors KV store).
	mu sync.RWMutex
	// commands maps teamID -> trigger -> CommandRegistration.
	commands map[string]map[string]CommandRegistration
}

// OnActivate is called when the plugin starts. Load persisted commands and
// re-register them with Mattermost.
func (p *Plugin) OnActivate() error {
	p.commands = make(map[string]map[string]CommandRegistration)

	// Load all teams and restore any persisted command registrations.
	teams, appErr := p.API.GetTeams()
	if appErr != nil {
		p.API.LogError("hermes-bridge: failed to load teams on activate", "err", appErr.Error())
		return nil // non-fatal: commands will be re-registered when Hermes reconnects
	}

	for _, team := range teams {
		if err := p.loadAndRegisterForTeam(team.Id); err != nil {
			p.API.LogError("hermes-bridge: failed to restore commands for team",
				"team_id", team.Id, "err", err.Error())
		}
	}

	p.API.LogInfo("hermes-bridge: activated")
	return nil
}

// OnDeactivate cleans up. We do NOT unregister commands from Mattermost here
// because deactivation may be temporary (e.g. plugin update). Commands persist
// in the KV store and are restored on next activation.
func (p *Plugin) OnDeactivate() error {
	p.API.LogInfo("hermes-bridge: deactivated")
	return nil
}

// ServeHTTP exposes the registration API consumed by Hermes at connect time.
//
// Routes:
//
//	POST /register   – register slash commands
//	POST /deregister – deregister slash commands
func (p *Plugin) ServeHTTP(_ *plugin.Context, w http.ResponseWriter, r *http.Request) {
	// All endpoints require authentication.
	userID, err := p.authenticate(r)
	if err != nil {
		http.Error(w, "Unauthorized", http.StatusUnauthorized)
		return
	}

	switch r.URL.Path {
	case "/register":
		p.handleRegister(w, r, userID)
	case "/deregister":
		p.handleDeregister(w, r, userID)
	default:
		http.NotFound(w, r)
	}
}

// authenticate validates the request by checking the Mattermost-User-Id header.
// Mattermost injects this header automatically for any request that carries a
// valid token (session token, personal access token, or bot token) in the
// Authorization header. If the header is present and non-empty, the request
// has already been authenticated by the Mattermost server.
func (p *Plugin) authenticate(r *http.Request) (string, error) {
	userID := r.Header.Get("Mattermost-User-Id")
	if userID == "" {
		return "", fmt.Errorf("unauthenticated request")
	}
	return userID, nil
}

// handleRegister processes POST /register.
func (p *Plugin) handleRegister(w http.ResponseWriter, r *http.Request, callerUserID string) {
	body, err := io.ReadAll(io.LimitReader(r.Body, 65536))
	if err != nil {
		http.Error(w, "failed to read body", http.StatusBadRequest)
		return
	}

	var req RegisterRequest
	if err := json.Unmarshal(body, &req); err != nil {
		http.Error(w, "invalid JSON", http.StatusBadRequest)
		return
	}

	if len(req.Commands) == 0 {
		http.Error(w, "no commands provided", http.StatusBadRequest)
		return
	}

	var registered []string
	var skipped []string

	for _, cmd := range req.Commands {
		if cmd.Trigger == "" || cmd.TeamID == "" {
			skipped = append(skipped, cmd.Trigger)
			continue
		}

		// Normalise trigger: strip leading slash if present.
		cmd.Trigger = strings.TrimPrefix(cmd.Trigger, "/")
		cmd.OwnerUserID = callerUserID

		if err := p.registerCommand(cmd); err != nil {
			p.API.LogError("hermes-bridge: failed to register command",
				"trigger", cmd.Trigger, "team_id", cmd.TeamID, "err", err.Error())
			skipped = append(skipped, cmd.Trigger)
			continue
		}

		registered = append(registered, cmd.Trigger)
	}

	p.API.LogInfo("hermes-bridge: commands registered",
		"user_id", callerUserID,
		"registered", strings.Join(registered, ","),
		"skipped", strings.Join(skipped, ","),
	)

	writeJSON(w, http.StatusOK, map[string]interface{}{
		"registered": registered,
		"skipped":    skipped,
	})
}

// handleDeregister processes POST /deregister.
func (p *Plugin) handleDeregister(w http.ResponseWriter, r *http.Request, callerUserID string) {
	body, err := io.ReadAll(io.LimitReader(r.Body, 16384))
	if err != nil {
		http.Error(w, "failed to read body", http.StatusBadRequest)
		return
	}

	var req DeregisterRequest
	if err := json.Unmarshal(body, &req); err != nil {
		http.Error(w, "invalid JSON", http.StatusBadRequest)
		return
	}

	if req.TeamID == "" {
		http.Error(w, "team_id required", http.StatusBadRequest)
		return
	}

	var removed []string
	var denied []string

	p.mu.Lock()
	teamCmds := p.commands[req.TeamID]
	for _, trigger := range req.Triggers {
		trigger = strings.TrimPrefix(trigger, "/")
		reg, ok := teamCmds[trigger]
		if !ok {
			continue
		}
		if reg.OwnerUserID != callerUserID {
			denied = append(denied, trigger)
			continue
		}
		delete(teamCmds, trigger)
		p.API.UnregisterCommand(req.TeamID, trigger) //nolint:errcheck
		removed = append(removed, trigger)
	}
	p.mu.Unlock()

	// Persist updated state.
	if err := p.persistTeam(req.TeamID); err != nil {
		p.API.LogError("hermes-bridge: failed to persist after deregister",
			"team_id", req.TeamID, "err", err.Error())
	}

	p.API.LogInfo("hermes-bridge: commands deregistered",
		"user_id", callerUserID,
		"removed", strings.Join(removed, ","),
		"denied", strings.Join(denied, ","),
	)

	writeJSON(w, http.StatusOK, map[string]interface{}{
		"removed": removed,
		"denied":  denied,
	})
}

// ExecuteCommand is called by Mattermost when a user invokes a registered slash command.
// We post the full command string as the invoking user so that any Hermes instance
// watching the channel on WebSocket picks it up as a normal message.
func (p *Plugin) ExecuteCommand(_ *plugin.Context, args *model.CommandArgs) (*model.CommandResponse, *model.AppError) {
	// args.Command contains the full string as typed, e.g. "/help" or "/model gpt4".
	// It already has the leading slash.
	message := strings.TrimSpace(args.Command)

	post := &model.Post{
		UserId:    args.UserId,
		ChannelId: args.ChannelId,
		Message:   message,
		RootId:    args.RootId,
	}

	if _, appErr := p.API.CreatePost(post); appErr != nil {
		p.API.LogError("hermes-bridge: failed to create post for command",
			"command", message,
			"user_id", args.UserId,
			"channel_id", args.ChannelId,
			"err", appErr.Error(),
		)
		return &model.CommandResponse{
			ResponseType: model.CommandResponseTypeEphemeral,
			Text:         "Failed to forward command to agent. Please try again.",
		}, nil
	}

	// Return an empty response. The post we just created IS the response.
	return &model.CommandResponse{}, nil
}

// registerCommand registers a single command with Mattermost and persists it.
func (p *Plugin) registerCommand(cmd CommandRegistration) error {
	mmCmd := &model.Command{
		TeamId:           cmd.TeamID,
		Trigger:          cmd.Trigger,
		DisplayName:      cmd.DisplayName,
		Description:      cmd.Description,
		AutoComplete:     cmd.AutoComplete,
		AutoCompleteHint: cmd.Hint,
		AutoCompleteDesc: cmd.Description,
	}

	if appErr := p.API.RegisterCommand(mmCmd); appErr != nil {
		return fmt.Errorf("RegisterCommand: %s", appErr.Error())
	}

	p.mu.Lock()
	if p.commands[cmd.TeamID] == nil {
		p.commands[cmd.TeamID] = make(map[string]CommandRegistration)
	}
	p.commands[cmd.TeamID][cmd.Trigger] = cmd
	p.mu.Unlock()

	return p.persistTeam(cmd.TeamID)
}

// persistTeam saves the current command registrations for a team to the KV store.
func (p *Plugin) persistTeam(teamID string) error {
	p.mu.RLock()
	cmds := make([]CommandRegistration, 0, len(p.commands[teamID]))
	for _, c := range p.commands[teamID] {
		cmds = append(cmds, c)
	}
	p.mu.RUnlock()

	data, err := json.Marshal(cmds)
	if err != nil {
		return fmt.Errorf("marshal: %w", err)
	}

	if appErr := p.API.KVSet(kvPrefixCmds+teamID, data); appErr != nil {
		return fmt.Errorf("KVSet: %s", appErr.Error())
	}

	return nil
}

// loadAndRegisterForTeam loads persisted commands for a team from the KV store
// and re-registers them with Mattermost.
func (p *Plugin) loadAndRegisterForTeam(teamID string) error {
	data, appErr := p.API.KVGet(kvPrefixCmds + teamID)
	if appErr != nil {
		return fmt.Errorf("KVGet: %s", appErr.Error())
	}
	if len(data) == 0 {
		return nil
	}

	var cmds []CommandRegistration
	if err := json.Unmarshal(data, &cmds); err != nil {
		return fmt.Errorf("unmarshal: %w", err)
	}

	for _, cmd := range cmds {
		mmCmd := &model.Command{
			TeamId:           cmd.TeamID,
			Trigger:          cmd.Trigger,
			DisplayName:      cmd.DisplayName,
			Description:      cmd.Description,
			AutoComplete:     cmd.AutoComplete,
			AutoCompleteHint: cmd.Hint,
			AutoCompleteDesc: cmd.Description,
		}
		if appErr := p.API.RegisterCommand(mmCmd); appErr != nil {
			p.API.LogError("hermes-bridge: failed to re-register command on activate",
				"trigger", cmd.Trigger, "team_id", teamID, "err", appErr.Error())
			continue
		}

		p.mu.Lock()
		if p.commands[teamID] == nil {
			p.commands[teamID] = make(map[string]CommandRegistration)
		}
		p.commands[teamID][cmd.Trigger] = cmd
		p.mu.Unlock()
	}

	return nil
}

// writeJSON is a convenience helper for JSON responses.
func writeJSON(w http.ResponseWriter, status int, v interface{}) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(v); err != nil {
		_ = err
	}
}

func main() {
	plugin.ClientMain(&Plugin{})
}