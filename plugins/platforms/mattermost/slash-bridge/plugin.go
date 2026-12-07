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

	// KV store key holding the JSON array of team IDs that have persisted commands.
	// OnActivate consults it to restore every team's registrations after a server
	// restart (the per-team KV blobs alone are not enumerable).
	kvTeamsKey = "teams"

	// Header used by Hermes to authenticate API calls.
	// The value must be a valid Mattermost personal access token or bot token.
	authHeader = "Authorization"

	// pluginID must match "id" in plugin.json; it scopes the plugin's own settings
	// blob inside the GetPluginConfig map.
	pluginID = "com.hermes-agent.slash-bridge"
)

// Configuration mirrors the settings_schema in plugin.json.
type Configuration struct {
	// AllowedBotUserIDs is a comma-separated list of Mattermost user IDs permitted
	// to register/deregister commands. Empty means: any authenticated caller that
	// is a member of the target team (Mattermost's own native rule for custom
	// slash commands). Set it to lock registration down to specific Hermes bots.
	AllowedBotUserIDs string `json:"AllowedBotUserIDs"`
}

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

	// mu guards in-memory command registry (mirrors KV store) and allowed.
	mu sync.RWMutex
	// commands maps teamID -> trigger -> CommandRegistration.
	commands map[string]map[string]CommandRegistration
	// teams is the set of team IDs with persisted commands (mirrors kvTeamsKey).
	teams map[string]bool
	// allowed is the parsed AllowedBotUserIDs set (nil/empty = team-membership rule only).
	allowed map[string]bool
	// cfgBroken marks a failed settings load: the LAST known-good allowlist stays in force
	// and (de)registration is refused until a load succeeds — a settings-reload error must
	// never silently weaken an admin's bot lock to the team-membership fallback.
	cfgBroken bool
}

// OnConfigurationChange parses the plugin settings (System Console -> Plugins ->
// Hermes Slash Bridge). The environment calls it at activation and on every save.
func (p *Plugin) OnConfigurationChange() error {
	// LoadPluginConfiguration is the canonical reader for a plugin's own settings
	// (keyed by setting name under PluginSettings.Plugins[id]); hand-parsing the flat
	// GetPluginConfig() map depends on a key shape this repo cannot verify.
	var cfg Configuration
	if err := p.API.LoadPluginConfiguration(&cfg); err != nil {
		// Fail CLOSED: keep the last known-good allowlist and refuse (de)registration
		// until a load succeeds — never replace an admin's bot lock with an empty map.
		p.API.LogError("hermes-bridge: settings load failed — keeping previous allowlist; command management locked until it succeeds",
			"err", err.Error())
		p.mu.Lock()
		p.cfgBroken = true
		p.mu.Unlock()
		return err
	}
	allowed := make(map[string]bool)
	for _, id := range strings.Split(cfg.AllowedBotUserIDs, ",") {
		if id = strings.TrimSpace(id); id != "" {
			allowed[id] = true
		}
	}
	p.mu.Lock()
	p.allowed = allowed
	p.cfgBroken = false
	p.mu.Unlock()
	if len(allowed) > 0 {
		p.API.LogInfo("hermes-bridge: bot allowlist ACTIVE — only listed users may (de)register commands",
			"entries", len(allowed))
	} else {
		p.API.LogInfo("hermes-bridge: AllowedBotUserIDs unset — (de)registration falls back to team membership")
	}
	return nil
}

// OnActivate initializes the in-memory registry (Plugin{} starts zero-valued: assigning
// into a nil map panics, so the first /register would take down the request without this)
// and restores every team's persisted registrations, honouring the README's durability
// promise across server restarts.
func (p *Plugin) OnActivate() error {
	p.mu.Lock()
	if p.commands == nil {
		p.commands = make(map[string]map[string]CommandRegistration)
	}
	if p.teams == nil {
		p.teams = make(map[string]bool)
	}
	p.mu.Unlock()

	var teamIDs []string
	if data, appErr := p.API.KVGet(kvTeamsKey); appErr == nil && len(data) > 0 {
		if err := json.Unmarshal(data, &teamIDs); err != nil {
			p.API.LogError("hermes-bridge: unreadable teams index", "err", err.Error())
		}
	}
	for _, teamID := range teamIDs {
		p.mu.Lock()
		p.teams[teamID] = true
		p.mu.Unlock()
		if err := p.loadAndRegisterForTeam(teamID); err != nil {
			p.API.LogError("hermes-bridge: restore failed", "team_id", teamID, "err", err.Error())
		}
	}
	return nil
}

// allowManage gates command (de)registration. Mattermost injects Mattermost-User-Id
// for token-authenticated requests, so callerID is the server's own statement of who
// holds the token — identity never comes from the body. Exactly one rule decides:
//
//   - AllowedBotUserIDs configured: the list alone decides (admin-explicit bot lock;
//     this also covers a DM-only bot registering via an explicit team id).
//   - Unconfigured: Mattermost's native rule for custom slash commands — the caller
//     must be a member of the target team. This is what stops cross-team command
//     hijacking and autocomplete spam by accounts with no business in the team.
func (p *Plugin) allowManage(callerID, teamID string) error {
	p.mu.RLock()
	allowed, broken := p.allowed, p.cfgBroken
	p.mu.RUnlock()
	if broken {
		return fmt.Errorf("plugin settings unreadable — command management is locked until the next successful load")
	}
	if len(allowed) > 0 {
		if allowed[callerID] {
			return nil
		}
		return fmt.Errorf("caller is not in the plugin's AllowedBotUserIDs allowlist")
	}
	if _, appErr := p.API.GetTeamMember(teamID, callerID); appErr != nil {
		return fmt.Errorf("caller is not a member of team %s", teamID)
	}
	return nil
}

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

		if err := p.allowManage(callerUserID, cmd.TeamID); err != nil {
			p.API.LogError("hermes-bridge: registration denied",
				"user_id", callerUserID, "team_id", cmd.TeamID,
				"trigger", cmd.Trigger, "reason", err.Error())
			skipped = append(skipped, cmd.Trigger)
			continue
		}

		// Ownership conflict: taking over a trigger another user registered would move it
		// (and deregistration authority) to the newcomer. Refuse; an allowlisted bot may
		// reassert a squatted trigger — that list is the admin's override.
		if reason := p.registerConflict(cmd.TeamID, cmd.Trigger, callerUserID); reason != "" {
			p.API.LogError("hermes-bridge: registration conflict",
				"user_id", callerUserID, "team_id", cmd.TeamID,
				"trigger", cmd.Trigger, "reason", reason)
			skipped = append(skipped, cmd.Trigger)
			continue
		}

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

	if err := p.allowManage(callerUserID, req.TeamID); err != nil {
		p.API.LogError("hermes-bridge: deregistration denied",
			"user_id", callerUserID, "team_id", req.TeamID, "reason", err.Error())
		http.Error(w, "forbidden: "+err.Error(), http.StatusForbidden)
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

	// A team whose last command was just removed leaves the restore index.
	p.mu.Lock()
	empty := len(p.commands[req.TeamID]) == 0
	if empty {
		delete(p.teams, req.TeamID)
	}
	p.mu.Unlock()
	if empty {
		p.API.KVDelete(kvPrefixCmds + req.TeamID) //nolint:errcheck
	}
	if err := p.persistTeamsIndex(); err != nil {
		p.API.LogError("hermes-bridge: failed to persist teams index", "err", err.Error())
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

// registerConflict returns a non-empty reason when registering `trigger` for callerID
// would overwrite an entry owned by someone else. The same owner may always refresh
// (idempotent re-registration and the KV restore path); a caller named in the explicit
// AllowedBotUserIDs may always reassert — that list is how the Hermes bot reclaims a
// trigger someone else registered first. Entries with no recorded owner (pre-ownership
// legacy) are adoptable. "" means proceed.
func (p *Plugin) registerConflict(teamID, trigger, callerID string) string {
	p.mu.RLock()
	defer p.mu.RUnlock()
	existing, ok := p.commands[teamID][trigger]
	switch {
	case !ok || existing.OwnerUserID == "" || existing.OwnerUserID == callerID:
		return ""
	case p.allowed[callerID]:
		return ""
	default:
		return "trigger is already registered by another user; ask them to deregister it, or add the bot to AllowedBotUserIDs"
	}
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
	if p.teams == nil {
		p.teams = make(map[string]bool)
	}
	p.teams[cmd.TeamID] = true
	p.mu.Unlock()

	if err := p.persistTeam(cmd.TeamID); err != nil {
		return err
	}
	return p.persistTeamsIndex()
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

// persistTeamsIndex writes the kvTeamsKey blob that OnActivate consults to restore
// registrations. The per-team KV values are not enumerable, so this index is what
// makes persistence actually survive a restart.
func (p *Plugin) persistTeamsIndex() error {
	p.mu.RLock()
	ids := make([]string, 0, len(p.teams))
	for t := range p.teams {
		ids = append(ids, t)
	}
	p.mu.RUnlock()

	data, err := json.Marshal(ids)
	if err != nil {
		return fmt.Errorf("marshal teams: %w", err)
	}
	if appErr := p.API.KVSet(kvTeamsKey, data); appErr != nil {
		return fmt.Errorf("KVSet teams: %s", appErr.Error())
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
