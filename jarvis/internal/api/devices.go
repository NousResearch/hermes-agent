package api

import (
	"context"
	"time"

	"github.com/go-kit/kit/endpoint"
	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/devices"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
)

// Operations of the device group, for users.
const (
	OpCreateGateway Operation = "create_gateway"
	OpListGateways  Operation = "list_gateways"
	OpRevokeGateway Operation = "revoke_gateway"
	OpListDevices   Operation = "list_devices"
	OpSendCommand   Operation = "send_device_command"
	OpListCommands  Operation = "list_device_commands"
	OpGetCommand    Operation = "get_device_command"
)

// Operations of the gateway protocol.
const (
	OpAnnounce      Operation = "gateway_announce"
	OpLease         Operation = "gateway_lease"
	OpStartCommand  Operation = "gateway_start"
	OpFinishCommand Operation = "gateway_finish"
)

func (s *Service) deviceOperations() map[Operation]binding {
	return map[Operation]binding{
		OpCreateGateway: {identity.ScopeManage, operation(s.createGateway)},
		OpListGateways:  {identity.ScopeAgent, operation(s.listGateways)},
		OpRevokeGateway: {identity.ScopeManage, operation(s.revokeGateway)},
		OpListDevices:   {identity.ScopeAgent, operation(s.listDevices)},
		OpSendCommand:   {identity.ScopeManage, operation(s.sendCommand)},
		OpListCommands:  {identity.ScopeAgent, operation(s.listCommands)},
		OpGetCommand:    {identity.ScopeAgent, operation(s.getCommand)},
	}
}

// CreateGatewayRequest names a new gateway.
type CreateGatewayRequest struct {
	Name string `json:"name"`
}

// CreatedGateway carries the only copy of the gateway's token.
type CreatedGateway struct {
	devices.Gateway
	Token string `json:"token"`
}

func (s *Service) createGateway(ctx context.Context, c identity.Caller, r CreateGatewayRequest) (CreatedGateway, error) {
	g, token, err := s.Devices.AddGateway(ctx, c.User.ID, r.Name)
	return CreatedGateway{g, token}, err
}

func (s *Service) listGateways(ctx context.Context, c identity.Caller, _ Empty) (List[devices.Gateway], error) {
	return list(s.Devices.Store.Gateways(ctx, c.User.ID))
}

func (s *Service) revokeGateway(ctx context.Context, c identity.Caller, r ByID) (Empty, error) {
	return Empty{}, s.Devices.Store.RevokeGateway(ctx, c.User.ID, r.ID)
}

func (s *Service) listDevices(ctx context.Context, c identity.Caller, _ Empty) (List[devices.Device], error) {
	return list(s.Devices.Store.Devices(ctx, c.User.ID))
}

// CommandRequest asks a device for an action, on the authority of the user.
type CommandRequest struct {
	IdempotencyKey string         `header:"Idempotency-Key" json:"-"`
	Device         string         `json:"device"`
	Action         devices.Action `json:"action"`
}

func (s *Service) sendCommand(ctx context.Context, c identity.Caller, r CommandRequest) (devices.Command, error) {
	if err := s.checkRunning(ctx); err != nil {
		return devices.Command{}, err
	}
	if len(r.IdempotencyKey) > 200 {
		return devices.Command{}, apperr.Invalidf("the idempotency key has at most 200 characters")
	}
	if r.IdempotencyKey == "" {
		r.IdempotencyKey = uuid.NewString()
	}
	return s.Devices.Send(ctx, c.User.ID, r.Device, r.Action, "api:"+r.IdempotencyKey)
}

// CommandQuery limits a list of commands.
type CommandQuery struct {
	Limit int `query:"limit" json:"-"`
}

func (s *Service) listCommands(ctx context.Context, c identity.Caller, r CommandQuery) (List[devices.Command], error) {
	return list(s.Devices.Store.Commands(ctx, c.User.ID, limitOr(r.Limit, 50, 200)))
}

func (s *Service) getCommand(ctx context.Context, c identity.Caller, r ByID) (devices.Command, error) {
	return s.Devices.Store.Command(ctx, c.User.ID, r.ID)
}

type gatewayKey struct{}

// WithGateway stores the authenticated gateway.
func WithGateway(ctx context.Context, g devices.Gateway) context.Context {
	return context.WithValue(ctx, gatewayKey{}, g)
}

func gatewayOperation[Req, Resp any](f func(context.Context, devices.Gateway, Req) (Resp, error)) endpoint.Endpoint {
	return func(ctx context.Context, request any) (any, error) {
		g, ok := ctx.Value(gatewayKey{}).(devices.Gateway)
		if !ok {
			return nil, apperr.ErrUnauthorized
		}
		req, ok := request.(Req)
		if !ok {
			return nil, apperr.Invalidf("unexpected request type %T", request)
		}
		return f(ctx, g, req)
	}
}

func limitPerGateway(l *Limiter) endpoint.Middleware {
	return func(next endpoint.Endpoint) endpoint.Endpoint {
		return func(ctx context.Context, request any) (any, error) {
			if g, ok := ctx.Value(gatewayKey{}).(devices.Gateway); ok && !l.Allow("gateway:"+g.ID.String()) {
				return nil, apperr.ErrRateLimited
			}
			return next(ctx, request)
		}
	}
}

func (s *Service) gatewayOperations() map[Operation]endpoint.Endpoint {
	return map[Operation]endpoint.Endpoint{
		OpAnnounce:      gatewayOperation(s.announce),
		OpLease:         gatewayOperation(s.lease),
		OpStartCommand:  gatewayOperation(s.startCommand),
		OpFinishCommand: gatewayOperation(s.finishCommand),
	}
}

func (s *Service) announce(ctx context.Context, g devices.Gateway, r devices.Announcement) (Empty, error) {
	return Empty{}, s.Devices.Announce(ctx, g, r)
}

// LeaseRequest waits up to WaitSeconds for a command.
type LeaseRequest struct {
	Instance    string `json:"instance_id"`
	WaitSeconds int    `json:"wait_seconds"`
}

func (s *Service) lease(ctx context.Context, g devices.Gateway, r LeaseRequest) (*devices.Lease, error) {
	return s.Devices.Lease(ctx, g, r.Instance, time.Duration(r.WaitSeconds)*time.Second)
}

// StartRequest says the gateway is about to act.
type StartRequest struct {
	ID    uuid.UUID `path:"id" json:"-"`
	Token int64     `json:"token"`
}

func (s *Service) startCommand(ctx context.Context, g devices.Gateway, r StartRequest) (Empty, error) {
	return Empty{}, s.Devices.Start(ctx, g, r.ID, r.Token)
}

// FinishRequest brings the observed result.
type FinishRequest struct {
	StartRequest
	devices.Report
}

func (s *Service) finishCommand(ctx context.Context, g devices.Gateway, r FinishRequest) (Empty, error) {
	return Empty{}, s.Devices.Finish(ctx, g, r.ID, r.Token, r.Report)
}
