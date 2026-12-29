package http

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"reflect"
	"strconv"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/api"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/devices"
)

// decode builds a Req from the JSON body and from fields tagged `path:"x"`, `query:"x"` or `header:"x"`. Unknown
// JSON fields are errors, so a typo does not pass silently.
func decode[Req any](_ context.Context, r *http.Request) (any, error) {
	var req Req
	if r.Method != http.MethodGet && r.ContentLength != 0 {
		dec := json.NewDecoder(r.Body)
		dec.DisallowUnknownFields()
		if err := dec.Decode(&req); err != nil && !errors.Is(err, io.EOF) {
			var tooBig *http.MaxBytesError
			if errors.As(err, &tooBig) {
				return nil, apperr.Invalidf("request body is larger than %d bytes", tooBig.Limit)
			}
			return nil, apperr.Invalidf("invalid JSON body: %v", err)
		}
		if dec.More() {
			return nil, apperr.Invalidf("invalid JSON body: data after the first value")
		}
	}
	v := reflect.ValueOf(&req).Elem()
	if v.Kind() != reflect.Struct {
		return req, nil
	}
	return req, bindFields(v, r)
}

func bindFields(v reflect.Value, r *http.Request) error {
	for i := range v.NumField() {
		field := v.Type().Field(i)
		if field.Anonymous && field.Type.Kind() == reflect.Struct {
			if err := bindFields(v.Field(i), r); err != nil {
				return err
			}
			continue
		}
		var name, raw string
		if name = field.Tag.Get("path"); name != "" {
			raw = r.PathValue(name)
		} else if name = field.Tag.Get("query"); name != "" {
			raw = r.URL.Query().Get(name)
		} else if name = field.Tag.Get("header"); name != "" {
			raw = r.Header.Get(name)
		}
		if raw == "" {
			continue
		}
		if err := setField(v.Field(i), raw); err != nil {
			return apperr.Invalidf("parameter %q: %v", name, err)
		}
	}
	return nil
}

func setField(f reflect.Value, raw string) error {
	if f.Type() == reflect.TypeFor[uuid.UUID]() {
		id, err := uuid.Parse(raw)
		if err != nil {
			return errors.New("is not a UUID")
		}
		f.Set(reflect.ValueOf(id))
		return nil
	}
	switch f.Kind() {
	case reflect.String:
		f.SetString(raw)
	case reflect.Int, reflect.Int64:
		n, err := strconv.ParseInt(raw, 10, 64)
		if err != nil {
			return errors.New("is not an integer")
		}
		f.SetInt(n)
	case reflect.Bool:
		b, err := strconv.ParseBool(raw)
		if err != nil {
			return errors.New("is not true or false")
		}
		f.SetBool(b)
	default:
		return errors.New("has an unsupported type")
	}
	return nil
}

// encode writes a JSON response with the given status.
func encode(status int) func(context.Context, http.ResponseWriter, any) error {
	return func(_ context.Context, w http.ResponseWriter, response any) error {
		if _, empty := response.(api.Empty); empty {
			w.WriteHeader(status)
			return nil
		}
		return writeJSON(w, status, response)
	}
}

// encodeLease answers 204 when the gateway has nothing to do.
func encodeLease(ctx context.Context, w http.ResponseWriter, response any) error {
	if l, ok := response.(*devices.Lease); !ok || l == nil {
		return encode(http.StatusNoContent)(ctx, w, api.Empty{})
	}
	return encode(http.StatusOK)(ctx, w, response)
}

func writeJSON(w http.ResponseWriter, status int, v any) error {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	return json.NewEncoder(w).Encode(v)
}

var statusByCode = map[string]int{
	"invalid_request": http.StatusBadRequest,
	"unauthorized":    http.StatusUnauthorized,
	"forbidden":       http.StatusForbidden,
	"not_found":       http.StatusNotFound,
	"conflict":        http.StatusConflict,
	"rate_limited":    http.StatusTooManyRequests,
	"unavailable":     http.StatusServiceUnavailable,
	"timeout":         http.StatusGatewayTimeout,
}

// encodeError never shows the text of an unexpected error to the client.
func encodeError(_ context.Context, err error, w http.ResponseWriter) {
	code := api.Code(err)
	status, known := statusByCode[code]
	message := err.Error()
	if !known {
		status, message = http.StatusInternalServerError, "internal error"
	}
	if status == http.StatusUnauthorized {
		w.Header().Set("WWW-Authenticate", "Bearer")
	}
	if status == http.StatusTooManyRequests {
		w.Header().Set("Retry-After", "5")
	}
	_ = writeJSON(w, status, map[string]any{"error": map[string]string{"code": code, "message": message}})
}
