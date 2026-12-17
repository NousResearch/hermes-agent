//! Strict, bounded JSON Schema validation for delegated subagent output.

use std::io::{self, Write};

use serde_json::Value;

use crate::error::{HermesError, HermesResult};

/// Maximum serialized byte length of a subagent output schema.
pub const MAX_OUTPUT_SCHEMA_BYTES: usize = 16_384;

/// Maximum nesting depth of a subagent output schema.
pub const MAX_OUTPUT_SCHEMA_DEPTH: usize = 8;

/// Maximum byte length of an object key in a subagent output schema.
pub const MAX_OUTPUT_SCHEMA_KEY_BYTES: usize = 256;

/// Maximum entries permitted in `properties`, `required`, or `enum`.
pub const MAX_OUTPUT_SCHEMA_PROPERTIES: usize = 64;

/// Maximum JSON nodes inspected while validating a schema definition.
pub const MAX_OUTPUT_SCHEMA_NODES: usize = 512;

/// Maximum byte length of a string value in a subagent output schema.
pub const MAX_OUTPUT_SCHEMA_STRING_BYTES: usize = 1_024;

enum SchemaWork<'a> {
    Schema(&'a Value),
    Literal(&'a Value),
}

/// Validate the strict JSON Schema subset accepted for delegated subagent output.
///
/// The supported keywords are `type`, `required`, `properties`,
/// `additionalProperties`, `items`, `enum`, `title`, and `description`. Schema
/// objects, object child schemas, container sizes, nesting, serialized bytes,
/// keys, and string values are checked iteratively before a child turn starts.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] when the schema is malformed, uses an
/// unsupported keyword or type, or exceeds any configured bound.
pub fn validate_subagent_schema_definition(schema: &Value) -> HermesResult<()> {
    if !schema.is_object() {
        return Err(schema_validation("output_schema must be a JSON object"));
    }
    validate_schema_bytes(schema)?;
    let mut stack = vec![(SchemaWork::Schema(schema), 0_usize)];
    let mut visited = 0_usize;
    while let Some((work, depth)) = stack.pop() {
        if depth > MAX_OUTPUT_SCHEMA_DEPTH {
            return Err(schema_validation("output_schema nesting bound exceeded"));
        }
        visited = visited.saturating_add(1);
        if visited > MAX_OUTPUT_SCHEMA_NODES {
            return Err(schema_validation("output_schema node bound exceeded"));
        }
        let next_depth = depth.saturating_add(1);
        match work {
            SchemaWork::Schema(node) => {
                validate_schema_node(node, next_depth, visited, &mut stack)?;
            }
            SchemaWork::Literal(Value::Array(items)) => {
                for item in items {
                    push_bounded_node(&mut stack, SchemaWork::Literal(item), next_depth, visited)?;
                }
            }
            SchemaWork::Literal(Value::Object(map)) => {
                validate_keys(map.keys())?;
                for value in map.values() {
                    push_bounded_node(&mut stack, SchemaWork::Literal(value), next_depth, visited)?;
                }
            }
            SchemaWork::Literal(Value::String(text)) => validate_schema_string(text)?,
            SchemaWork::Literal(_) => {}
        }
    }
    Ok(())
}

fn validate_schema_bytes(schema: &Value) -> HermesResult<()> {
    let mut writer = SchemaByteWriter::default();
    let result = serde_json::to_writer(&mut writer, schema);
    if writer.exceeded {
        return Err(schema_validation("output_schema byte bound exceeded"));
    }
    result.map_err(|_| schema_validation("output_schema could not be serialized"))
}

#[derive(Default)]
struct SchemaByteWriter {
    written: usize,
    exceeded: bool,
}

impl Write for SchemaByteWriter {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let Some(written) = self.written.checked_add(buffer.len()) else {
            self.exceeded = true;
            return Err(io::Error::other("schema byte limit exceeded"));
        };
        if written > MAX_OUTPUT_SCHEMA_BYTES {
            self.exceeded = true;
            return Err(io::Error::other("schema byte limit exceeded"));
        }
        self.written = written;
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn validate_schema_node<'a>(
    node: &'a Value,
    next_depth: usize,
    visited: usize,
    stack: &mut Vec<(SchemaWork<'a>, usize)>,
) -> HermesResult<()> {
    let Some(schema_map) = node.as_object() else {
        return Err(schema_validation("invalid output_schema 'node'"));
    };
    validate_keys(schema_map.keys())?;
    for key in schema_map.keys() {
        if !is_supported_schema_keyword(key) {
            return Err(schema_validation("unsupported output_schema keyword"));
        }
    }
    for key in ["title", "description"] {
        if let Some(value) = schema_map.get(key) {
            let text = value
                .as_str()
                .ok_or_else(|| schema_validation(&format!("invalid output_schema '{key}'")))?;
            validate_schema_string(text)?;
        }
    }
    if let Some(kind) = schema_map.get("type") {
        let kind = kind
            .as_str()
            .ok_or_else(|| schema_validation("invalid output_schema 'type'"))?;
        validate_schema_string(kind)?;
        if !is_supported_schema_type(kind) {
            return Err(schema_validation("invalid output_schema 'type'"));
        }
    }
    if let Some(allowed) = schema_map.get("enum") {
        let allowed = allowed
            .as_array()
            .ok_or_else(|| schema_validation("invalid output_schema 'enum'"))?;
        if allowed.is_empty() {
            return Err(schema_validation(
                "invalid output_schema 'enum': must be non-empty",
            ));
        }
        if allowed.len() > MAX_OUTPUT_SCHEMA_PROPERTIES {
            return Err(schema_validation("output_schema enum bound exceeded"));
        }
        for candidate in allowed {
            push_bounded_node(stack, SchemaWork::Literal(candidate), 0, visited)?;
        }
    }
    if let Some(required) = schema_map.get("required") {
        let required = required
            .as_array()
            .ok_or_else(|| schema_validation("invalid output_schema 'required'"))?;
        if required.len() > MAX_OUTPUT_SCHEMA_PROPERTIES {
            return Err(schema_validation("output_schema required bound exceeded"));
        }
        for entry in required {
            let name = entry
                .as_str()
                .ok_or_else(|| schema_validation("invalid output_schema 'required'"))?;
            if name.len() > MAX_OUTPUT_SCHEMA_KEY_BYTES {
                return Err(schema_validation("output_schema key bound exceeded"));
            }
        }
    }
    if let Some(properties) = schema_map.get("properties") {
        let properties = properties
            .as_object()
            .ok_or_else(|| schema_validation("invalid output_schema 'properties'"))?;
        if properties.len() > MAX_OUTPUT_SCHEMA_PROPERTIES {
            return Err(schema_validation("output_schema property bound exceeded"));
        }
        validate_keys(properties.keys())?;
        for child_schema in properties.values() {
            if !child_schema.is_object() {
                return Err(schema_validation("invalid output_schema 'node'"));
            }
            push_bounded_node(stack, SchemaWork::Schema(child_schema), next_depth, visited)?;
        }
    }
    if schema_map
        .get("additionalProperties")
        .is_some_and(|value| !value.is_boolean())
    {
        return Err(schema_validation(
            "invalid output_schema 'additionalProperties'",
        ));
    }
    if let Some(items) = schema_map.get("items") {
        if !items.is_object() {
            return Err(schema_validation("invalid output_schema 'items'"));
        }
        push_bounded_node(stack, SchemaWork::Schema(items), next_depth, visited)?;
    }
    Ok(())
}

fn is_supported_schema_keyword(keyword: &str) -> bool {
    matches!(
        keyword,
        "type"
            | "enum"
            | "required"
            | "properties"
            | "additionalProperties"
            | "items"
            | "title"
            | "description"
    )
}

fn is_supported_schema_type(kind: &str) -> bool {
    matches!(
        kind,
        "object" | "array" | "string" | "number" | "integer" | "boolean" | "null"
    )
}

fn validate_keys<'a>(keys: impl Iterator<Item = &'a String>) -> HermesResult<()> {
    for key in keys {
        if key.len() > MAX_OUTPUT_SCHEMA_KEY_BYTES {
            return Err(schema_validation("output_schema key bound exceeded"));
        }
    }
    Ok(())
}

fn validate_schema_string(text: &str) -> HermesResult<()> {
    if text.len() > MAX_OUTPUT_SCHEMA_STRING_BYTES {
        return Err(schema_validation("output_schema string bound exceeded"));
    }
    Ok(())
}

fn push_bounded_node<T>(
    stack: &mut Vec<(T, usize)>,
    item: T,
    depth: usize,
    visited: usize,
) -> HermesResult<()> {
    if depth > MAX_OUTPUT_SCHEMA_DEPTH {
        return Err(schema_validation("output_schema nesting bound exceeded"));
    }
    if visited.saturating_add(stack.len()) >= MAX_OUTPUT_SCHEMA_NODES {
        return Err(schema_validation("output_schema node bound exceeded"));
    }
    stack.push((item, depth));
    Ok(())
}

fn schema_validation(message: &str) -> HermesError {
    HermesError::Validation(message.to_owned())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn strict_validator_accepts_supported_schema() {
        let schema = json!({
            "type": "object",
            "title": "result",
            "description": "structured child result",
            "required": ["items"],
            "properties": {
                "items": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["ok", "done"]}
                }
            },
            "additionalProperties": false
        });
        assert!(validate_subagent_schema_definition(&schema).is_ok());
    }

    #[test]
    fn strict_validator_rejects_bad_keywords_types_and_child_schemas() {
        for schema in [
            json!(null),
            json!([]),
            json!({"oneOf": []}),
            json!({"pattern": ".*"}),
            json!({"type": "date"}),
            json!({"properties": {"child": true}}),
            json!({"items": []}),
            json!({"required": [1]}),
            json!({"enum": []}),
            json!({"additionalProperties": {}}),
        ] {
            assert!(
                matches!(
                    validate_subagent_schema_definition(&schema),
                    Err(HermesError::Validation(_))
                ),
                "accepted {schema}"
            );
        }
    }

    #[test]
    fn strict_validator_enforces_byte_key_and_string_bounds() {
        let oversized_bytes = json!({
            "type": "object",
            "properties": (0..32)
                .map(|index| (
                    format!("field-{index}"),
                    json!({"type": "string", "description": "x".repeat(MAX_OUTPUT_SCHEMA_STRING_BYTES)})
                ))
                .collect::<serde_json::Map<_, _>>()
        });
        let long_key = "k".repeat(MAX_OUTPUT_SCHEMA_KEY_BYTES + 1);
        let long_string = "s".repeat(MAX_OUTPUT_SCHEMA_STRING_BYTES + 1);
        for (schema, expected) in [
            (oversized_bytes, "byte bound exceeded"),
            (
                json!({"properties": {(long_key.clone()): {"type": "string"}}}),
                "key bound exceeded",
            ),
            (json!({"required": [long_key]}), "key bound exceeded"),
            (json!({"description": long_string}), "string bound exceeded"),
        ] {
            let error = validate_subagent_schema_definition(&schema)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{error}");
        }
    }

    #[test]
    fn strict_validator_enforces_depth_and_pending_node_budget() {
        let mut deep = json!({"type": "null"});
        for _ in 0..=MAX_OUTPUT_SCHEMA_DEPTH {
            deep = json!({"type": "array", "items": deep});
        }
        let error = validate_subagent_schema_definition(&deep)
            .unwrap_err()
            .to_string();
        assert!(error.contains("nesting bound exceeded"), "{error}");

        let wide = json!({"enum": [vec![Value::Null; MAX_OUTPUT_SCHEMA_NODES]]});
        let error = validate_subagent_schema_definition(&wide)
            .unwrap_err()
            .to_string();
        assert!(error.contains("node bound exceeded"), "{error}");
    }
}
