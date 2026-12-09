/**
 * Shared definitions for the credential queries in this pack: which values
 * count as a credential, which helpers mask one, and which steps carry a
 * credential into text.
 */

import python
import semmle.python.dataflow.new.DataFlow
import semmle.python.ApiGraphs

/**
 * Holds if `name` names a credential VALUE: it ends in a credential word, so
 * `api_key` and `refresh_token` match while `api_key_env`, `token_count`,
 * `max_tokens` and `secret_source` do not.
 */
bindingset[name]
predicate namesCredentialValue(string name) {
  name.regexpMatch("(?i)(.*_)?(api_?key|access_key|secret_key|auth_key|private_key|secret|" +
      "password|passwd|passphrase|token|bearer|credential)") and
  not name.regexpMatch("(?i).*(redact|mask|hash|digest|fingerprint|encrypt|csrf|" +
      "pagination|page|next|continuation|cancel|sync)_?[a-z]*_(token|secret|key)") and
  not name.regexpMatch("(?i)(is|has|use|uses|needs|no|with|without|require|requires)_.*")
}

/** Gets a name the code gives to the value at `node`. */
string credentialNameOf(DataFlow::Node node) {
  result = node.(DataFlow::ParameterNode).getParameter().getName()
  or
  result = node.(DataFlow::AttrRead).getAttributeName()
  or
  exists(DefinitionNode def |
    result = def.(NameNode).getId() and node.asCfgNode() = def.getValue()
  )
  or
  result = node.asCfgNode().(SubscriptNode).getIndex().getNode().(StringLiteral).getText()
  or
  exists(DataFlow::CallCfgNode call | call = node |
    (
      call.getFunction().(DataFlow::AttrRef).getAttributeName() = "get"
      or
      call.getFunction().asCfgNode().(NameNode).getId() = "getattr"
    ) and
    result = call.getArg([0, 1]).asExpr().(StringLiteral).getText()
  )
}

/**
 * A value that the code itself names as a credential. Calls are not sources,
 * not even `getpass.getpass()`: this repository's prompt helpers wrap it for
 * every kind of answer, and treating its result as a credential doubled the
 * results of the output query with prompts that never held a secret.
 */
class NamedCredential extends DataFlow::Node {
  NamedCredential() {
    // `api_key = None` and `token = ""` initialise a name; they hold no credential.
    not this.asExpr() instanceof ImmutableLiteral and
    namesCredentialValue(credentialNameOf(this))
  }

  /** Holds if this value is only ever named as a token, never as a key, secret or password. */
  predicate isTokenOnly() {
    forex(string name | name = credentialNameOf(this) and namesCredentialValue(name) |
      name.regexpMatch("(?i).*(token|bearer)")
    )
  }
}

/**
 * A call to one of this repository's masking helpers, by exact name. Each
 * always shortens or hashes its input: `mask_secret` and `_mask_token`
 * (`agent/redact.py`), `fingerprint_secret_value`
 * (`agent/credential_persistence.py`) and `safe_proxy_url_for_log`
 * (`gateway/platforms/base_log_safety.py`).
 *
 * The pattern-based `redact_*` helpers are deliberately not listed: they
 * return text unchanged when nothing matches or when
 * `security.redact_secrets` is off.
 */
class MaskingCall extends DataFlow::CallCfgNode {
  MaskingCall() {
    exists(string name |
      name = this.getFunction().asCfgNode().(NameNode).getId()
      or
      name = this.getFunction().(DataFlow::AttrRef).getAttributeName()
    |
      name = ["mask_secret", "_mask_token", "fingerprint_secret_value", "safe_proxy_url_for_log"]
    )
  }
}

/** Holds if `nodeTo` is a slice of `nodeFrom`, such as `key[:8]`. */
predicate sliceStep(DataFlow::CfgNode nodeFrom, DataFlow::CfgNode nodeTo) {
  exists(SubscriptNode sub | sub = nodeTo.getNode() |
    sub.getObject() = nodeFrom.getNode() and sub.getIndex().getNode() instanceof Slice
  )
}

/** Holds if `nodeTo` is `nodeFrom + x` or `x + nodeFrom`. */
predicate concatStep(DataFlow::CfgNode nodeFrom, DataFlow::CfgNode nodeTo) {
  exists(BinaryExprNode add | add = nodeTo.getNode() |
    add.getOp() instanceof Add and add.getAnOperand() = nodeFrom.getNode()
  )
}

/** Holds if `nodeTo` is text built from `nodeFrom`: `str()`, a string method, `%` or an f-string. */
predicate stringBuildStep(DataFlow::CfgNode nodeFrom, DataFlow::CfgNode nodeTo) {
  exists(DataFlow::CallCfgNode call | call = nodeTo |
    (
      call = API::builtin(["str", "bytes", "repr"]).getACall()
      or
      call.getFunction().asCfgNode().(NameNode).getId() in ["str", "bytes", "repr"]
    ) and
    nodeFrom = call.getArg(0)
  )
  or
  exists(CallNode call, string method, ControlFlowNode object |
    call = nodeTo.getNode() and
    object = call.getFunction().(AttrNode).getObject(method)
  |
    nodeFrom.getNode() = object and
    method in [
        "capitalize", "casefold", "center", "expandtabs", "format", "join", "ljust", "lstrip",
        "lower", "replace", "rjust", "rstrip", "strip", "swapcase", "title", "upper", "zfill",
        "encode", "decode"
      ]
    or
    method in ["format", "join"] and nodeFrom.getNode() = call.getAnArg()
  )
  or
  exists(BinaryExprNode fmt | fmt = nodeTo.getNode() |
    fmt.getOp() instanceof Mod and
    nodeFrom.getNode() = [fmt.getLeft(), fmt.getRight()]
  )
  or
  nodeTo.asExpr().(Fstring).getAValue() = nodeFrom.asExpr()
}

/** Holds if `nodeTo` is text or a slice built from `nodeFrom`. */
predicate credentialTextStep(DataFlow::Node nodeFrom, DataFlow::Node nodeTo) {
  stringBuildStep(nodeFrom, nodeTo)
  or
  concatStep(nodeFrom, nodeTo)
  or
  sliceStep(nodeFrom, nodeTo)
}
