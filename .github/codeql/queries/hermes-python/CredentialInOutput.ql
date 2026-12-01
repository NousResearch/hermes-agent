/**
 * @name Credential written to output
 * @description A credential value reaches print, stdout/stderr or a log call
 *              directly or through string formatting, without passing
 *              through a masking helper.
 * @kind path-problem
 * @problem.severity error
 * @security-severity 7.5
 * @precision high
 * @id hermes/py/credential-in-output
 * @tags security
 *       external/cwe/cwe-312
 *       external/cwe/cwe-532
 */

// Narrow replacement for py/clear-text-logging-sensitive-data. Differences:
//  - Sources are values the code names as a credential (parameter, variable,
//    attribute, dict key). The stock query also treats any call whose name
//    looks sensitive as a source, which here includes every config read.
//  - It follows the VALUE only (data flow, field- and key-sensitive) plus the
//    steps that put a value into output text: f-strings, %, +, .format(),
//    str(), slicing. The stock query uses taint tracking, so one credential
//    stored on an object marks every later read of that object.
//  - Results of the four masking helpers listed in `MaskingCall` are trusted.
//    The list is by exact name; a helper that is not listed raises an alert.
// The string-building steps are written out here rather than imported from
// CodeQL's internal taint-tracking module, which has no stability promise.
import python
private import semmle.python.dataflow.new.DataFlow
private import semmle.python.ApiGraphs
private import semmle.python.security.dataflow.CleartextLoggingCustomizations

/**
 * Holds if `name` names a credential VALUE: it ends in a credential word, so
 * `api_key` and `refresh_token` match while `api_key_env`, `token_count`,
 * `max_tokens` and `secret_source` do not.
 */
bindingset[name]
private predicate namesCredentialValue(string name) {
  name.regexpMatch("(?i)(.*_)?(api_?key|access_key|secret_key|auth_key|private_key|secret|" +
      "password|passwd|passphrase|token|bearer|credential)") and
  not name.regexpMatch("(?i).*(redact|mask|hash|digest|fingerprint|encrypt|csrf|" +
      "pagination|page|next|continuation|cancel|sync)_?[a-z]*_(token|secret|key)") and
  not name.regexpMatch("(?i)(is|has|use|uses|needs|no|with|without|require|requires)_.*")
}

/** A value that the code itself names as a credential. Calls are not sources. */
private class NamedCredential extends DataFlow::Node {
  NamedCredential() {
    // `api_key = None` and `token = ""` initialise a name; they hold no credential.
    not this.asExpr() instanceof ImmutableLiteral and
    (
    namesCredentialValue(this.(DataFlow::ParameterNode).getParameter().getName())
    or
    namesCredentialValue(this.(DataFlow::AttrRead).getAttributeName())
    or
    exists(DefinitionNode def |
      namesCredentialValue(def.(NameNode).getId()) and this.asCfgNode() = def.getValue()
    )
    or
    namesCredentialValue(this.asCfgNode()
          .(SubscriptNode)
          .getIndex()
          .getNode()
          .(StringLiteral)
          .getText())
    or
    exists(DataFlow::CallCfgNode call | call = this |
      (
        call.getFunction().(DataFlow::AttrRef).getAttributeName() = "get"
        or
        call.getFunction().asCfgNode().(NameNode).getId() = "getattr"
      ) and
      namesCredentialValue(call.getArg([0, 1]).asExpr().(StringLiteral).getText())
    )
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
private class MaskingCall extends DataFlow::CallCfgNode {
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
private predicate sliceStep(DataFlow::CfgNode nodeFrom, DataFlow::CfgNode nodeTo) {
  exists(SubscriptNode sub | sub = nodeTo.getNode() |
    sub.getObject() = nodeFrom.getNode() and sub.getIndex().getNode() instanceof Slice
  )
}

/** Holds if `nodeTo` is `nodeFrom + x` or `x + nodeFrom`. */
private predicate concatStep(DataFlow::CfgNode nodeFrom, DataFlow::CfgNode nodeTo) {
  exists(BinaryExprNode add | add = nodeTo.getNode() |
    add.getOp() instanceof Add and add.getAnOperand() = nodeFrom.getNode()
  )
}

/** Holds if `nodeTo` is text built from `nodeFrom`: `str()`, a string method, `%` or an f-string. */
private predicate stringBuildStep(DataFlow::CfgNode nodeFrom, DataFlow::CfgNode nodeTo) {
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

private module CredentialInOutputConfig implements DataFlow::ConfigSig {
  predicate isSource(DataFlow::Node source) { source instanceof NamedCredential }

  predicate isSink(DataFlow::Node sink) { sink instanceof CleartextLogging::Sink }

  predicate isBarrier(DataFlow::Node node) {
    node instanceof CleartextLogging::Sanitizer or node instanceof MaskingCall
  }

  predicate isAdditionalFlowStep(DataFlow::Node nodeFrom, DataFlow::Node nodeTo) {
    stringBuildStep(nodeFrom, nodeTo)
    or
    concatStep(nodeFrom, nodeTo)
    or
    sliceStep(nodeFrom, nodeTo)
  }
}

module CredentialInOutputFlow = DataFlow::Global<CredentialInOutputConfig>;

import CredentialInOutputFlow::PathGraph

from CredentialInOutputFlow::PathNode source, CredentialInOutputFlow::PathNode sink
where CredentialInOutputFlow::flowPath(source, sink)
select sink.getNode(), source, sink, "This output contains $@ in clear text.", source.getNode(),
  "a credential value"
