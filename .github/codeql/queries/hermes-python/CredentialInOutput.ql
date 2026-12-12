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
// Sources, masking helpers and string-building steps live in
// HermesCredentials.qll, shared with the storage query. The steps are written
// out there rather than imported from CodeQL's internal taint-tracking module,
// which has no stability promise.
import python
private import semmle.python.dataflow.new.DataFlow
private import semmle.python.security.dataflow.CleartextLoggingCustomizations
import HermesCredentials

private module CredentialInOutputConfig implements DataFlow::ConfigSig {
  predicate isSource(DataFlow::Node source) { source instanceof NamedCredential }

  predicate isSink(DataFlow::Node sink) { sink instanceof CleartextLogging::Sink }

  predicate isBarrier(DataFlow::Node node) {
    node instanceof CleartextLogging::Sanitizer or node instanceof MaskingCall
  }

  predicate isAdditionalFlowStep(DataFlow::Node nodeFrom, DataFlow::Node nodeTo) {
    credentialTextStep(nodeFrom, nodeTo)
  }
}

module CredentialInOutputFlow = DataFlow::Global<CredentialInOutputConfig>;

import CredentialInOutputFlow::PathGraph

from CredentialInOutputFlow::PathNode source, CredentialInOutputFlow::PathNode sink
where CredentialInOutputFlow::flowPath(source, sink)
select sink.getNode(), source, sink, "This output contains $@ in clear text.", source.getNode(),
  "a credential value"
