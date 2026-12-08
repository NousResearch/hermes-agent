/**
 * @name Credential stored in clear text
 * @description A credential value is written to a file or cookie without
 *              passing through a masking helper.
 * @kind path-problem
 * @problem.severity error
 * @security-severity 7.5
 * @precision high
 * @id hermes/py/credential-in-storage
 * @tags security
 *       external/cwe/cwe-312
 *       external/cwe/cwe-315
 */

// Narrow replacement for py/clear-text-storage-sensitive-data, built the same
// way as hermes/py/credential-in-output:
//  - sources are values the code names as a credential, not sensitive-sounding
//    function calls;
//  - the value itself is followed, plus string building and serialisation
//    (json.dumps and the yaml dumpers), so a credential inside a mapping that
//    is serialised to a file is still reported;
//  - results of the masking helpers in HermesCredentials.qll are trusted.
// Sinks are the stock ones: data written to a file, and cookie values. A token
// placed in a cookie is not reported, because that is how a session cookie
// works; a password, key or secret placed in a cookie is.
import python
private import semmle.python.dataflow.new.DataFlow
private import semmle.python.ApiGraphs
private import semmle.python.Concepts
private import semmle.python.security.dataflow.CleartextStorageCustomizations
import HermesCredentials

/** A call that serialises its first argument to text. */
private class SerializerCall extends DataFlow::CallCfgNode {
  SerializerCall() {
    this = API::moduleImport("json").getMember(["dumps", "dump"]).getACall()
    or
    this = API::moduleImport("yaml").getMember(["dump", "safe_dump"]).getACall()
  }
}

/** Holds if `node` is the name or value of a cookie being set. */
private predicate isCookieSink(DataFlow::Node node) {
  exists(Http::Server::CookieWrite cookie | node in [cookie.getNameArg(), cookie.getValueArg()])
}

private module CredentialInStorageConfig implements DataFlow::ConfigSig {
  predicate isSource(DataFlow::Node source) { source instanceof NamedCredential }

  predicate isSink(DataFlow::Node sink) { sink instanceof CleartextStorage::Sink }

  predicate isBarrier(DataFlow::Node node) {
    node instanceof CleartextStorage::Sanitizer or node instanceof MaskingCall
  }

  predicate isAdditionalFlowStep(DataFlow::Node nodeFrom, DataFlow::Node nodeTo) {
    credentialTextStep(nodeFrom, nodeTo)
    or
    nodeFrom = nodeTo.(SerializerCall).getArg(0)
  }

  // A credential held anywhere inside the serialised object ends up in the text.
  predicate allowImplicitRead(DataFlow::Node node, DataFlow::ContentSet c) {
    node = any(SerializerCall call).getArg(0) and exists(c)
  }
}

module CredentialInStorageFlow = DataFlow::Global<CredentialInStorageConfig>;

import CredentialInStorageFlow::PathGraph

from CredentialInStorageFlow::PathNode source, CredentialInStorageFlow::PathNode sink
where
  CredentialInStorageFlow::flowPath(source, sink) and
  not (isCookieSink(sink.getNode()) and source.getNode().(NamedCredential).isTokenOnly())
select sink.getNode(), source, sink, "This stores $@ in clear text.", source.getNode(),
  "a credential value"
