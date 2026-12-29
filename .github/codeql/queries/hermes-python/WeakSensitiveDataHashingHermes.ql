/**
 * @name Use of a broken or weak cryptographic hashing algorithm on sensitive data
 * @description Hashing sensitive data with a broken algorithm, or a password
 *              with a fast one, can compromise it.
 * @kind path-problem
 * @problem.severity warning
 * @security-severity 7.5
 * @precision high
 * @id hermes/py/weak-sensitive-data-hashing
 * @tags security
 *       external/cwe/cwe-327
 *       external/cwe/cwe-328
 *       external/cwe/cwe-916
 */

// Local copy of py/weak-sensitive-data-hashing with one change.
//
// The stock query has two checks:
//   1. sensitive data hashed with a broken algorithm (MD5, SHA-1);
//   2. a "password" hashed with anything that is not a slow password hash.
// Its "password" class is chosen by name and also matches `api_key`, `oauth`
// and `auth_key`. This codebase fingerprints API keys and OAuth tokens with
// SHA-256 or BLAKE2 for cache keys and change detection. Those values are
// long and random, so a fast hash is the right tool; a slow hash is needed
// for secrets a person chooses.
//
// Here check 2 applies only to values named as a password or passphrase.
// Check 1 still applies to every sensitive value, API keys included.
import python
import semmle.python.dataflow.new.DataFlow
import semmle.python.dataflow.new.TaintTracking
import semmle.python.dataflow.new.SensitiveDataSources
import semmle.python.security.dataflow.WeakSensitiveDataHashingCustomizations

bindingset[name]
private predicate namesPassword(string name) {
  name.regexpMatch("(?i).*pass(wd|word|code|.?phrase).*")
}

/** A sensitive value that the code names as a password or passphrase. */
private class NamedPassword extends SensitiveDataSource {
  NamedPassword() {
    namesPassword(this.(DataFlow::ParameterNode).getParameter().getName())
    or
    namesPassword(this.(DataFlow::AttrRead).getAttributeName())
    or
    exists(DefinitionNode def |
      namesPassword(def.(NameNode).getId()) and this.asCfgNode() = def.getValue()
    )
    or
    namesPassword(this.asCfgNode().(SubscriptNode).getIndex().getNode().(StringLiteral).getText())
    or
    exists(DataFlow::CallCfgNode call | call = this |
      namesPassword(call.getArg([0, 1]).asExpr().(StringLiteral).getText())
      or
      namesPassword(call.getFunction().asCfgNode().(NameNode).getId())
      or
      namesPassword(call.getFunction().(DataFlow::AttrRef).getAttributeName())
    )
  }
}

private module BrokenAlgorithmConfig implements DataFlow::ConfigSig {
  predicate isSource(DataFlow::Node source) { source instanceof SensitiveDataSource }

  predicate isSink(DataFlow::Node sink) { sink instanceof NormalHashFunction::Sink }

  predicate isBarrier(DataFlow::Node node) { node instanceof NormalHashFunction::Sanitizer }

  predicate isAdditionalFlowStep(DataFlow::Node node1, DataFlow::Node node2) {
    sensitiveDataExtraStepForCalls(node1, node2)
  }
}

private module BrokenAlgorithmFlow = TaintTracking::Global<BrokenAlgorithmConfig>;

private module PasswordHashConfig implements DataFlow::ConfigSig {
  predicate isSource(DataFlow::Node source) { source instanceof NamedPassword }

  predicate isSink(DataFlow::Node sink) {
    sink instanceof ComputationallyExpensiveHashFunction::Sink
  }

  predicate isBarrier(DataFlow::Node node) {
    node instanceof ComputationallyExpensiveHashFunction::Sanitizer
  }

  predicate isAdditionalFlowStep(DataFlow::Node node1, DataFlow::Node node2) {
    sensitiveDataExtraStepForCalls(node1, node2)
  }
}

private module PasswordHashFlow = TaintTracking::Global<PasswordHashConfig>;

module HashingFlow =
  DataFlow::MergePathGraph<BrokenAlgorithmFlow::PathNode, PasswordHashFlow::PathNode,
    BrokenAlgorithmFlow::PathGraph, PasswordHashFlow::PathGraph>;

import HashingFlow::PathGraph

from HashingFlow::PathNode source, HashingFlow::PathNode sink, string algorithmName, string ending
where
  BrokenAlgorithmFlow::flowPath(source.asPathNode1(), sink.asPathNode1()) and
  algorithmName = sink.getNode().(NormalHashFunction::Sink).getAlgorithmName() and
  ending = "."
  or
  PasswordHashFlow::flowPath(source.asPathNode2(), sink.asPathNode2()) and
  algorithmName = sink.getNode().(ComputationallyExpensiveHashFunction::Sink).getAlgorithmName() and
  (
    sink.getNode().(ComputationallyExpensiveHashFunction::Sink).isComputationallyExpensive() and
    ending = "."
    or
    not sink.getNode().(ComputationallyExpensiveHashFunction::Sink).isComputationallyExpensive() and
    ending = " for password hashing, since it is not a computationally expensive hash function."
  )
select sink.getNode(), source, sink,
  "$@ is used in a hashing algorithm (" + algorithmName + ") that is insecure" + ending,
  source.getNode(), "Sensitive data"
