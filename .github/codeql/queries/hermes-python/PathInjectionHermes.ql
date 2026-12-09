/**
 * @name Uncontrolled data used in path expression
 * @description Accessing paths influenced by users can allow an attacker to access unexpected resources.
 * @kind path-problem
 * @problem.severity error
 * @security-severity 7.5
 * @sub-severity high
 * @precision high
 * @id hermes/py/path-injection
 * @tags correctness
 *       security
 *       external/cwe/cwe-022
 *       external/cwe/cwe-023
 *       external/cwe/cwe-036
 *       external/cwe/cwe-073
 *       external/cwe/cwe-099
 */

// Replaces py/path-injection: the stock query plus one sanitizer the model
// pack cannot express (most callers are in the defining module) and one
// source accepted by design.
import python
import semmle.python.dataflow.new.DataFlow
import semmle.python.security.dataflow.PathInjectionCustomizations
import semmle.python.security.dataflow.PathInjectionQuery
import PathInjectionFlow::PathGraph

/**
 * The result of `_normalize_board_slug` when called by bare name inside
 * hermes_cli/kanban_db.py, the module that defines it. It returns only `None`
 * or a string matching `^[a-z0-9][a-z0-9\-_]{0,63}$` and raises otherwise, so
 * it cannot carry a separator or a traversal sequence.
 *
 * Deliberately not matched by name alone: a same-named function elsewhere is
 * not this validator. Callers that import it are covered by the model pack
 * (.github/codeql/extensions/hermes-path-validators), which binds to the
 * hermes_cli.kanban_db import path.
 */
class NormalizeBoardSlugSanitizer extends PathInjection::Sanitizer, DataFlow::CallCfgNode {
  NormalizeBoardSlugSanitizer() {
    this.getFunction().asCfgNode().(NameNode).getId() = "_normalize_board_slug" and
    this.getLocation().getFile().getRelativePath() = "hermes_cli/kanban_db.py"
  }
}

/**
 * ACCEPTED BY DESIGN, not sanitized. The dashboard spot editor's save route
 * (`fs_write_text` in hermes_cli/web_routers/files.py) writes to whatever path
 * the signed-in user names; that is the feature. Its controls are dashboard
 * authentication and the sensitive-file / write-denied / approval-required
 * denylists applied in the route, none of which this query can evaluate, so
 * every filesystem call it reaches would be reported forever.
 *
 * Named by function and parameter on purpose: a new route does not inherit
 * this. Add one here only after reading its guards.
 */
class AcceptedFileManagerSource extends DataFlow::ParameterNode {
  AcceptedFileManagerSource() {
    exists(Function f |
      f.getName() = "fs_write_text" and
      f.getLocation().getFile().getRelativePath() = "hermes_cli/web_routers/files.py" and
      this.getParameter() = f.getArgByName("payload")
    )
  }
}

from PathInjectionFlow::PathNode source, PathInjectionFlow::PathNode sink
where
  PathInjectionFlow::flowPath(source, sink) and
  not source.getNode() instanceof AcceptedFileManagerSource
select sink.getNode(), source, sink, "This path depends on a $@.", source.getNode(),
  "user-provided value"
