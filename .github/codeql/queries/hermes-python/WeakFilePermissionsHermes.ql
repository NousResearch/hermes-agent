/**
 * @name Overly permissive file permissions
 * @description A file that other users can write, or a sensitive file that
 *              other users can read, may be tampered with or disclosed.
 * @kind problem
 * @id hermes/py/overly-permissive-file
 * @problem.severity warning
 * @security-severity 7.8
 * @precision medium
 * @tags external/cwe/cwe-732
 *       security
 */

// Local copy of py/overly-permissive-file with two changes.
//
// 1. World-readable modes (0o644, 0o755) are reported only when the path
//    looks sensitive by name. The stock query reports every one, which here
//    means lock files, a public CA certificate and hook scripts. Writable
//    modes are still reported for every file.
// 2. `os.chmod` inside `if os.name == "nt":` is not reported. On Windows
//    chmod only clears the read-only flag, which this code does so that git's
//    read-only pack files can be deleted.
import python
import semmle.python.ApiGraphs

bindingset[p]
private int worldPermission(int p) { result = p % 8 }

bindingset[p]
private int groupPermission(int p) { result = (p / 8) % 8 }

bindingset[p]
private string access(int p) {
  p % 4 >= 2 and result = "writable"
  or
  p % 4 < 2 and p != 0 and result = "readable"
}

bindingset[p]
private predicate groupWritableWorldReadable(int p) {
  groupPermission(p) % 4 >= 2 and worldPermission(p) != 0 and worldPermission(p) % 4 < 2
}

// The stock query names only the world bits when they are set, so 0o664 and
// 0o775 came out as "world readable" and, after change 1, went unreported for
// an ordinary path although the group can write the file.
bindingset[p]
private string permissivePermission(int p) {
  groupWritableWorldReadable(p) and result = "group writable and world readable"
  or
  not groupWritableWorldReadable(p) and
  (
    result = "world " + access(worldPermission(p))
    or
    worldPermission(p) = 0 and result = "group " + access(groupPermission(p))
  )
}

private predicate chmodCall(API::CallNode call, string name, int mode) {
  call = API::moduleImport("os").getMember("chmod").getACall() and
  mode = call.getParameter(1, "mode").getAValueReachingSink().asExpr().(IntegerLiteral).getValue() and
  name = "chmod"
}

private predicate openCall(API::CallNode call, string name, int mode) {
  call = API::moduleImport("os").getMember("open").getACall() and
  mode = call.getParameter(2, "mode").getAValueReachingSink().asExpr().(IntegerLiteral).getValue() and
  name = "open"
}

/** Holds if the path argument of `call` mentions something that sounds sensitive. */
private predicate pathLooksSensitive(API::CallNode call) {
  exists(Expr part, string text |
    part = call.getArg(0).asExpr().getASubExpression*() and
    (
      text = part.(Name).getId()
      or
      text = part.(Attribute).getName()
      or
      text = part.(StringLiteral).getText()
    ) and
    text.regexpMatch("(?i).*(secret|token|passw|credential|private|key|\\.env|auth|cookie).*")
  )
}

/** Holds if `call` runs only on Windows, under `if os.name == "nt":`. */
private predicate windowsOnly(API::CallNode call) {
  exists(If branch, Compare test |
    test = branch.getTest() and
    test.getLeft().(Attribute).getName() = "name" and
    test.getOp(0) instanceof Eq and
    test.getComparator(0).(StringLiteral).getText() = "nt" and
    branch.getBody().getAnItem().contains(call.asExpr())
  )
}

from API::CallNode call, string name, int mode, string permission
where
  (chmodCall(call, name, mode) or openCall(call, name, mode)) and
  permission = permissivePermission(mode) and
  (permission.matches("%writable%") or pathLooksSensitive(call)) and
  not (name = "chmod" and windowsOnly(call))
select call, "Overly permissive mask in " + name + " sets file to " + permission + "."
