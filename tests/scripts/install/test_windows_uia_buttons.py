"""The Windows packaged-update driver presses the button or menu item its patterns rank first.

On the About page the settings sidebar's "About" comes before "Check now" in UI
Automation order. When the lookup took the first button matching any pattern,
the driver re-opened About every 3 s and never re-checked after NEW was published,
so the windows-packaged arm reported "You're running the latest version" on every
stable claim (rehearsal rc.1-v0.23.2, v0.22.1 claims).

In Portal's Settings popover (PortalSettingsMenu), the left-rail "Settings"
trigger carries aria-haspopup="menu" and aria-expanded (so Chromium exposes
ExpandCollapsePattern instead of InvokePattern) and renders "About & Updates" as
role="menuitem" (ControlType.MenuItem, not ControlType.Button).

It also finds App Installer's Update prompt wherever App Installer put it. Looking only at
the first App Installer process and its first window, the driver missed the prompt on both
runners and the arm failed with "Native update did not automatically relaunch" (rehearsal
rc.5-v0.23.2). App Installer 1.29 (arm64 runner) can open the prompt in a second process.
App Installer 1.26 (x64 runner) is a UWP app: its window is an ApplicationFrameHost frame
and only the frame's CoreWindow child belongs to App Installer, so a lookup by App
Installer's process id found no window at all (rehearsal rc.6-v0.23.2).

On a metered network App Installer 1.26 answers the prompt's Update with "Warning: Metered
Connection ... Would you like to proceed?". The driver pressed Update and stopped, so nothing
deployed and the x64 leg failed (rehearsal rc.7-v0.23.2): it now answers Yes, after Update only.

v1.0.0's Settings home names its About row from title and description ("About Your version, and
getting the latest one"), so '^About(?: & Updates)?$' never matched and the driver re-pressed
Settings for 300 s (rc.3-v1.0.2). Its rail row "Restart to update" only opens the "New update
available" dialog; pressing it once and moving on left the update unconfirmed, so the driver now
presses the update action until the UI stops offering one.
"""
import base64
from pathlib import Path
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.platforms("windows")
HELPER = Path(__file__).resolve().parents[3] / "tests" / "install" / "e2e-assets" / "windows-uia-buttons.ps1"
# PowerShell ends a single-quoted string on any of these, not only ASCII ', and the redesigned
# About page has a "What’s new" button. Doubling a quote keeps it literal.
PS_SINGLE_QUOTES = "'\u2018\u2019\u201a\u201b"


def _ps_quote(value: str) -> str:
    return "'" + "".join(c * 2 if c in PS_SINGLE_QUOTES else c for c in value) + "'"


def _ps_array(items: list[str]) -> str:
    return "@(" + ", ".join(_ps_quote(item) for item in items) + ")"


def _run_ps(script: str, *, expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    powershell = shutil.which("powershell")
    assert powershell, "Windows PowerShell 5.1 is part of every supported Windows"
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if expect_ok:
        assert result.returncode == 0, result.stdout + result.stderr
    return result


# Fake UI Automation elements that actually evaluate the real .NET Condition objects
# (PropertyCondition, OrCondition, AndCondition) passed to FindAll, so a lookup that drops
# ControlType::MenuItem or IsEnabled fails here just as it fails against real Chromium UIA.
FAKE_UIA = r"""
function Test-FakeCondition($Element, $Condition) {
    if ($Condition -is [System.Windows.Automation.AndCondition]) {
        foreach ($sub in $Condition.GetConditions()) {
            if (-not (Test-FakeCondition $Element $sub)) { return $false }
        }
        return $true
    }
    if ($Condition -is [System.Windows.Automation.OrCondition]) {
        foreach ($sub in $Condition.GetConditions()) {
            if (Test-FakeCondition $Element $sub) { return $true }
        }
        return $false
    }
    if ($Condition -is [System.Windows.Automation.PropertyCondition]) {
        $propId = $Condition.Property.Id
        if ($propId -eq [System.Windows.Automation.AutomationElement]::ClassNameProperty.Id) {
            return $Element.Class -eq $Condition.Value
        }
        if ($propId -eq [System.Windows.Automation.AutomationElement]::ProcessIdProperty.Id) {
            return $Element.Pid -eq $Condition.Value
        }
        if ($propId -eq [System.Windows.Automation.AutomationElement]::ControlTypeProperty.Id) {
            $expected = if ($Condition.Value -is [System.Windows.Automation.ControlType]) { $Condition.Value.Id } else { $Condition.Value }
            return ($null -ne $Element.ControlType) -and ($Element.ControlType.Id -eq $expected)
        }
        if ($propId -eq [System.Windows.Automation.AutomationElement]::IsEnabledProperty.Id) {
            return [bool]$Element.IsEnabled -eq [bool]$Condition.Value
        }
        throw "Unsupported fake UIA property condition: $($Condition.Property.ProgrammaticName)"
    }
    throw "Unsupported fake UIA condition type: $($Condition.GetType().FullName)"
}
function New-FakeControl([int]$Id, [string]$Name, [System.Windows.Automation.ControlType]$ControlType, [bool]$IsEnabled) {
    [pscustomobject]@{
        Id = $Id
        ControlType = $ControlType
        IsEnabled = $IsEnabled
        Current = [pscustomobject]@{
            Name = $Name
            ControlType = $ControlType
            IsEnabled = $IsEnabled
        }
    }
}
function New-FakeElement($OwnerId, [string]$Class, [string]$Tag, [string[]]$Names, [object[]]$Children) {
    $element = [pscustomobject]@{ Pid = $OwnerId; Class = $Class; Tag = $Tag; Names = $Names; Children = $Children }
    $element | Add-Member -MemberType ScriptMethod -Name FindAll -Value {
        param($scope, $condition)
        if ($scope -eq [System.Windows.Automation.TreeScope]::Children) {
            return @($this.Children | Where-Object { Test-FakeCondition $_ $condition })
        }
        foreach ($n in $this.Names) {
            $control = [pscustomobject]@{
                Tag = $this.Tag
                ControlType = [System.Windows.Automation.ControlType]::Button
                IsEnabled = $true
                Current = [pscustomobject]@{
                    Name = $n
                    ControlType = [System.Windows.Automation.ControlType]::Button
                    IsEnabled = $true
                }
            }
            if (Test-FakeCondition $control $condition) { $control }
        }
        foreach ($child in $this.Children) { $child.FindAll($scope, $condition) }
    }
    $element
}
"""

# Real CLR stub matching AutomationElement.TryGetCurrentPattern(AutomationPattern, out object)
# and throwing real .NET UIA exceptions, matching how PowerShell 5.1 unwraps CLR method errors.
FAKE_PATTERNS_CS = r"""
Add-Type -AssemblyName WindowsBase
Add-Type -ReferencedAssemblies @(
    [System.Windows.Automation.AutomationElement].Assembly.Location,
    [System.Windows.Automation.ControlType].Assembly.Location,
    [System.Windows.Rect].Assembly.Location
) -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Windows.Automation;

public class FakeElementCurrent {
    public string Name { get; private set; }
    public FakeElementCurrent(string name) { Name = name; }
}

public class FakePatternInfo {
    public ExpandCollapseState ExpandCollapseState { get; private set; }
    public FakePatternInfo(ExpandCollapseState state) { ExpandCollapseState = state; }
}

public class FakeInvokePattern {
    private readonly FakePatternElement _owner;
    public FakeInvokePattern(FakePatternElement owner) { _owner = owner; }
    public void Invoke() {
        if (_owner.FailWith == "InvokeNotAvailable") throw new ElementNotAvailableException("gone");
        if (_owner.FailWith == "InvokeNotEnabled") throw new ElementNotEnabledException("disabled");
        if (_owner.FailWith == "InvokeUnexpected") throw new ArgumentException("boom");
        _owner.Log.Add("invoke");
    }
}

public class FakeExpandPattern {
    private readonly FakePatternElement _owner;
    public FakePatternInfo Current { get; private set; }
    public FakeExpandPattern(FakePatternElement owner, ExpandCollapseState state) {
        _owner = owner;
        Current = new FakePatternInfo(state);
    }
    public void Expand() {
        if (_owner.FailWith == "ExpandInvalidOp") throw new InvalidOperationException("already expanded");
        _owner.Log.Add("expand");
    }
    public void Collapse() {
        _owner.Log.Add("collapse");
    }
}

public class FakePatternElement {
    public List<string> Log { get; private set; }
    public bool HasInvoke { get; private set; }
    public string ExpandState { get; private set; }
    public string FailWith { get; private set; }
    public ControlType ControlType { get; set; }
    public bool IsEnabled { get; set; }
    public FakeElementCurrent Current { get; set; }
    public FakePatternElement(bool hasInvoke, string expandState, string failWith) {
        Log = new List<string>();
        HasInvoke = hasInvoke;
        ExpandState = expandState;
        FailWith = failWith;
        IsEnabled = true;
    }
    public bool TryGetCurrentPattern(AutomationPattern pattern, out object patternObject) {
        if (FailWith == "TryGetNotAvailable") throw new ElementNotAvailableException("gone");
        if (pattern.Id == InvokePattern.Pattern.Id && HasInvoke) {
            patternObject = new FakeInvokePattern(this);
            return true;
        }
        if (pattern.Id == ExpandCollapsePattern.Pattern.Id && !string.IsNullOrEmpty(ExpandState)) {
            ExpandCollapseState state = (ExpandCollapseState)Enum.Parse(typeof(ExpandCollapseState), ExpandState);
            patternObject = new FakeExpandPattern(this, state);
            return true;
        }
        patternObject = null;
        return false;
    }
}
'@
"""


ControlSpec = str | tuple[str, str] | tuple[str, str, bool]


def _ps_controls(items: list[ControlSpec]) -> str:
    entries = []
    for index, item in enumerate(items, 1):
        if isinstance(item, str):
            name, control_type, enabled = item, "Button", True
        elif len(item) == 2:
            name, control_type, enabled = item[0], item[1], True
        else:
            name, control_type, enabled = item
        entries.append(
            f"(New-FakeControl {index} {_ps_quote(name)} "
            f"([System.Windows.Automation.ControlType]::{control_type}) ${str(enabled).lower()})"
        )
    return "@(" + ", ".join(entries) + ")"


def _pick(items: list[ControlSpec], patterns: list[str] | None = None) -> str:
    """Name and 1-based tree position of the control Find-InvokableButton returns, or 'none'."""
    patterns_expr = "(Get-UpdateNavigationPatterns)" if patterns is None else _ps_array(patterns)
    script = (
        "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes; "
        f". '{HELPER}'; {FAKE_UIA}; "
        f"$controls = {_ps_controls(items)}; "
        "$root = [pscustomobject]@{ Controls = $controls }; "
        "$root | Add-Member -MemberType ScriptMethod -Name FindAll -Value { "
        "param($scope, $condition) "
        "if ($scope -ne [System.Windows.Automation.TreeScope]::Descendants) { return @() } "
        "@($this.Controls | Where-Object { Test-FakeCondition $_ $condition }) }; "
        f"$hit = Find-InvokableButton -Root $root -Patterns {patterns_expr}; "
        "if ($hit) { \"$($hit.Name)#$($hit.Element.Id)\" } else { 'none' }"
    )
    return _run_ps(script).stdout.strip()


def test_about_page_presses_check_now_ahead_of_the_sidebar_about_entry():
    about_page: list[ControlSpec] = [
        "Close settings", "Plugins", "About", "Collapse: About", "Version & updates",
        "Uninstall", "About", "Check now", "Search Ctrl K",
    ]
    assert _pick(about_page) == "Check now#8"


def test_main_window_opens_settings_and_a_shared_pattern_keeps_tree_order():
    assert _pick(["Minimize", "New chat", "Open settings"]) == "Open settings#3"
    assert _pick(["Close settings", "About", "Collapse: About", "About"]) == "About#2"
    assert _pick(["Minimize", "Close"]) == "none"


def test_redesigned_shell_opens_settings_then_about_and_updates_then_checks():
    assert _pick(["Minimize", "Chats", "Agents", "Settings"]) == "Settings#4"
    # Portal's Settings popover renders About & Updates as role="menuitem" (ControlType.MenuItem)
    # while the left rail keeps its "Settings" Button earlier in tree order.
    settings_popover: list[ControlSpec] = [
        "Minimize",
        "Chats",
        ("Settings", "Button"),
        ("Account & Plan", "MenuItem"),
        ("Appearance", "MenuItem"),
        ("About & Updates", "MenuItem"),
        ("Advanced", "MenuItem"),
    ]
    assert _pick(settings_popover) == "About & Updates#6"
    about_page: list[ControlSpec] = [
        "Minimize",
        "Chats",
        ("Settings", "Button"),
        ("Account & Plan", "MenuItem"),
        ("About & Updates", "MenuItem"),
        ("Check for updates", "Button"),
        ("What’s new", "Button"),
    ]
    assert _pick(about_page) == "Check for updates#6"


def test_v100_settings_home_about_row_with_its_description_is_pressed():
    settings_home: list[ControlSpec] = [
        "Chats",
        "Settings",
        "Got it",
        "Account & Plan Your Nous account, plan and billing",
        "About Your version, and getting the latest one",
    ]
    assert _pick(settings_home) == "About Your version, and getting the latest one#5"
    assert _pick(["Settings", "AboutYour version, and getting the latest one"]) == (
        "AboutYour version, and getting the latest one#2"
    )
    # A row that merely starts with "About" is not the About page.
    assert _pick(["Chats", "About this agent"]) == "none"


def test_non_invokable_control_types_and_disabled_controls_are_skipped():
    controls: list[ControlSpec] = [
        ("Check for updates", "Text"),
        ("Check for updates", "Button", False),
        ("Settings", "Button", True),
        ("About & Updates", "MenuItem", True),
    ]
    assert _pick(controls) == "About & Updates#4"
    assert _pick([("Settings", "Button", False), ("About & Updates", "MenuItem", False)]) == "none"


def _invoke(*, has_invoke: bool = False, expand_state: str = "", fail_with: str = "", expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    script = (
        "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes; "
        f". '{HELPER}';\n{FAKE_PATTERNS_CS}\n"
        f"$el = [FakePatternElement]::new(${str(has_invoke).lower()}, {_ps_quote(expand_state)}, {_ps_quote(fail_with)}); "
        "$ok = Invoke-Button $el; "
        "\"$ok|$($el.Log -join ',')\""
    )
    return _run_ps(script, expect_ok=expect_ok)


def test_invoke_button_handles_invoke_and_expand_collapse_patterns():
    assert _invoke(has_invoke=True).stdout.strip() == "True|invoke"
    assert _invoke(expand_state="Collapsed").stdout.strip() == "True|expand"
    assert _invoke(expand_state="Expanded").stdout.strip() == "False|"
    assert _invoke().stdout.strip() == "False|"


@pytest.mark.parametrize(
    ("has_invoke", "expand_state", "fail_with"),
    [
        (True, "", "TryGetNotAvailable"),
        (True, "", "InvokeNotAvailable"),
        (True, "", "InvokeNotEnabled"),
        (False, "Collapsed", "ExpandInvalidOp"),
    ],
)
def test_invoke_button_returns_false_on_transient_uia_exceptions(
    has_invoke: bool, expand_state: str, fail_with: str
):
    assert _invoke(has_invoke=has_invoke, expand_state=expand_state, fail_with=fail_with).stdout.strip() == "False|"


def test_invoke_button_does_not_swallow_unexpected_exceptions():
    result = _invoke(has_invoke=True, fail_with="InvokeUnexpected", expect_ok=False)
    assert result.returncode != 0
    assert "boom" in result.stderr


def test_portal_navigation_expands_settings_invokes_menuitem_and_recovers_after_remount():
    script = (
        "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes; "
        f". '{HELPER}';\n{FAKE_UIA}\n{FAKE_PATTERNS_CS}\n"
        "$events = New-Object System.Collections.ArrayList\n"
        "$state = [pscustomobject]@{ MenuOpen = $false; OnAbout = $false; Checked = $false; DropOnce = $true }\n"
        "function Build-Tree {\n"
        "    $items = New-Object System.Collections.ArrayList\n"
        "    $settings = [FakePatternElement]::new($false, $(if ($state.MenuOpen) { 'Expanded' } else { 'Collapsed' }), '')\n"
        "    $settings.ControlType = [System.Windows.Automation.ControlType]::Button\n"
        "    $settings.Current = [FakeElementCurrent]::new('Settings')\n"
        "    [void]$items.Add($settings)\n"
        "    if ($state.MenuOpen) {\n"
        "        foreach ($label in @('Account & Plan', 'About & Updates', 'Advanced')) {\n"
        "            $mi = [FakePatternElement]::new($true, '', '')\n"
        "            $mi.ControlType = [System.Windows.Automation.ControlType]::MenuItem\n"
        "            $mi.Current = [FakeElementCurrent]::new($label)\n"
        "            [void]$items.Add($mi)\n"
        "        }\n"
        "    }\n"
        "    if ($state.OnAbout) {\n"
        "        $chk = [FakePatternElement]::new($true, '', '')\n"
        "        $chk.ControlType = [System.Windows.Automation.ControlType]::Button\n"
        "        $chk.Current = [FakeElementCurrent]::new('Check for updates')\n"
        "        [void]$items.Add($chk)\n"
        "    }\n"
        "    $root = [pscustomobject]@{ Controls = @($items) }\n"
        "    $root | Add-Member -MemberType ScriptMethod -Name FindAll -Value {\n"
        "        param($scope, $condition)\n"
        "        @($this.Controls | Where-Object { Test-FakeCondition $_ $condition })\n"
        "    }\n"
        "    $root\n"
        "}\n"
        "for ($step = 0; $step -lt 4; $step++) {\n"
        "    $root = Build-Tree\n"
        "    $hit = Find-InvokableButton -Root $root -Patterns (Get-UpdateNavigationPatterns)\n"
        "    if (-not $hit) { throw \"step $step found nothing\" }\n"
        "    $ok = Invoke-Button $hit.Element\n"
        "    if (-not $ok) { throw \"step $step failed to invoke $($hit.Name)\" }\n"
        "    $action = $hit.Element.Log[0]\n"
        "    [void]$events.Add(\"$($action):$($hit.Name)\")\n"
        "    if ($hit.Name -eq 'Settings') {\n"
        "        if ($state.DropOnce) { $state.DropOnce = $false; $state.MenuOpen = $false }\n"
        "        else { $state.MenuOpen = $true }\n"
        "    } elseif ($hit.Name -eq 'About & Updates') {\n"
        "        $state.MenuOpen = $false; $state.OnAbout = $true\n"
        "    } elseif ($hit.Name -eq 'Check for updates') {\n"
        "        $state.Checked = $true\n"
        "    }\n"
        "}\n"
        "\"$($events -join ',')|$($state.Checked)\"\n"
    )
    assert _run_ps(script).stdout.strip() == (
        "expand:Settings,expand:Settings,invoke:About & Updates,invoke:Check for updates|True"
    )


APP_INSTALLER = ["^Update$", "^Install$", "^(Reinstall|Update) .*"]
WINUI = "WinUIDesktopWin32WindowClass"
UWP_FRAME = "ApplicationFrameWindow"


def _element(pid: int, cls: str, tag: str, names: list[str], children: tuple[str, ...] = ()) -> str:
    return f"(New-FakeElement {pid} '{cls}' '{tag}' {_ps_array(names)} @({', '.join(children)}))"


def _find(top_level: list[str], installers: list[int]) -> str:
    """Find-WindowButton over fake top-level windows. Returns 'name@tag' or 'none'."""
    script = (
        "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes; "
        f". '{HELPER}'; {FAKE_UIA}; "
        f"$root = New-FakeElement 0 'Desktop' 'desktop' @() @({', '.join(top_level)}); "
        f"$hit = Find-WindowButton -Root $root -ProcessIds @({', '.join(map(str, installers))}) "
        f"-Patterns {_ps_array(APP_INSTALLER)}; "
        "if ($hit) { \"$($hit.Name)@$($hit.Element.Tag)\" } else { 'none' }"
    )
    return _run_ps(script).stdout.strip()


def _pick_window(processes: list[tuple[int, list[list[str]]]]) -> str:
    """App Installer processes that own their windows (1.29): (pid, windows), each window a
    list of button names. Returns 'name@pid/window' (1-based window) or 'none'."""
    top_level = [_element(pid, WINUI, f"{pid}/{number}", names)
                 for pid, windows in processes for number, names in enumerate(windows, 1)]
    return _find(top_level, [pid for pid, _ in processes])


def test_app_installer_prompt_in_a_second_process_is_found():
    launch_check = (3600, [[]])
    prompt = (13444, [["Minimize", "Maximize", "Close", "Update", "Cancel"]])
    assert _pick_window([launch_check, prompt]) == "Update@13444/1"


def test_app_installer_prompt_beside_a_buttonless_window_is_found():
    one_process = (3948, [["Minimize", "Close"], ["Minimize", "Maximize", "Close", "Update", "Cancel"]])
    assert _pick_window([one_process]) == "Update@3948/2"


def test_no_prompt_is_reported_as_none():
    assert _pick_window([(3600, [[]]), (13444, [["Minimize", "Close"]])]) == "none"


def _uwp_frame(host: int, app: int, names: list[str]) -> str:
    """An ApplicationFrameHost frame as UI Automation shows it, around one app's CoreWindow."""
    return _element(host, UWP_FRAME, f"{host}/frame", ["Minimize", "Maximize", "Close"], (
        _element(host, "ApplicationFrameTitleBarWindow", f"{host}/title", []),
        _element(app, "Windows.UI.Core.CoreWindow", f"{app}/core", names),
    ))


def test_uwp_app_installer_prompt_inside_its_application_frame_is_found():
    hermes = _element(1444, "Chrome_WidgetWin_1", "1444/1", ["Open settings"])
    frame = _uwp_frame(7580, 2224, ["Update", "Cancel"])
    assert _find([hermes, frame], [2224]) == "Update@2224/core"


def test_another_uwp_apps_frame_is_never_pressed():
    other_app = _uwp_frame(7580, 5120, ["Update", "Cancel"])
    assert _find([other_app, _uwp_frame(7580, 2224, [])], [2224]) == "none"


def _confirm(*, metered: bool, names: list[str]) -> str:
    """Confirm-AppInstallerPrompt against a UWP App Installer whose CoreWindow starts with
    `names`. Pressing Update on a metered network opens the warning over the prompt, so Yes and
    No join the same window. Returns the names pressed, comma-joined."""
    script = (
        "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes; "
        f". '{HELPER}'; {FAKE_UIA}; "
        f"$core = New-FakeElement 2224 'Windows.UI.Core.CoreWindow' '2224/core' {_ps_array(names)} @(); "
        f"$frame = New-FakeElement 7580 '{UWP_FRAME}' '7580/frame' @('Minimize', 'Close') @($core); "
        "$root = New-FakeElement 0 'Desktop' 'desktop' @() @($frame); "
        f"$metered = ${str(metered).lower()}; "
        "$press = { param($hit) if ($hit.Name -eq 'Update' -and $metered) { "
        "$core.Names = @($core.Names) + @('Yes', 'No') }; $true }; "
        "$pressed = @(Confirm-AppInstallerPrompt -Root $root -GetProcessIds { 2224 } -Press $press "
        "-PromptTimeoutSec 3 -WarningTimeoutSec 3 -PollSec 1); "
        "$pressed -join ','"
    )
    return _run_ps(script).stdout.strip()


def test_metered_connection_warning_is_answered_yes_after_update():
    assert _confirm(metered=True, names=["Update", "Cancel"]) == "Update,Yes"


def test_unmetered_update_presses_only_the_prompt():
    assert _confirm(metered=False, names=["Update", "Cancel"]) == "Update"


def test_yes_is_never_pressed_without_the_prompt():
    assert _confirm(metered=False, names=["Yes", "No"]) == ""


def _trigger(script_body: str) -> str:
    """Invoke-UpdateTrigger over a stateful fake window; returns 'pressed|events'."""
    script = (
        "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes; "
        f". '{HELPER}';\n{FAKE_UIA}\n"
        "$events = New-Object System.Collections.ArrayList\n"
        "function New-Window([string[]]$Names) {\n"
        "    $i = 0\n"
        "    $controls = @(foreach ($n in $Names) { $i++; New-FakeControl $i $n ([System.Windows.Automation.ControlType]::Button) $true })\n"
        "    $root = [pscustomobject]@{ Controls = $controls }\n"
        "    $root | Add-Member -MemberType ScriptMethod -Name FindAll -Value {\n"
        "        param($scope, $condition)\n"
        "        @($this.Controls | Where-Object { Test-FakeCondition $_ $condition })\n"
        "    }\n"
        "    $root\n"
        "}\n"
        f"{script_body}\n"
        "$pressed = @(Invoke-UpdateTrigger -TimeoutSec 20 -PollSec 0 -GetWindow { Get-Window } "
        "-Press { param($hit) [void]$events.Add(\"press:$($hit.Name)\"); Press-Control $hit.Name; $true } "
        "-Navigate { param($nav) [void]$events.Add(\"nav:$($nav.Name)\"); Press-Control $nav.Name })\n"
        "\"$($pressed -join ',')|$($events -join ',')\"\n"
    )
    return _run_ps(script).stdout.strip()


def test_rail_row_that_opens_the_update_dialog_is_followed_by_the_dialogs_confirm():
    # v1.0.0: the rail's "Restart to update" opens the dialog, which hides the rest of the app from
    # UI Automation; its own "Restart to update" starts the update and leaves no update action.
    body = (
        "$state = [pscustomobject]@{ View = 'home' }\n"
        "function Get-Window {\n"
        "    switch ($state.View) {\n"
        "        'home'    { New-Window @('Chats', 'Settings', 'About Your version, and getting the latest one') }\n"
        "        'about'   { New-Window @('Chats', 'Restart to update', 'Settings', 'Advanced') }\n"
        "        'dialog'  { New-Window @('Close', 'Restart to update', 'Maybe later') }\n"
        "        'applying' { New-Window @('Close') }\n"
        "    }\n"
        "}\n"
        "function Press-Control([string]$Name) {\n"
        "    if ($Name -like 'About*') { $state.View = 'about' }\n"
        "    elseif ($Name -eq 'Restart to update' -and $state.View -eq 'about') { $state.View = 'dialog' }\n"
        "    elseif ($Name -eq 'Restart to update' -and $state.View -eq 'dialog') { $state.View = 'applying' }\n"
        "}\n"
    )
    assert _trigger(body) == (
        "Restart to update,Restart to update|"
        "nav:About Your version, and getting the latest one,press:Restart to update,press:Restart to update"
    )


def test_a_direct_update_action_is_pressed_once_and_a_closed_window_ends_the_trigger():
    body = (
        "$state = [pscustomobject]@{ Gone = $false }\n"
        "function Get-Window { if ($state.Gone) { $null } else { New-Window @('Settings', 'Update now') } }\n"
        "function Press-Control([string]$Name) { if ($Name -eq 'Update now') { $state.Gone = $true } }\n"
    )
    assert _trigger(body) == "Update now|press:Update now"


def test_an_update_action_that_never_goes_away_is_pressed_at_most_four_times():
    body = (
        "function Get-Window { New-Window @('Restart to update') }\n"
        "function Press-Control([string]$Name) { }\n"
    )
    assert _trigger(body).split("|")[0] == ",".join(["Restart to update"] * 4)
