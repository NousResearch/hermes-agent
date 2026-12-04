"""Which kernel taint masks count as a host kernel fault."""

import pytest

from hermes_platform.host.kernel_fault import taint_reports_fault


@pytest.mark.parametrize("mask, fault", [
    (0, False),
    (12288, False),  # O + E: out-of-tree and unsigned modules, the normal state of a desktop with a GPU driver
    (512, False),  # W: a kernel warning is not a fault
    (16384, False),  # L: a virtual machine logs a soft lockup after a pause or migration and runs on normally
    (128, True),  # D: oops or BUG
    (128 | 16384 | 12288, True),
])
def test_only_the_died_taint_is_a_fault(mask, fault):
    assert taint_reports_fault(mask) is fault
