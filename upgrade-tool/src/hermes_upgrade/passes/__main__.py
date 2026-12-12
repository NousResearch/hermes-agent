"""Print per-target implementation coverage, in data order."""

import argparse

from hermes_upgrade.passes.registry import coverage, deviations, notice_coverage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deviations", action="store_true")
    if parser.parse_args().deviations:
        for name, since, d in deviations():
            print(f"{name}@{since} {d.id}: {d.what}; {d.why} ({d.catalogue_ref})")
        return
    for target, report in coverage().items():
        present, missing = notice_coverage(target)
        print(
            f"{target}: passes {len(report.implemented_passes)} implemented, "
            f"{len(report.missing_passes)} missing; slots {len(report.implemented_slots)} implemented, "
            f"{len(report.missing_slots)} missing; notices {len(present)} present, {len(missing)} missing"
        )


if __name__ == "__main__":
    main()
