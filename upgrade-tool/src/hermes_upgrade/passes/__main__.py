"""Print per-target implementation coverage, in data order."""

from hermes_upgrade.passes.registry import coverage


def main() -> None:
    for target, report in coverage().items():
        print(f'{target}: passes {len(report.implemented_passes)} implemented, '
              f'{len(report.missing_passes)} missing; slots {len(report.implemented_slots)} implemented, '
              f'{len(report.missing_slots)} missing')


if __name__ == '__main__':
    main()
