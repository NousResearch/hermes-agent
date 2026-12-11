from hermes_upgrade import RELEASES


def pytest_addoption(parser):
    parser.addoption("--all-assemblies", action="store_true", help="Mix every pair in every rich history")


def pytest_generate_tests(metafunc):
    if "assembly" not in metafunc.fixturenames:
        return
    pairs = [(RELEASES[0], t, RELEASES[-1]) for t in RELEASES[:-1]]
    if metafunc.config.getoption("--all-assemblies"):
        pairs = [
            (seed, old, new)
            for i, seed in enumerate(RELEASES)
            for j, old in enumerate(RELEASES[i:], i)
            for new in RELEASES[j + 1 :]
        ]
    metafunc.parametrize("assembly", pairs, ids=["/".join(case) for case in pairs])
