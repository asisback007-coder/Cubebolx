"""Explicit portable versus owner-local pilot test profiles.

The public checkout has no corpus or trained tokenizer. Private integration
checks stay intact and are reported as deselected, never as passed or skipped.
Opting in requires the local inventory; its integrity is checked by those tests.
"""
from pathlib import Path

import pytest

_DESELECTED = pytest.StashKey[int]()


def pytest_addoption(parser):
    parser.addoption(
        "--local-pilot", action="store_true", default=False,
        help="Include owner-local pilot integration tests; no data is downloaded.",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "local_pilot: requires the preserved owner-local data (not distributed)",
    )
    config.stash[_DESELECTED] = 0
    if config.getoption("--local-pilot"):
        inventory = Path(config.rootpath) / "data/manifests/output_inventory.json"
        if not inventory.is_file():
            raise pytest.UsageError(
                "--local-pilot requires the preserved owner-local "
                "data/manifests/output_inventory.json. No data is downloaded or "
                "substituted. Use the default portable profile in a public checkout."
            )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--local-pilot"):
        return
    selected, local = [], []
    for item in items:
        (local if item.get_closest_marker("local_pilot") else selected).append(item)
    if local:
        config.hook.pytest_deselected(items=local)
        items[:] = selected
    config.stash[_DESELECTED] = len(local)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    terminalreporter.write_sep("-", "Test profile")
    if config.getoption("--local-pilot"):
        terminalreporter.write_line(
            "Owner-local profile: portable tests plus local-pilot integration tests."
        )
    else:
        terminalreporter.write_line(
            f"Portable profile: {config.stash.get(_DESELECTED, 0)} local-pilot "
            "tests deselected; they were NOT executed or counted as passed. "
            "Use --local-pilot only with the preserved local artifacts."
        )
