"""Verify public/local test selection without the private pilot or network calls."""
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]
PROFILE = Path(__file__).with_name("conftest.py").read_text()


def configure(pytester, *, inventory=False, integration_fails=False):
    pytester.makeconftest(PROFILE)
    pytester.makepyfile(
        test_profile_fixture=f"""
import unittest
import pytest


def test_portable():
    assert True


@pytest.mark.local_pilot
class LocalTests(unittest.TestCase):
    def test_local_contract(self):
        self.assertEqual(1, {2 if integration_fails else 1})
"""
    )
    if inventory:
        # Selection prerequisite only. Real integration tests validate the actual
        # artifact hashes; this is not a pilot or a training permission fixture.
        path = pytester.path / "data/manifests/output_inventory.json"
        path.parent.mkdir(parents=True)
        path.write_text("{}\n")


def test_portable_profile_explicitly_deselects_local_tests(pytester):
    configure(pytester, integration_fails=True)
    result = pytester.runpytest_subprocess("-q", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=1, deselected=1)
    assert "NOT executed or counted as passed" in result.stdout.str()


def test_local_profile_without_artifacts_fails_before_collection(pytester):
    configure(pytester)
    result = pytester.runpytest_subprocess("-q", "--local-pilot", "-p", "no:cacheprovider")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "No data is downloaded or substituted" in result.stderr.str()
    assert "1 passed" not in result.stdout.str()


def test_local_profile_includes_integration_checks(pytester):
    configure(pytester, inventory=True)
    result = pytester.runpytest_subprocess("-q", "--local-pilot", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=2)
    assert "Owner-local profile" in result.stdout.str()


def test_local_profile_does_not_hide_integration_failures(pytester):
    configure(pytester, inventory=True, integration_fails=True)
    result = pytester.runpytest_subprocess("-q", "--local-pilot", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=1, failed=1)
    assert result.ret == pytest.ExitCode.TESTS_FAILED
