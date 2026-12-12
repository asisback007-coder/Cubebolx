"""Phase 1 packaging contracts, not numerical or native integration tests."""

from importlib import metadata
from pathlib import Path
import subprocess
import sys

import ai_engine


def test_version_matches_installed_distribution() -> None:
    """Keep the package and build metadata on one version source."""
    assert ai_engine.__version__ == metadata.version("cubebolx-ai-engine")


def test_only_version_metadata_is_public() -> None:
    """Do not advertise an Engine or other unimplemented APIs yet."""
    assert ai_engine.__all__ == ["__version__"]
    assert not hasattr(ai_engine, "Engine")


def test_isolated_import_needs_no_native_extension(tmp_path: Path) -> None:
    """An installed package imports outside the checkout, without native code.

    Isolated Python ignores PYTHONPATH and user-site packages. A blocked native
    import makes this check valid even on a future machine with Rust installed.
    This checks package import only, not the as-yet unimplemented backend fallback.
    """
    script = """
import importlib.abc
import sys

class RejectNativeExtension(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "ai_engine_rust" or fullname.startswith("ai_engine_rust."):
            raise AssertionError("Package import must not require native code")
        return None

sys.meta_path.insert(0, RejectNativeExtension())
import ai_engine
assert "ai_engine_rust" not in sys.modules
print(ai_engine.__version__)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ai_engine.__version__
