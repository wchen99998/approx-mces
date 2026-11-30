from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


def _shared_lib_name() -> str:
    if sys.platform == "darwin":
        return "libapprox_mces.dylib"
    if sys.platform == "win32":
        return "approx_mces.dll"
    return "libapprox_mces.so"


def _find_cargo() -> str:
    cargo = shutil.which("cargo")
    if cargo:
        return cargo
    home_cargo = Path.home() / ".cargo" / "bin" / ("cargo.exe" if sys.platform == "win32" else "cargo")
    if home_cargo.exists():
        return str(home_cargo)
    raise RuntimeError(
        "Rust toolchain (`cargo`) is required to build `approx-mces` from source. "
        "Install Rust via https://rustup.rs and retry."
    )


def _build_rust_cdylib(root: Path) -> Path:
    cargo = _find_cargo()
    manifest = root / "rust" / "Cargo.toml"
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", root / "rust" / "target"))

    env = os.environ.copy()
    cargo_bin = str(Path(cargo).parent)
    if cargo_bin not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")

    cmd = [
        cargo,
        "build",
        "--release",
        "--manifest-path",
        str(manifest),
        "--target-dir",
        str(target_dir),
    ]
    subprocess.run(cmd, cwd=str(root), env=env, check=True)

    lib_path = target_dir / "release" / _shared_lib_name()
    if not lib_path.exists():
        raise FileNotFoundError(f"Cargo build succeeded but expected shared library not found: {lib_path}")
    return lib_path


class BuildPyWithRust(_build_py):
    def run(self) -> None:
        super().run()
        root = Path(__file__).resolve().parent
        lib_path = _build_rust_cdylib(root)
        # Copy into the built package directory (for wheels/non-editable installs).
        # For editable installs, `_load_lib()` loads `rust/target/release/<lib>` directly.
        if not self.editable_mode:
            dest_dir = Path(self.build_lib) / "approx_mces"
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lib_path, dest_dir / lib_path.name)


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


class PlatformWheel(_bdist_wheel):
    def finalize_options(self) -> None:
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self) -> tuple[str, str, str]:
        _, _, plat_name = super().get_tag()
        return ("py3", "none", plat_name)


setup(
    distclass=BinaryDistribution,
    cmdclass={
        "build_py": BuildPyWithRust,
        "bdist_wheel": PlatformWheel,
    },
)
