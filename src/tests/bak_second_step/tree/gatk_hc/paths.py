"""Resolve the official GATK 4.5.0.0 installation shipped under vendor/."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

GATK_VERSION = "4.5.0.0"
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
VENDOR_DIR = PACKAGE_ROOT / "vendor"
GATK_ZIP = VENDOR_DIR / f"gatk-{GATK_VERSION}.zip"
GATK_HOME = VENDOR_DIR / f"gatk-{GATK_VERSION}"


def ensure_gatk_extracted() -> Path:
    """Extract vendor/gatk-4.5.0.0.zip once; return GATK home directory."""
    wrapper = GATK_HOME / "gatk"
    jar = GATK_HOME / f"gatk-package-{GATK_VERSION}-local.jar"
    if wrapper.is_file() and jar.is_file():
        return GATK_HOME

    if not GATK_ZIP.is_file():
        raise FileNotFoundError(
            f"Official GATK {GATK_VERSION} archive not found at {GATK_ZIP}. "
            f"Download: https://github.com/broadinstitute/gatk/releases/download/{GATK_VERSION}/gatk-{GATK_VERSION}.zip"
        )

    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(GATK_ZIP, "r") as zf:
        zf.extractall(VENDOR_DIR)

    if not wrapper.is_file():
        raise RuntimeError(f"Extraction failed; missing {wrapper}")
    wrapper.chmod(wrapper.stat().st_mode | 0o111)
    return GATK_HOME


def gatk_wrapper() -> Path:
    return ensure_gatk_extracted() / "gatk"


def gatk_local_jar() -> Path:
    return ensure_gatk_extracted() / f"gatk-package-{GATK_VERSION}-local.jar"


def gatk_dump_wrapper() -> Path:
    """
    Launcher for Dump* tools (MAPQ/MRPAS, haplotypes, PairHMM, genotyping).

    Preference:
      1. GATK_BIN env
      2. Workspace vendor/gatk_dump_launcher (overlay jar first on classpath)
      3. Patched tree at /home/trong/PC/gatk/gatk
      4. Vendor official wrapper (may lack dump tools)
    """
    env = os.environ.get("GATK_BIN")
    if env:
        p = Path(env)
        if p.is_file():
            return p
    overlay_launcher = VENDOR_DIR / "gatk_dump_launcher"
    overlay_jar = VENDOR_DIR / "gatk-dump-overlay.jar"
    if overlay_launcher.is_file() and overlay_jar.is_file():
        return overlay_launcher
    patched = Path("/home/trong/PC/gatk/gatk")
    if patched.is_file() and os.access(patched, os.X_OK):
        return patched
    return gatk_wrapper()


def gatk_subprocess_env() -> dict[str, str]:
    """
    Environment for GATK JVMs that only touch local files.

    Every GATK start initialises the Google Cloud Storage NIO provider, and
    google-cloud-java then asks the GCE metadata server
    (``metadata.google.internal``) for a default project id and for
    credentials. Off GCE each of those is a DNS lookup that can hang before
    GATK does any work (measured here: ~12.6 s per JVM start, main thread in
    ``ServiceOptions.getDefaultProjectId`` / ``ComputeEngineCredentials.isOnGce``).

    Supplying a project id and disabling the GCE probe skips both lookups. Both
    are needed: either one alone still stalls. Neither value is used unless a
    ``gs://`` path is read, so tool output is unchanged. Values already present
    in the environment win, so a real GCS setup can still override them.
    """
    env = dict(os.environ)
    env.setdefault("GOOGLE_CLOUD_PROJECT", "gatk-hc-local")
    env.setdefault("NO_GCE_CHECK", "true")
    return env


def default_java_options(xmx: str | None = None) -> str:
    """
    JVM flags compatible with GATK 4.5.0.0 defaults.

    Performance-oriented but semantics-neutral (GC/heap only).
    """
    heap = xmx or os.environ.get("GATK_HC_JAVA_XMX", "4g")
    # G1GC + string dedup are common GATK recommendations; do not alter HC math.
    return f"-Xmx{heap} -XX:+UseG1GC -XX:+UseStringDeduplication"
