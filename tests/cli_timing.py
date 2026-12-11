from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
TIMING = re.compile(r"^(extraction|optimization|emission|total): ([0-9.]+) s", re.M)


def main() -> None:
    compiler = str(Path(sys.argv[1]).resolve())
    with TemporaryDirectory(prefix="zgc-timing-") as directory:
        work = Path(directory)
        common = ["--cache-dir", str(work / "cache")]

        def check(stage: str, source: Path, destination: Path, expected: list[str], *options: str) -> None:
            result = subprocess.run(
                [compiler, stage, str(source), "-o", str(destination), *common, *options, "--time"],
                cwd=ROOT, capture_output=True, text=True,
            )
            assert result.returncode == 0, result.stderr
            assert result.stdout.strip() == str(destination), result.stdout
            assert destination.is_file()
            rows = TIMING.findall(result.stderr)
            assert [name for name, _ in rows] == expected, result.stderr
            durations = dict((name, float(value)) for name, value in rows)
            # In particular, extraction nested inside optimization must not
            # also inflate the optimization duration.
            measured = sum(value for name, value in durations.items() if name != "total")
            assert measured <= durations["total"] + 0.005, result.stderr

        malformed = work / "malformed.zgir"
        for source, line in (
            ("zgir 1\n\n# skipped line\n%0 = unknown_op()\noutputs = [%0]\n", 4),
            ("zgir 1\n%0 = relu(%1)\noutputs = [%0]\n", 2),
            ("zgir 1\n%0 = full(dtype=f32, shape=[2]], value=0)\noutputs = [%0]\n", 2),
            ('{\n  "version": ?\n}\n', 2),
        ):
            malformed.write_text(source, encoding="utf-8")
            failed = subprocess.run(
                [compiler, "optimize", str(malformed), *common],
                cwd=ROOT, capture_output=True, text=True,
            )
            assert failed.returncode == 1, failed.stderr
            assert failed.stderr.strip() == f"{malformed}:{line}: malformed ZGIR", failed.stderr

        check(
            "compile", ROOT / "tests/fixtures/plan_model.zig", work / "model.a",
            ["extraction", "optimization", "emission", "total"], "--artifact", "static",
        )
        semantic = work / "semantic.zgir"
        check(
            "extract", ROOT / "bindings/tests/fixtures/smoke.zgir", semantic,
            ["extraction", "total"], "--zig", "/unused-zig",
        )
        executable = work / "executable.zgir.zig"
        check(
            "optimize", semantic, executable, ["optimization", "total"],
            "--zig", "/unused-zig",
        )
        check("emit", executable, work / "replayed.a", ["emission", "total"], "--artifact", "static")
        selected = executable.read_bytes()
        failed = subprocess.run(
            [compiler, "optimize", str(semantic), "-o", str(executable), *common,
             "--frontier-index", "999999"],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert failed.returncode != 0, failed.stdout
        assert "InvalidFrontierIndex" in failed.stderr, failed.stderr
        assert executable.read_bytes() == selected

        quiet = subprocess.run(
            [compiler, "optimize", str(semantic), "-o", str(executable), *common],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert quiet.returncode == 0, quiet.stderr
        assert not TIMING.search(quiet.stderr), quiet.stderr


if __name__ == "__main__":
    main()
