# Run: python3 decompile.py <samples_dir> <results_dir>


import argparse
import hashlib
import os
import shutil
import signal
import struct
import subprocess
import tempfile
from pathlib import Path

GHIDRA_SCRIPT = """
import java.io.File;
import java.io.PrintWriter;
import ghidra.app.script.GhidraScript;
import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileResults;
import ghidra.program.model.listing.Function;

public class DecompileExport extends GhidraScript {
    @Override
    protected void run() throws Exception {
        DecompInterface d = new DecompInterface();
        d.openProgram(currentProgram);
        File out = new File(getScriptArgs()[0]);
        try (PrintWriter w = new PrintWriter(out, "UTF-8")) {
            w.println("// Source: " + currentProgram.getName());
            w.println("// Format: " + currentProgram.getExecutableFormat());
            for (Function f : currentProgram.getFunctionManager().getFunctions(true)) {
                DecompileResults r = d.decompileFunction(f, 60, monitor);
                w.println("\\n// ---- " + f.getName() + " @ " + f.getEntryPoint() + " ----");
                w.println(r.decompileCompleted() ? r.getDecompiledFunction().getC()
                                                 : "// decompile failed: " + r.getErrorMessage());
            }
        } finally { d.dispose(); }
    }
}
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_import(sample: Path, workdir: Path) -> Path:
    try:
        with sample.open("rb") as f:
            head = f.read(64)
            if len(head) < 64 or head[:2] != b"MZ":
                return sample
            pe = struct.unpack_from("<I", head, 0x3C)[0]
            f.seek(pe)
            if f.read(4) != b"PE\0\0":
                return sample
            machine = struct.unpack("<H", f.read(2))[0]
            f.seek(pe + 24)
            opt_magic = struct.unpack("<H", f.read(2))[0]
            f.seek(pe + 0x5C)
            subsystem = struct.unpack("<H", f.read(2))[0]
    except (OSError, struct.error):
        return sample
    fixes = {}
    if machine == 0 and opt_magic in (0x10B, 0x20B):
        fixes[pe + 4] = 0x14C if opt_magic == 0x10B else 0x8664
    if subsystem == 0:
        fixes[pe + 0x5C] = 3
    if not fixes:
        return sample
    dst_dir = workdir / "in"
    dst_dir.mkdir()
    dst = dst_dir / sample.name
    shutil.copyfile(sample, dst)
    with dst.open("r+b") as f:
        for off, val in fixes.items():
            f.seek(off)
            f.write(struct.pack("<H", val))
    return dst


def is_dotnet(sample: Path) -> bool:
    try:
        with sample.open("rb") as f:
            head = f.read(64)
            if len(head) < 64 or head[:2] != b"MZ":
                return False
            pe = struct.unpack_from("<I", head, 0x3C)[0]
            f.seek(pe)
            if f.read(4) != b"PE\0\0":
                return False
            f.seek(pe + 24)
            magic = struct.unpack("<H", f.read(2))[0]
            if magic not in (0x10B, 0x20B):
                return False
            dirs = pe + 24 + (96 if magic == 0x10B else 112)
            f.seek(dirs - 4)
            if struct.unpack("<I", f.read(4))[0] <= 14:
                return False
            f.seek(dirs + 14 * 8)
            rva, size = struct.unpack("<II", f.read(8))
            return rva != 0 and size != 0
    except (OSError, struct.error):
        return False


def decompile_dotnet(sample: Path, out_cs: Path, log_path: Path, ilspy: Path, timeout: int) -> None:
    with tempfile.TemporaryDirectory(prefix="ilspy_in_") as tmp, \
            log_path.open("wb") as log, out_cs.open("wb") as out:
        target = prepare_import(sample, Path(tmp))
        p = subprocess.Popen([str(ilspy), str(target)], stdout=out, stderr=log,
                             start_new_session=True)
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            raise
    if p.returncode != 0:
        raise RuntimeError(f"ilspycmd exit {p.returncode}, see {log_path}")
    if out_cs.stat().st_size == 0:
        raise RuntimeError(f"no output produced, see {log_path}")


def decompile(sample: Path, out_c: Path, log_path: Path, headless: Path, scripts: Path,
              timeout: int, ram_gb: int) -> None:
    env = {**os.environ, "_JAVA_OPTIONS": f"-Xmx{ram_gb}g -Djava.awt.headless=true"}
    with tempfile.TemporaryDirectory(prefix="ghidra_proj_") as proj, log_path.open("wb") as log:
        import_path = prepare_import(sample, Path(proj))
        cmd = [
            str(headless), proj, "proj",
            "-import", str(import_path),
            "-scriptPath", str(scripts),
            "-postScript", "DecompileExport.java", str(out_c),
            "-analysisTimeoutPerFile", str(timeout),
            "-deleteProject",
        ]

        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            p.wait(timeout=timeout * 4)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            raise

    if p.returncode != 0:
        raise RuntimeError(f"ghidra exit {p.returncode}, see {log_path}")
    if not out_c.is_file() or out_c.stat().st_size == 0:
        raise RuntimeError(f"no output produced, see {log_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples_dir", type=Path)
    ap.add_argument("results_dir", type=Path)
    args = ap.parse_args()

    timeout = 300
    ram_gb = 4

    samples = args.samples_dir.resolve()
    results = args.results_dir.resolve()
    if not samples.is_dir():
        ap.error(f"not a directory: {samples}")
    if results == samples or samples in results.parents:
        ap.error("results_dir must be outside samples_dir")

    headless = Path(os.environ.get("GHIDRA_INSTALL_DIR", "/opt/ghidra_12.2_PUBLIC")) / "support" / "analyzeHeadless"
    if not headless.is_file():
        ap.error(f"{headless} not found (set GHIDRA_INSTALL_DIR)")

    ilspy = Path(os.environ.get("ILSPYCMD", str(Path.home() / "tools" / "ilspycmd")))

    results.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ghidra_scripts_") as scripts_dir:
        scripts = Path(scripts_dir)
        (scripts / "DecompileExport.java").write_text(GHIDRA_SCRIPT, encoding="utf-8")
        ok = failed = 0
        for sample in sorted(p for p in samples.rglob("*") if p.is_file()):
            folder = results / sample.name
            if folder.exists():
                folder = results / f"{sample.name}.{sha256(sample)[:8]}"
            folder.mkdir(exist_ok=True)
            try:
                if is_dotnet(sample):
                    if not ilspy.is_file():
                        raise RuntimeError(f".NET sample but ilspycmd not found at {ilspy} (set ILSPYCMD)")
                    decompile_dotnet(sample, folder / f"{sample.name}.cs", folder / "ilspy.log",
                                     ilspy, timeout)
                    print(f"ok      {sample.name}  (.NET -> C#)")
                else:
                    decompile(sample, folder / f"{sample.name}.c", folder / "ghidra.log",
                              headless, scripts, timeout, ram_gb)
                    print(f"ok      {sample.name}")
                ok += 1
            except Exception as exc:
                (folder / "error.txt").write_text(str(exc), encoding="utf-8")
                print(f"FAILED  {sample.name}  (see {folder})")
                failed += 1
    print(f"done: {ok} ok, {failed} failed -> {results}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
