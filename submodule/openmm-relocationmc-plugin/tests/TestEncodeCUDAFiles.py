# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Exercise kernel embedding without requiring a CUDA toolkit or device."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--cxx", default="c++")
    args = parser.parse_args()
    cuda = Path(__file__).resolve().parents[1] / "platforms" / "cuda"
    name = "CudaRelocationMCKernelSources"
    # Keep artifacts under the current build directory, including when run in
    # restricted workspaces. Spaces also exercise quoting in the generator.
    with tempfile.TemporaryDirectory(prefix="kernel embedding ", dir=Path.cwd()) as tmp:
        root = Path(tmp)
        source, output = root / "source", root / "output"
        (source / "kernels").mkdir(parents=True)
        output.mkdir()
        for suffix in ("cpp.in", "h.in"):
            shutil.copyfile(cuda / "src" / f"{name}.{suffix}", source / f"{name}.{suffix}")
        kernels = {
            "alpha": b'// quotes " and backslash \\\nint a; int b;\n\n// ${value} @literal@\n',
            "beta": b'// CRLF\r\n#define STEP(x) \\\r\n    x;\r\n',
        }
        for key, value in kernels.items():
            (source / "kernels" / f"{key}.cu").write_bytes(value)
        command = [args.cmake, f"-DCUDA_SOURCE_DIR={source}",
                   f"-DCUDA_SOURCE_CLASS={name}",
                   f"-DCUDA_KERNELS_CPP={output / (name + '.cpp')}",
                   f"-DCUDA_KERNELS_H={output / (name + '.h')}",
                   "-P", str(cuda / "EncodeCUDAFiles.cmake")]
        subprocess.run(command, check=True)
        generated = [output / f"{name}.{suffix}" for suffix in ("cpp", "h")]
        original = [(p.read_bytes(), p.stat().st_mtime_ns) for p in generated]
        subprocess.run(command, check=True)
        assert original == [(p.read_bytes(), p.stat().st_mtime_ns) for p in generated], \
            "An unchanged rerun must preserve output contents and timestamps"
        harness = output / "main.cpp"
        harness.write_text(f'#include "{name}.h"\n#include <iostream>\n'
                           f'using OpenMM::RelocationMCPlugin::{name};\n'
                           f'int main() {{ std::cout << {name}::alpha << char(0) << {name}::beta; }}\n')
        executable = output / "embedded-kernels"
        subprocess.run([args.cxx, "-std=c++17", str(generated[0]), str(harness),
                        "-o", str(executable)], check=True)
        actual = subprocess.check_output([str(executable)])
        # CMake's text reader normalizes CRLF line endings to LF.
        expected = (kernels["alpha"] + b"\0" + kernels["beta"]).replace(b"\r\n", b"\n")
        assert actual == expected, f"Embedded kernel mismatch: {actual!r} != {expected!r}"
        (source / "kernels" / "beta.cu").unlink()
        (source / "kernels" / "alpha.cu").write_text("int changed;\n")
        subprocess.run(command, check=True)
        assert "::beta" not in generated[0].read_text()
        assert " beta;" not in generated[1].read_text()
        assert generated[0].read_text().count(f"{name}::alpha") == 1
        assert "int changed;" in generated[0].read_text()
    print("Kernel embedding regression passed")


if __name__ == "__main__":
    main()
