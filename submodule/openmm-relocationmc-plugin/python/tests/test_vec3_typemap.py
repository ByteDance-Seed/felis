# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Exercise the production SWIG typemap and helper in a minimal extension.

Requires SWIG, a C++ compiler, Python headers and OpenMM headers (OPENMM_DIR,
default /usr/local/openmm). No OpenMM Python package or GPU is required.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import unittest


class Vec3TypemapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        swig = shutil.which("swig")
        compiler = shutil.which("c++")
        include = Path(os.environ.get("OPENMM_DIR", "/usr/local/openmm")) / "include"
        if not swig or not compiler or not (include / "openmm/Vec3.h").exists():
            raise unittest.SkipTest("SWIG, C++ compiler and OpenMM headers required")
        cls.temp = tempfile.TemporaryDirectory(prefix="relocationmc-typemap-", dir=Path.cwd())
        cls.addClassCleanup(cls.temp.cleanup)
        directory = Path(cls.temp.name)
        source = (Path(__file__).resolve().parents[1] / "relocationmc_plugin.i").read_text()
        typemap = re.search(r"%typemap\(out\) std::vector<Vec3>\* \{.*?\n\}", source, re.S).group(0)
        helper = source[source.index("PyObject* copyVVec3ToList("):source.index("\nint isNumpyAvailable()")]
        # Compile the exact production helper and typemap, with a tiny fixture
        # providing both valid and null vector pointers that the public API
        # does not normally produce.
        interface = """%module vec3_fixture
%include "std_vector.i"
%{
#include <vector>
#include "openmm/Vec3.h"
namespace OpenMM {
""" + helper + """
}
using namespace OpenMM;
%}
""" + typemap + """
%inline %{
namespace OpenMM {
std::vector<Vec3>* sample(bool missing) {
    static std::vector<Vec3> values {Vec3(1, 2, 3), Vec3(4, 5, 6)};
    return missing ? NULL : &values;
}
}
%}
"""
        (directory / "fixture.i").write_text(interface)
        subprocess.run([swig, "-c++", "-python", "-o", str(directory / "fixture.cpp"),
                        str(directory / "fixture.i")], check=True, capture_output=True, text=True)
        output = directory / ("_vec3_fixture" + sysconfig.get_config_var("EXT_SUFFIX"))
        command = [compiler, "-shared", "-fPIC", "-std=c++11",
                   "-I" + sysconfig.get_path("include"), "-I" + str(include),
                   str(directory / "fixture.cpp"), "-o", str(output)]
        if sys.platform == "darwin":
            command.extend(["-undefined", "dynamic_lookup"])
        subprocess.run(command, check=True, capture_output=True, text=True)

    def run_fixture(self, assertions):
        # Removing an extension from sys.modules does not dlclose it.  Import
        # only in a child that exits before TemporaryDirectory cleanup, so NFS
        # does not retain a .nfs* file for a still-mapped shared library.
        setup = """
import gc
import sys
import types
import unittest
import weakref
sys.path.insert(0, sys.argv[1])
import vec3_fixture as fixture
module = types.ModuleType("openmm")
module.Vec3 = lambda *args: tuple(args)
sys.modules["openmm"] = module
check = unittest.TestCase()
"""
        result = subprocess.run(
            [sys.executable, "-c", setup + textwrap.dedent(assertions), self.temp.name],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(0, result.returncode,
                         "Vec3 fixture failed:\n" + result.stdout + result.stderr)

    def test_null_vector_returns_none_without_looking_up_vec3(self):
        self.run_fixture("""
            del module.Vec3
            check.assertIsNone(fixture.sample(True))
        """)

    def test_valid_vector_preserves_values(self):
        self.run_fixture("""
            check.assertEqual([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)], fixture.sample(False))
        """)

    def test_missing_vec3_propagates_attribute_error(self):
        self.run_fixture("""
            del module.Vec3
            with check.assertRaises(AttributeError):
                fixture.sample(False)
        """)

    def test_non_callable_vec3_propagates_type_error(self):
        self.run_fixture("""
            module.Vec3 = 42
            with check.assertRaises(TypeError):
                fixture.sample(False)
        """)

    def test_constructor_failure_releases_partial_list_and_callable(self):
        self.run_fixture("""
            references = []

            class Item:
                pass

            def constructor(*args):
                if args[0] == 4:
                    raise ValueError("Vec3 construction failed")
                item = Item()
                references.append(weakref.ref(item))
                return item

            module.Vec3 = constructor
            refcount = sys.getrefcount(constructor)
            for _ in range(10):
                with check.assertRaisesRegex(ValueError, "Vec3 construction failed"):
                    fixture.sample(False)
            gc.collect()
            check.assertTrue(all(reference() is None for reference in references))
            check.assertEqual(refcount, sys.getrefcount(constructor))
        """)


if __name__ == "__main__":
    unittest.main()
