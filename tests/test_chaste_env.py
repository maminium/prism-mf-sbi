"""Python <-> C++ environment-variable contract (no Chaste build needed)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YAN_HPP = ROOT / "chaste" / "nonproliferating_vertex" / "src" / "YanVertexTissueConfig.hpp"
PROLIF_CPP = ROOT / "chaste" / "proliferating_vertex" / "src" / "PrismVertexTissueConfig.cpp"


def _cpp_yan_keys() -> set[str]:
    text = YAN_HPP.read_text()
    keys = set(re.findall(r'"([A-Z][A-Z0-9_]+)"', text))
    return keys - {"PRISM_VERTEX_YAN_"}


class PupalEnvContractTest(unittest.TestCase):
    def test_python_key_list_matches_cpp(self) -> None:
        from prism_vertex.simulator.nonproliferating.fidelities import YAN_CHASTE_ENV_KEYS

        self.assertEqual(set(YAN_CHASTE_ENV_KEYS), _cpp_yan_keys())

    def test_cpp_reads_prism_prefix(self) -> None:
        self.assertIn('"PRISM_VERTEX_YAN_"', YAN_HPP.read_text())

    def test_every_fidelity_env_is_read_by_cpp(self) -> None:
        from prism_vertex.simulator.nonproliferating.fidelities import ALL_FIDELITIES, YAN_ENV_PREFIX

        cpp = _cpp_yan_keys()
        for fid, spec in ALL_FIDELITIES.items():
            env = spec.apply_to_env({})
            prism = {k[len(YAN_ENV_PREFIX):] for k in env if k.startswith(YAN_ENV_PREFIX)}
            self.assertTrue(prism, fid)
            self.assertLessEqual(prism, cpp, f"{fid}: Python sets keys C++ never reads: {prism - cpp}")

    @unittest.skipUnless(shutil.which("g++"), "g++ not available")
    def test_cpp_lookup_compiled(self) -> None:
        """Compile the header's own Lookup() body in isolation and exercise it."""
        text = YAN_HPP.read_text()
        m = re.search(r"static const char\* Lookup\(const char\* key\)\s*\{.*?\n    \}", text, re.S)
        self.assertIsNotNone(m, "Lookup() not found in YanVertexTissueConfig.hpp")
        src = (
            "#include <cstdlib>\n#include <string>\n#include <cstdio>\n"
            "struct Cfg {\n" + m.group(0) + "\n};\n"
            'int main(int argc, char** argv){ const char* v = Cfg::Lookup(argv[1]);'
            ' std::printf("%s", v ? v : "<null>"); return 0; }\n'
        )
        with tempfile.TemporaryDirectory() as td:
            cpp = Path(td) / "lookup.cpp"
            exe = Path(td) / "lookup"
            cpp.write_text(src)
            subprocess.run(["g++", "-std=c++11", "-o", str(exe), str(cpp)], check=True)

            def run(env_extra: dict[str, str]) -> str:
                env = {k: v for k, v in os.environ.items() if "_YAN_" not in k}
                env.update(env_extra)
                return subprocess.run([str(exe), "DT"], env=env, capture_output=True, text=True, check=True).stdout

            self.assertEqual(run({}), "<null>")
            self.assertEqual(run({"PRISM_VERTEX_YAN_DT": "0.05"}), "0.05")
            self.assertEqual(run({"YAN_DT": "0.02"}), "<null>")


class TimestepModeTest(unittest.TestCase):
    def test_model_defaults(self) -> None:
        from prism_vertex.simulator.timestep_mode import resolve_timestep_mode

        self.assertEqual(resolve_timestep_mode("proliferating_vertex", {}), "adaptive")
        self.assertEqual(resolve_timestep_mode("nonproliferating_vertex", {}), "fixed")

    def test_mode_overrides(self) -> None:
        from prism_vertex.simulator.timestep_mode import resolve_timestep_mode

        self.assertEqual(resolve_timestep_mode("proliferating_vertex", {"PRISM_VERTEX_TIMESTEP_MODE": "fixed"}), "fixed")
        self.assertEqual(
            resolve_timestep_mode("nonproliferating_vertex", {"PRISM_VERTEX_TIMESTEP_MODE": "adaptive"}), "adaptive"
        )
        self.assertEqual(resolve_timestep_mode("proliferating_vertex", {"PRISM_VERTEX_DISABLE_ADAPTIVE_DT": "1"}), "fixed")
        with self.assertRaises(ValueError):
            resolve_timestep_mode("proliferating_vertex", {"PRISM_VERTEX_TIMESTEP_MODE": "bogus"})

    def test_fidelity_env_carries_switch(self) -> None:
        from prism_vertex.simulator import fidelities as prolif
        from prism_vertex.simulator.nonproliferating import fidelities as pupal

        spec = next(iter(prolif.ALL_FIDELITIES.values()))
        self.assertEqual(spec.apply_to_env({})["PRISM_VERTEX_DISABLE_ADAPTIVE_DT"], "0")
        self.assertEqual(
            spec.apply_to_env({"PRISM_VERTEX_TIMESTEP_MODE": "fixed"})["PRISM_VERTEX_DISABLE_ADAPTIVE_DT"], "1"
        )
        pspec = next(iter(pupal.ALL_FIDELITIES.values()))
        self.assertEqual(pspec.apply_to_env({})["PRISM_VERTEX_YAN_DISABLE_ADAPTIVE_DT"], "1")
        self.assertEqual(
            pspec.apply_to_env({"PRISM_VERTEX_TIMESTEP_MODE": "adaptive"})["PRISM_VERTEX_YAN_DISABLE_ADAPTIVE_DT"], "0"
        )

    def test_proliferating_cpp_reads_switch(self) -> None:
        self.assertIn("PRISM_VERTEX_DISABLE_ADAPTIVE_DT", PROLIF_CPP.read_text())


if __name__ == "__main__":
    unittest.main()
