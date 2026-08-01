import importlib.util
import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE_NAME = "krea2_unidepth"


def load_module(name, path, package=False):
    locations = [str(path.parent)] if package else None
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=locations)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


load_module(PACKAGE_NAME, ROOT / "__init__.py", package=True)
load_module(f"{PACKAGE_NAME}.tests", ROOT / "tests" / "__init__.py", package=True)

suite = unittest.TestSuite()
loader = unittest.TestLoader()
for test_name in (
    "test_geometry",
    "test_conditioning",
    "test_lora_control",
    "test_nodes",
    "test_native_krea2",
):
    module = load_module(
        f"{PACKAGE_NAME}.tests.{test_name}",
        ROOT / "tests" / f"{test_name}.py",
    )
    suite.addTests(loader.loadTestsFromModule(module))

result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
