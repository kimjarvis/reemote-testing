"""Metaclass generating one test method per fixture file."""

from pathlib import Path

import yaml


class TestGenerator(type):
    """Collect a directory of YAML/JSON fixture files into test methods."""

    def __new__(
        cls,
        name,
        bases,
        attrs,
        tests_dir: Path = Path("tests"),
        test_prefix: str = "testgen_",
        test_method: str = "_test",
    ):
        test_suffixes = {".yaml", ".yml", ".json"}
        test_files = sorted(
            (f for f in tests_dir.iterdir() if f.suffix in test_suffixes),
            key=lambda f: f.name,
        )

        seen_stems = {}
        for test_file in test_files:
            if test_file.stem in seen_stems:
                raise ValueError(
                    f"Duplicate fixture stem {test_file.stem!r} in {tests_dir}: "
                    f"{seen_stems[test_file.stem].name} and {test_file.name}"
                )
            seen_stems[test_file.stem] = test_file

        def gen_test(test_name, test_file):
            def test(self):
                test_data = yaml.safe_load(test_file.read_text(encoding="utf-8"))
                getattr(self, test_method)(test_name, test_data)

            return test

        for test_file in test_files:
            test_name = test_file.stem
            method_name = f"{test_prefix}{test_name}"
            attrs[method_name] = gen_test(test_name, test_file)

        return type.__new__(cls, name, bases, attrs)
