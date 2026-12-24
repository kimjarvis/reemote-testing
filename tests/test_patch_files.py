"""Tests for local filesystem patching."""

import os
import types
from pathlib import Path

import pytest

from reemote_testing import util


def test_patch_files_probes_files_dirs_links():
    data = {
        "files": {"/local.txt": "data"},
        "dirs": {"sub": {"files": {"a.txt": "x"}}},
        "links": {"ln": "/target"},
    }
    with util.patch_files(data):
        assert os.path.isfile("/local.txt")
        assert not os.path.isfile("/missing")
        assert os.path.isdir("/sub")
        assert os.path.islink("/ln")
        assert os.readlink("/ln") == "/target"
        assert os.path.exists("/local.txt")
        assert Path("/local.txt").exists()
        assert Path("/local.txt").is_file()
        assert Path("/local.txt").read_text() == "data"
        assert Path("/local.txt").read_bytes() == b"data"
        assert Path("/sub").is_dir()
        assert list(os.walk("/sub")) == [("/sub", [], ["a.txt"])]
        info = os.stat("/local.txt")
        assert info.st_mode & 0o777 == 0o644


def test_patch_files_get_file_reads_backed_data():
    patcher = util.patch_files({"files": {"/f": "abc"}})
    handle = patcher.get_file("/f")
    assert handle.read() == "abc"
    with pytest.raises(OSError):
        patcher.get_file("/missing")


def test_patch_files_enametoolong():
    long_name = "/" + "a" * 300
    with util.patch_files({}):
        with pytest.raises(OSError):
            Path(long_name).exists()
        assert os.path.exists(long_name) is False


def test_patch_files_patches_module_surface():
    module = types.ModuleType("fake_module")
    module.exists = os.path.exists
    with util.patch_files({"files": {"/f": "abc"}}, module=module):
        assert module.exists("/f") is True
        assert module.open("/f").read() == "abc"
