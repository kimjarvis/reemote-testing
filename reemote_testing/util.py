"""Fixtures, value helpers and command normalization for reemote tests."""

from __future__ import annotations

import copy
import dataclasses
import enum
import errno
import json
import os
import re
import types
import typing
from collections.abc import Callable
from datetime import UTC, date, datetime
from inspect import Parameter, signature
from io import BytesIO, StringIO
from os import path
from pathlib import Path
from typing import Any
from unittest.mock import patch

from reemote.commands import Command, StringCommand, TransferCommand, WaitCommand
from reemote.core import FactCache
from reemote.hosts import Host


class UnseededShellError(RuntimeError):
    """Raised when FixtureHost runs a shell no fixture case seeded."""


def parse_value(value):
    """Convert JSON types to more complex Python types because JSON is lacking."""

    if isinstance(value, str):
        if value.startswith("datetime:"):
            return datetime.fromisoformat(value[9:])
        if value.startswith("path:"):
            return Path(value[5:])
        if value.startswith("io:"):
            return StringIO(value[3:])
        if value.startswith("bytesio:"):
            return BytesIO(value[8:].encode("utf-8"))
        return value

    if isinstance(value, list):
        if value and value[0] == "set:":
            return {parse_value(item) for item in value[1:]}
        return [parse_value(item) for item in value]

    if isinstance(value, dict):
        return {key: parse_value(item) for key, item in value.items()}

    return value


def _is_plain_instance(value, annotation):
    """True when value is already an instance of a concrete, non-generic type
    that is neither an enum nor a dataclass (e.g. str/int)."""
    return (
        isinstance(annotation, type)
        and typing.get_origin(annotation) is None
        and not issubclass(annotation, enum.Enum)
        and not dataclasses.is_dataclass(annotation)
        and not isinstance(value, (StringIO, BytesIO))
        and isinstance(value, annotation)
    )


def _coerce_value(value, annotation):
    """Coerce a JSON-decoded value to annotation when it is an enum, dataclass
    or container of those; anything else (or unresolved) passes through."""
    if value is None or annotation is None:
        return value

    origin = typing.get_origin(annotation)

    # Optional[...] / "X | Y".
    if origin in (typing.Union, types.UnionType):
        members = [m for m in typing.get_args(annotation) if m is not type(None)]
        if any(_is_plain_instance(value, member) for member in members):
            return value
        for member in members:
            member_origin = typing.get_origin(member) or member
            if member_origin is dict and not isinstance(value, dict):
                continue
            if member_origin in (list, tuple, set) and not isinstance(
                value, (list, tuple, set)
            ):
                continue
            return _coerce_value(value, member)
        return value

    # Enum: construct by value (StrEnum / IntEnum / ...).
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        try:
            return annotation(value)
        except (ValueError, TypeError):
            return value

    # Dataclass: build it, recursing into field annotations.
    if dataclasses.is_dataclass(annotation) and isinstance(value, dict):
        try:
            field_hints = typing.get_type_hints(annotation)
        except (NameError, TypeError):
            field_hints = {}
        return annotation(
            **{
                key: _coerce_value(val, field_hints.get(key))
                for key, val in value.items()
            }
        )

    # dict[K, V] / list[V] / tuple[...] / set[V]: coerce the contents.
    if origin is dict and isinstance(value, dict):
        args = typing.get_args(annotation)
        value_type = args[1] if len(args) == 2 else None
        return {
            key: _coerce_value(val, value_type) for key, val in value.items()
        }
    if origin is list and isinstance(value, list):
        args = typing.get_args(annotation)
        value_type = args[0] if args else None
        return [_coerce_value(val, value_type) for val in value]
    if origin is set and isinstance(value, (list, tuple, set)):
        args = typing.get_args(annotation)
        value_type = args[0] if args else None
        return {_coerce_value(val, value_type) for val in value}
    if origin is tuple and isinstance(value, (list, tuple)):
        args = typing.get_args(annotation)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce_value(val, args[0]) for val in value)
        return tuple(
            _coerce_value(val, args[index] if index < len(args) else None)
            for index, val in enumerate(value)
        )

    return value


def _op_call_signature(op_func):
    """Operation signature with the leading ctx parameter removed."""
    sig = signature(op_func)
    params = list(sig.parameters.values())
    if params and params[0].name == "ctx":
        params = params[1:]
    return sig.replace(parameters=params)


def coerce_operation_arguments(op_func, args, kwargs):
    """Coerce an operation's JSON args/kwargs to its annotated parameter types."""
    call_sig = _op_call_signature(op_func)
    call_sig.bind_partial(*args, **kwargs)

    try:
        hints = typing.get_type_hints(op_func)
    except (NameError, TypeError):
        hints = dict(getattr(op_func, "__annotations__", {}))

    positional_params = [
        name
        for name, param in call_sig.parameters.items()
        if param.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
    ]
    coerced_args = [
        _coerce_value(value, hints.get(positional_params[i]))
        if i < len(positional_params)
        else value
        for i, value in enumerate(args)
    ]
    coerced_kwargs = {
        key: _coerce_value(value, hints.get(key))
        for key, value in kwargs.items()
    }
    return coerced_args, coerced_kwargs


def canonical_mapping_key(key):
    """Stable string form of a non-string mapping key."""
    if isinstance(key, str):
        return key
    if isinstance(key, enum.Enum):
        return canonical_mapping_key(key.value)
    if isinstance(key, tuple):
        return json.dumps(
            list(key),
            default=lambda obj: obj.value if isinstance(obj, enum.Enum) else str(obj),
        )
    if key is None:
        return "null"
    if isinstance(key, bool):
        return "true" if key else "false"
    return str(key)


def bytes_to_text(data: bytes) -> str:
    """UTF-8 decode bytes, falling back to a deterministic hex encoding."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.hex()


def json_default(obj: Any) -> Any:
    """JSON encoder for fact results and fixture comparisons."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, (set, frozenset)):
        try:
            return sorted(obj)
        except TypeError:
            return list(obj)
    if isinstance(obj, os.PathLike):
        return str(obj)
    if isinstance(obj, bytes):
        return bytes_to_text(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _jsonable_key(key: Any) -> Any:
    if key is None or isinstance(key, (str, int, float, bool)):
        return key
    return canonical_mapping_key(key)


def _to_jsonable(data: Any) -> Any:
    """Normalise a fact result so json.dumps can encode it."""
    if dataclasses.is_dataclass(data) and not isinstance(data, type):
        data = dataclasses.asdict(data)
    if isinstance(data, dict):
        return {_jsonable_key(key): _to_jsonable(value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [_to_jsonable(value) for value in data]
    return data


def json_roundtrip(data: Any) -> Any:
    """Normalize a fact result to plain JSON values via JSON round-trip."""
    return json.loads(json.dumps(_to_jsonable(data), default=json_default))


def _fact_namespace(fact_cls) -> str:
    module = getattr(fact_cls, "__module__", "") or ""
    if module.startswith("reemote.modules."):
        return module.removeprefix("reemote.modules.").split(".")[0]
    return module.rsplit(".", 1)[-1] if module else ""


def fact_name_for(fact_cls) -> str:
    """Canonical '<namespace>.<ClassName>' key name for a fact class."""
    return f"{_fact_namespace(fact_cls)}.{fact_cls.__name__}"


def fact_composite_key(fact_name: str, kwargs_str: str) -> str:
    """Composite fixture key used when a fact call carries arguments."""
    return f"{fact_name} {kwargs_str}" if kwargs_str else fact_name


def fact_kwargs_str(fact_cls, args=(), kwargs=None) -> str:
    """Canonical 'k=v, ...' argument string for a fact fixture lookup."""
    kwargs = kwargs or {}
    sig = signature(fact_cls.process)
    params = list(sig.parameters.values())
    if params and params[0].name == "host":
        params = params[1:]
    call_sig = sig.replace(parameters=params)
    bound = call_sig.bind_partial(*args, **kwargs)
    bound.apply_defaults()
    return ", ".join(
        f"{key}={value}" for key, value in sorted(bound.arguments.items())
    )


def normalize_shell_record(record: Any) -> dict[str, Any]:
    """Normalise a seeded shell result into exit_status/stdout/stderr fields."""
    if isinstance(record, str):
        return {"exit_status": 0, "stdout": record, "stderr": ""}
    if isinstance(record, (list, tuple)):
        return {
            "exit_status": 0,
            "stdout": "\n".join(str(item) for item in record),
            "stderr": "",
        }
    stdout = record.get("stdout", "")
    if stdout is None:
        stdout = ""
    if isinstance(stdout, (list, tuple)):
        stdout = "\n".join(str(item) for item in stdout)
    stderr = record.get("stderr", "")
    if stderr is None:
        stderr = ""
    return {
        "exit_status": record.get("exit_status", 0),
        "stdout": str(stdout),
        "stderr": str(stderr),
    }


def shell_result_namespace(record: Any) -> types.SimpleNamespace:
    """Build a minimal shell result object from a seeded shell record."""
    normalized = normalize_shell_record(record)
    return types.SimpleNamespace(
        exit_status=normalized["exit_status"],
        stdout=normalized["stdout"],
        stderr=normalized["stderr"],
    )


class FixtureHost(Host):
    """Offline Host answering shells from a fixture script.

    Defines no fact seam store attributes, so fact process methods follow
    their real shell path. Every shell path funnels through _run_shell.
    """

    def __init__(
        self,
        name: str = "fixture",
        family: str | None = "Ubuntu",
        *,
        privilege: dict[str, Any] | None = None,
        shell_results: dict[str, dict[str, Any]] | None = None,
        extra: dict[str, Any] | None = None,
    ):
        super().__init__(
            name=name,
            family=family,
            privilege=dict(privilege)
            if privilege is not None
            else {"method": "sudo"},
            extra=dict(extra) if extra is not None else {},
        )
        self.ran_shells: list[str] = []
        self.shell_results: dict[str, dict[str, Any]] = {
            shell: normalize_shell_record(record)
            for shell, record in (shell_results or {}).items()
        }

    def seed_shell(
        self,
        shell: str,
        stdout: str = "",
        *,
        exit_status: int = 0,
        stderr: str = "",
    ) -> None:
        self.shell_results[shell] = normalize_shell_record(
            {"stdout": stdout, "exit_status": exit_status, "stderr": stderr}
        )

    async def privilege_method(self) -> str:
        return self.privilege.get("method", "sudo")

    async def _run_shell(self, shell: str) -> Any:
        self.ran_shells.append(shell)
        if shell not in self.shell_results:
            raise UnseededShellError(
                f"Unseeded shell command in fixture host: {shell}"
            )
        return shell_result_namespace(self.shell_results[shell])


def _is_arg_keyed_mapping(fact_cls, value) -> bool:
    """True when a fixture dict maps 'param=value' keys to per-argument results."""
    if not isinstance(value, dict) or not value:
        return False
    params = list(signature(fact_cls.process).parameters.values())
    if params and params[0].name == "host":
        params = params[1:]
    names = {
        p.name
        for p in params
        if p.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
    }
    return all(
        isinstance(key, str)
        and "=" in key
        and key.split("=", 1)[0] in names
        for key in value
    )


class FixtureFactCache(FactCache):
    """FactCache answering from fixture facts, strictly failing on a miss."""

    def __init__(self, host: Host, facts: dict[str, Any] | None = None, *, phase: str = "prepare"):
        super().__init__(host, phase=phase)
        self.fixture_facts = {
            key: parse_value(value) for key, value in (facts or {}).items()
        }

    async def get(self, fact_cls, *args, **kwargs):
        key = (fact_cls, args, tuple(sorted(kwargs.items())))
        if key in self._data:
            return self._data[key]

        fact_name = fact_name_for(fact_cls)
        kwargs_str = fact_kwargs_str(fact_cls, args, kwargs)
        if kwargs_str:
            for composite_key in (
                fact_composite_key(fact_name, kwargs_str),
                (fact_name, kwargs_str),
            ):
                if composite_key in self.fixture_facts:
                    value = self.fixture_facts[composite_key]
                    self._data[key] = value
                    return value

        if fact_name not in self.fixture_facts:
            raise KeyError(f"Missing test fact: {fact_name} {kwargs_str}")
        raw = self.fixture_facts[fact_name]
        if isinstance(raw, dict) and kwargs_str and kwargs_str in raw:
            value = raw[kwargs_str]
        elif not args and not kwargs:
            value = raw
        elif _is_arg_keyed_mapping(fact_cls, raw):
            raise KeyError(f"Missing test fact: {fact_name} {kwargs_str}")
        else:
            value = raw
        self._data[key] = value
        return value


class FakeFile:
    """Small IO stand-in backed by patched local file data."""

    _read = False
    _data = None

    def __init__(self, name, data=None):
        self._name = name
        self._data = data

    def read(self, *args, **kwargs):
        if self._read is False:
            self._read = True
            if self._data:
                return self._data
            return "_test_data_"
        return ""

    def readlines(self, *args, **kwargs):
        if self._read is False:
            self._read = True
            if self._data:
                return self._data.split()
            return ["_test_data_"]
        return []

    def seek(self, *args, **kwargs):
        pass

    def close(self, *args, **kwargs):
        pass

    def __enter__(self, *args, **kwargs):
        return self

    def __exit__(self, *args, **kwargs):
        pass


def _check_name_too_long(filename):
    # Real filesystems reject path components over NAME_MAX (255 bytes) with
    # ENAMETOOLONG, eg when an inline SSH key is tried as a file path.
    for component in str(filename).split(os.sep):
        if len(os.fsencode(component)) > 255:
            raise OSError(
                errno.ENAMETOOLONG, os.strerror(errno.ENAMETOOLONG), str(filename)
            )


class patch_files:
    """Patch local filesystem probes to answer from a fixture description."""

    def __init__(self, local_files, module=None):
        directories, files, files_data, symlinks = self._parse_local_files(
            local_files or {}
        )
        self._files = files
        self._files_data = files_data
        self._directories = directories
        self._symlinks = symlinks
        self._module = module
        self.patches = []

    @staticmethod
    def _parse_local_files(local_files, prefix="/"):
        files = []
        files_data = {}
        directories = {}
        symlinks = {}

        prefix = path.normpath(prefix)

        for filename, file_data in local_files.get("files", {}).items():
            filepath = path.join(prefix, filename)
            files.append(filepath)
            files_data[filepath] = file_data

        for linkname, link_target in local_files.get("links", {}).items():
            linkpath = path.join(prefix, linkname)
            symlinks[linkpath] = link_target

        for dirname, dir_files in local_files.get("dirs", {}).items():
            sub_dirname = path.join(prefix, dirname)
            sub_directories, sub_files, sub_files_data, sub_symlinks = (
                patch_files._parse_local_files(dir_files, sub_dirname)
            )
            files.extend(sub_files)
            files_data.update(sub_files_data)
            symlinks.update(sub_symlinks)
            directories[sub_dirname] = {
                "files": list(dir_files.get("files", {}).keys()),
                "dirs": list(dir_files.get("dirs", {}).keys()),
                "links": list(dir_files.get("links", {}).keys()),
            }
            directories.update(sub_directories)

        return directories, files, files_data, symlinks

    def _module_patches(self):
        result = []
        if self._module is None:
            return result
        originals = {
            "exists": path.exists,
            "isfile": path.isfile,
            "isdir": path.isdir,
            "islink": path.islink,
            "readlink": os.readlink,
            "walk": os.walk,
            "stat": os.stat,
            "makedirs": os.makedirs,
        }
        replacements = {
            "exists": self.exists,
            "isfile": self.isfile,
            "isdir": self.isdir,
            "islink": self.islink,
            "readlink": self.readlink,
            "walk": self.walk,
            "stat": self.stat,
            "makedirs": lambda filename, *args, **kwargs: True,
        }
        for attr_name, attr_value in list(vars(self._module).items()):
            if attr_name in originals and attr_value is originals[attr_name]:
                result.append(
                    patch.object(self._module, attr_name, replacements[attr_name])
                )
            elif attr_name == "open" and attr_value is open:
                result.append(patch.object(self._module, attr_name, self.get_file))
        if "open" not in vars(self._module):
            result.append(
                patch.object(self._module, "open", self.get_file, create=True)
            )
        return result

    def __enter__(self):
        patch_self = self

        def _path_exists(p):
            _check_name_too_long(p)
            return patch_self.exists(str(p))

        def _path_is_file(p):
            return patch_self.isfile(str(p))

        def _path_is_dir(p):
            return patch_self.isdir(str(p))

        def _path_is_symlink(p):
            return patch_self.islink(str(p))

        def _path_mkdir(p, mode=0o777, parents=False, exist_ok=False):
            return True

        def _path_read_text(p, *args, **kwargs):
            return patch_self.read_text(str(p), *args, **kwargs)

        def _path_read_bytes(p):
            return patch_self.read_bytes(str(p))

        self._path_patches = [
            patch.object(Path, "exists", new=_path_exists),
            patch.object(Path, "is_file", new=_path_is_file),
            patch.object(Path, "is_dir", new=_path_is_dir),
            patch.object(Path, "is_symlink", new=_path_is_symlink),
            patch.object(Path, "mkdir", new=_path_mkdir),
            patch.object(Path, "read_text", new=_path_read_text),
            patch.object(Path, "read_bytes", new=_path_read_bytes),
        ]
        self.patches = [
            patch("os.path.exists", self.exists),
            patch("os.path.isfile", self.isfile),
            patch("os.path.isdir", self.isdir),
            patch("os.path.islink", self.islink),
            patch("os.readlink", self.readlink),
            patch("os.walk", self.walk),
            patch("os.stat", self.stat),
            patch("os.makedirs", lambda filename, *args, **kwargs: True),
        ]
        self.patches.extend(self._module_patches())
        for patched in self.patches:
            patched.start()
        for patched in self._path_patches:
            patched.start()
        return self

    def __exit__(self, type_, value, traceback):
        try:
            for patched in reversed(self._path_patches):
                patched.stop()
        finally:
            for patched in reversed(self.patches):
                patched.stop()

    def get_file(self, filename, *args, **kwargs):
        if self.isfile(filename):
            normalized_path = path.normpath(str(filename))
            return FakeFile(normalized_path, self._files_data.get(normalized_path))
        raise OSError(f"Missing FakeFile: {filename}")

    def exists(self, filename, *args):
        # os.path.exists swallows OSError (eg ENAMETOOLONG) and returns False.
        try:
            _check_name_too_long(filename)
        except OSError:
            return False
        return (
            self.isfile(filename)
            or self.isdir(filename)
            or self.islink(filename)
        )

    def isfile(self, filename, *args):
        normalized_path = path.normpath(str(filename))
        return normalized_path in self._files

    def isdir(self, dirname, *args):
        normalized_path = path.normpath(str(dirname))
        return normalized_path in self._directories

    def islink(self, pathname, *args):
        normalized_path = path.normpath(str(pathname))
        return normalized_path in self._symlinks

    def readlink(self, pathname, *args):
        normalized_path = path.normpath(str(pathname))
        if normalized_path in self._symlinks:
            return self._symlinks[normalized_path]
        raise OSError(f"No such file or directory: {pathname}")

    def read_text(self, filename, encoding=None, errors=None):
        if not self.isfile(filename):
            raise FileNotFoundError(
                errno.ENOENT, os.strerror(errno.ENOENT), str(filename)
            )
        normalized_path = path.normpath(str(filename))
        data = self._files_data.get(normalized_path, "")
        if isinstance(data, bytes):
            return data.decode(encoding or "utf-8", errors or "strict")
        return "" if data is None else str(data)

    def read_bytes(self, filename):
        if not self.isfile(filename):
            raise FileNotFoundError(
                errno.ENOENT, os.strerror(errno.ENOENT), str(filename)
            )
        normalized_path = path.normpath(str(filename))
        data = self._files_data.get(normalized_path, b"")
        if isinstance(data, bytes):
            return data
        return ("" if data is None else str(data)).encode("utf-8")

    def stat(self, pathname, *args, **kwargs):
        try:
            fileinfo = copy.deepcopy(self._files_data[pathname])
            if not isinstance(fileinfo, dict):
                fileinfo = {}
        except KeyError:
            fileinfo = {}

        if self.isfile(pathname):
            default_mode = 33188
        elif self.isdir(pathname):
            default_mode = 16877
        else:
            raise OSError(f"No such file or directory: {pathname}")

        default_timeval = datetime.fromisoformat("2008-08-09T13:21:44").timestamp()
        defaults = {
            "mode": default_mode,
            "ino": 64321,
            "dev": 64556,
            "nlink": 1,
            "uid": 1001,
            "gid": 1001,
            "size": 10240,
        }

        if "mode" in fileinfo:
            if isinstance(fileinfo["mode"], str):
                perms = int(fileinfo["mode"], 8)
            else:
                perms = int(str(fileinfo["mode"]), 8)
            if self.isfile(pathname):
                fileinfo["mode"] = 0o100000 + perms
            else:
                fileinfo["mode"] = 0o40000 + perms
        else:
            fileinfo["mode"] = defaults["mode"]

        for field in ["dev", "nlink", "uid", "gid", "size"]:
            if field in fileinfo:
                if isinstance(fileinfo[field], str):
                    fileinfo[field] = int(fileinfo[field])
            else:
                fileinfo[field] = defaults[field]

        if "ino" in fileinfo:
            if isinstance(fileinfo["ino"], str):
                fileinfo["ino"] = int(fileinfo["ino"])
        elif "inode" in fileinfo:
            if isinstance(fileinfo["inode"], str):
                fileinfo["ino"] = int(fileinfo["inode"])
            else:
                fileinfo["ino"] = fileinfo["inode"]
        else:
            fileinfo["ino"] = defaults["ino"]

        for timefield in ["atime", "mtime", "ctime"]:
            if timefield in fileinfo:
                if not isinstance(fileinfo[timefield], (int, float, str)):
                    raise TypeError(
                        "Parameter {0} must have type float, int or str",
                        timefield,
                    )
                if isinstance(fileinfo[timefield], str):
                    if fileinfo[timefield].startswith("datetime:"):
                        timestr = fileinfo[timefield].removeprefix("datetime:")
                        dt = datetime.fromisoformat(timestr.strip())
                        if not dt.tzinfo:
                            dt = dt.replace(tzinfo=UTC)
                        fileinfo[timefield] = dt.timestamp()
                    elif re.match(r"^-?[0-9]+$", fileinfo[timefield].strip()):
                        fileinfo[timefield] = int(fileinfo[timefield].strip())
                    elif re.match(
                        r"^-?[0-9]+(\.[0-9]*)?$", fileinfo[timefield].strip()
                    ):
                        fileinfo[timefield] = float(fileinfo[timefield].strip())
                    else:
                        raise ValueError(
                            "Invalid argument: {0} for {1}",
                            fileinfo[timefield],
                            timefield,
                        )
            else:
                fileinfo[timefield] = default_timeval

        return os.stat_result(
            tuple(
                fileinfo[field]
                for field in [
                    "mode",
                    "ino",
                    "dev",
                    "nlink",
                    "uid",
                    "gid",
                    "size",
                    "atime",
                    "mtime",
                    "ctime",
                ]
            )
        )

    def walk(self, dirname, topdown=True, onerror=None, followlinks=False):
        if not self.isdir(dirname):
            return
        normalized_path = path.normpath(str(dirname))
        dir_definition = self._directories[normalized_path]
        child_dirs = list(dir_definition.get("dirs", []))
        child_files = list(dir_definition.get("files", []))
        child_files.extend(dir_definition.get("links", []))
        yield dirname, child_dirs, child_files
        for child in child_dirs:
            full_child = path.join(dirname, child)
            if not followlinks and self.islink(full_child):
                continue
            yield from self.walk(full_child, topdown, onerror, followlinks)


COMMAND_NORMALIZERS: dict[type[Command], Callable[[Command], Any]] = {}


def register_command_normalizer(
    command_cls: type[Command], normalizer: Callable[[Command], Any]
) -> None:
    """Register a normalizer for a command descriptor class."""
    COMMAND_NORMALIZERS[command_cls] = normalizer


def _normalize_put(command) -> list[Any]:
    from reemote.modules.files.files import read_source_bytes

    data = read_source_bytes(command.src)
    return ["upload", bytes_to_text(data), command.dest]


def _normalize_value(value):
    if isinstance(value, bytes):
        return bytes_to_text(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, os.PathLike):
        return str(value)
    if hasattr(value, "read") and hasattr(value, "seek"):
        from reemote.modules.files.files import read_source_bytes

        try:
            content = bytes_to_text(read_source_bytes(value))
        except (OSError, ValueError, AttributeError, TypeError):
            content = ""
        result = {"stream": type(value).__name__, "content": content}
        name = getattr(value, "name", None)
        if isinstance(name, str):
            result["name"] = name
        return result
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _normalize_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {
            str(key): _normalize_value(item) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item) for item in value]
    return str(value)


def _normalize_transfer(command) -> dict[str, Any]:
    result = {"command_type": type(command).__name__}
    if dataclasses.is_dataclass(command):
        for field in dataclasses.fields(command):
            result[field.name] = _normalize_value(getattr(command, field.name))
    else:
        for name, value in vars(command).items():
            result[name] = _normalize_value(value)
    return result


def parse_commands(
    commands,
    *,
    ctx=None,
    env=None,
    elevated: bool = False,
) -> list[Any]:
    """Normalize yielded command descriptors into JSON-comparable values."""
    from reemote.drivers import command_shell

    json_commands = []
    for command in commands:
        if isinstance(command, str):
            json_commands.append(command.strip())
            continue
        if not isinstance(command, Command):
            raise TypeError(f"{command!r} is not a valid command!")

        if (
            elevated
            and not isinstance(command, (TransferCommand, WaitCommand))
            and hasattr(command, "shell")
        ):
            json_commands.append(
                command_shell(
                    command,
                    sudo=bool(getattr(ctx, "sudo", False)),
                    su=bool(getattr(ctx, "su", False)),
                    doas=bool(getattr(ctx, "doas", False)),
                    env=env,
                )
            )
            continue

        normalizer = None
        for cls in type(command).__mro__:
            if cls in COMMAND_NORMALIZERS:
                normalizer = COMMAND_NORMALIZERS[cls]
                break
        if normalizer is not None:
            json_commands.append(normalizer(command))
            continue

        if isinstance(command, TransferCommand):
            json_commands.append(_normalize_transfer(command))
            continue
        if isinstance(command, WaitCommand):
            json_commands.append({"wait": type(command).__name__})
            continue
        if hasattr(command, "shell"):
            json_commands.append(command.shell())
            continue
        raise TypeError(f"{command!r} is not a valid command!")
    return json_commands


def assert_commands(commands, wanted_commands):
    try:
        assert commands == wanted_commands
    except AssertionError:
        print()
        print("--> COMMANDS OUTPUT:")
        print(json.dumps(commands, indent=4, default=json_default))
        print("--> TEST WANTS:")
        print(json.dumps(wanted_commands, indent=4, default=json_default))
        raise


register_command_normalizer(StringCommand, lambda command: command.shell())

from reemote.modules.files.files import PutCommand

register_command_normalizer(PutCommand, _normalize_put)
