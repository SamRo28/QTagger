"""What the public demo must not carry: private IPs and absolute local paths.

The web of the demo is public. Texts written by hand (the decision log, notes, reasons) can
name a machine by its address or a file by its absolute path; :func:`clean` rewrites every
string of an export before it is written:

* a private IPv4 address (``10.x``, ``172.16-31.x``, ``192.168.x``), with its port if it has
  one, becomes ``IP local``;
* an absolute path under a home directory (``/home/<user>/…``, ``/Users/<user>/…``) becomes
  relative to the repository when it is inside it (the part after the repository's folder
  name), and ``~/…`` otherwise, so that no user name is left.

The sources (``docs/DECISIONES.md`` and the rest) are not changed. :func:`findings` lists what
is left in an export (the tests run it over every exported file); inside the source code of
``codigo.json`` nothing is rewritten: a finding there is reported, not hidden.
"""

import re
from collections.abc import Iterator
from typing import Any

LOCAL_IP = "IP local"
PRIVATE_IP = re.compile(
    r"(?<![\d.])(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}"
    r"(?::\d{1,5})?(?![\d.]*\d)"
)
LOCAL_PATH = re.compile(r"/(?:home|Users)/[^/\s`'\"<>|)\]]+(?:/[^\s`'\"<>|)\]]*)?")


def _path(match: re.Match[str], repository: str) -> str:
    parts = match.group(0).split("/")[3:]  # after "", "home"/"Users" and the user name
    if repository in parts:
        inside = parts[parts.index(repository) + 1 :]
        return "/".join(inside) or "."
    return "/".join(["~", *parts])


def clean_text(text: str, repository: str) -> str:
    """``text`` without private IPs nor home paths (see the module docstring)."""
    text = PRIVATE_IP.sub(LOCAL_IP, text)
    return LOCAL_PATH.sub(lambda m: _path(m, repository), text)


def clean(value: Any, repository: str, keep: frozenset[str] = frozenset()) -> Any:
    """Every string of a JSON-like value through :func:`clean_text` (keys too), except the
    values of the keys in ``keep`` (source code, left as it is)."""
    if isinstance(value, str):
        return clean_text(value, repository)
    if isinstance(value, dict):
        return {
            clean_text(k, repository): v if k in keep else clean(v, repository, keep)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [clean(v, repository, keep) for v in value]
    return value


def public_json(
    model: Any, repository: str, keep: frozenset[str] = frozenset(), **dump: Any
) -> str:
    """The JSON of a pydantic export after :func:`clean`."""
    import json

    data = clean(json.loads(model.model_dump_json()), repository, keep)
    return json.dumps(data, ensure_ascii=False, **dump)


def findings(value: Any, where: tuple[Any, ...] = ()) -> Iterator[tuple[tuple[Any, ...], str]]:
    """``(location, match)`` for every private IP or home path left in a JSON-like value."""
    if isinstance(value, str):
        for pattern in (PRIVATE_IP, LOCAL_PATH):
            for match in pattern.finditer(value):
                yield where, match.group(0)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from findings(key, where)
            yield from findings(item, (*where, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from findings(item, (*where, index))


__all__ = ["LOCAL_IP", "clean", "clean_text", "findings", "public_json"]
