"""Target path of a Windows .lnk shortcut, parsed per Microsoft's [MS-SHLLINK] specification."""

import locale
import logging
import struct
from functools import cache
from pathlib import Path

log = logging.getLogger(__name__)
_HEADER_SIZE = 0x4C


@cache  # once per shortcut, not on every scan
def _log_network(link: Path) -> None:
    log.error("Ignoring shortcut %s: network locations are not supported", link)


def _ansi(data: bytes, offset: int) -> str:
    return data[offset : data.index(0, offset)].decode(locale.getencoding())


def _wide(data: bytes, offset: int) -> str:
    return data[offset:].decode("utf-16-le", "replace").split("\0", 1)[0]


def target(link: Path) -> Path | None:
    """The file or folder a shortcut points to; None if it is damaged or stores no local path."""
    try:
        data = link.read_bytes()
        header_size, flags = struct.unpack_from("<I16xI", data)
        if header_size != _HEADER_SIZE or not flags & 2:  # HasLinkInfo
            return None
        id_list = 2 + struct.unpack_from("<H", data, _HEADER_SIZE)[0] if flags & 1 else 0  # HasLinkTargetIDList
        info = data[_HEADER_SIZE + id_list :]
        info_header, kinds, local, suffix = struct.unpack_from("<4xII4xI4xI", info)
        wide_local, wide_suffix = struct.unpack_from("<II", info, 28) if info_header >= 36 else (0, 0)
        tail = _wide(info, wide_suffix) if wide_suffix else _ansi(info, suffix)
        if kinds & 1:  # VolumeIDAndLocalBasePath
            return Path((_wide(info, wide_local) if wide_local else _ansi(info, local)) + tail)
        if kinds & 2:  # CommonNetworkRelativeLinkAndPathSuffix
            _log_network(link)
    except OSError, ValueError, struct.error:
        pass
    return None
