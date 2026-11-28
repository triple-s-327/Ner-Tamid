"""Minimal editor for a compiled (binary) AndroidManifest.xml -- ISA 2.7.1, used by patch_apk.py.

Adds elements without apktool: the string pool is re-encoded with the new strings appended (resource
map untouched: it covers only the attribute-name strings at the front of the pool) and new
start/end-element chunks are spliced in after an existing element. Only what a boot receiver needs:
  add_uses_permission(man, "android.permission.RECEIVE_BOOT_COMPLETED")
  add_receiver(man, "org.isa.isa_agent.BootReceiver", ["android.intent.action.BOOT_COMPLETED"])
Validate the result with `aapt2 dump xmltree` (patch_apk.py does).
Format: frameworks/base/libs/androidfw/include/androidfw/ResourceTypes.h (ResChunk_header,
ResStringPool_header, ResXMLTree_node, ResXMLTree_attrExt, ResXMLTree_attribute, Res_value).
"""
from __future__ import annotations

import struct

RES_XML = 0x0003
STRING_POOL = 0x0001
RESOURCE_MAP = 0x0180
START_NS, END_NS, START_EL, END_EL = 0x0100, 0x0101, 0x0102, 0x0103
UTF8_FLAG, SORTED_FLAG = 0x100, 0x1
ANDROID_NS = "http://schemas.android.com/apk/res/android"
ATTR_NAME, ATTR_EXPORTED = 0x01010003, 0x01010010
TYPE_STRING, TYPE_BOOLEAN = 0x03, 0x12
NONE = 0xFFFFFFFF


# -- string pool ---------------------------------------------------------------------------------
def _dec_len8(b, o):
    n = b[o]
    if n & 0x80:
        return ((n & 0x7F) << 8) | b[o + 1], o + 2
    return n, o + 1


def _dec_len16(b, o):
    n = struct.unpack_from("<H", b, o)[0]
    if n & 0x8000:
        return ((n & 0x7FFF) << 16) | struct.unpack_from("<H", b, o + 2)[0], o + 4
    return n, o + 2


def parse_pool(chunk: bytes):
    _t, hsz, size, count, styles, flags, s_start, st_start = struct.unpack_from("<HHIIIIII", chunk, 0)
    if styles:
        raise ValueError("string pool with styles is not supported")
    offs = struct.unpack_from(f"<{count}I", chunk, hsz)
    utf8 = bool(flags & UTF8_FLAG)
    out = []
    for off in offs:
        o = s_start + off
        if utf8:
            _u16len, o = _dec_len8(chunk, o)
            blen, o = _dec_len8(chunk, o)
            out.append(chunk[o:o + blen].decode("utf-8"))
        else:
            n, o = _dec_len16(chunk, o)
            out.append(chunk[o:o + 2 * n].decode("utf-16-le"))
    return out, flags


def _enc_len8(n):
    if n > 0x7FFF:
        raise ValueError("string too long")
    return bytes([n]) if n < 0x80 else bytes([0x80 | (n >> 8), n & 0xFF])


def _enc_len16(n):
    if n > 0x7FFFFFFF:
        raise ValueError("string too long")
    return struct.pack("<H", n) if n < 0x8000 else struct.pack("<HH", 0x8000 | (n >> 16), n & 0xFFFF)


def build_pool(strings, flags) -> bytes:
    utf8 = bool(flags & UTF8_FLAG)
    data, offs = bytearray(), []
    for s in strings:
        offs.append(len(data))
        if utf8:
            raw = s.encode("utf-8")
            data += _enc_len8(len(s.encode("utf-16-le")) // 2) + _enc_len8(len(raw)) + raw + b"\x00"
        else:
            raw = s.encode("utf-16-le")
            data += _enc_len16(len(raw) // 2) + raw + b"\x00\x00"
    while len(data) % 4:
        data += b"\x00"
    hsz = 28
    s_start = hsz + 4 * len(strings)
    size = s_start + len(data)
    hdr = struct.pack("<HHIIIIII", STRING_POOL, hsz, size, len(strings), 0, flags & ~SORTED_FLAG, s_start, 0)
    return hdr + struct.pack(f"<{len(strings)}I", *offs) + bytes(data)


# -- document --------------------------------------------------------------------------------------
class Manifest:
    def __init__(self, data: bytes):
        t, hsz, size = struct.unpack_from("<HHI", data, 0)
        if t != RES_XML or size != len(data):
            raise ValueError("not a binary XML document")
        self.chunks = []                         # [type, bytes]
        o = hsz
        while o < size:
            ct, _ch, csz = struct.unpack_from("<HHI", data, o)
            self.chunks.append([ct, data[o:o + csz]])
            o += csz
        pool = [c for c in self.chunks if c[0] == STRING_POOL]
        if len(pool) != 1 or self.chunks[0][0] != STRING_POOL:
            raise ValueError("expected one string pool first")
        self.strings, self.flags = parse_pool(pool[0][1])
        self._new = []

    def idx(self, s: str) -> int:
        """Index of `s`: an existing entry (attribute names reuse their resource-mapped slot), else appended."""
        if s in self.strings:
            return self.strings.index(s)
        self.strings.append(s)
        return len(self.strings) - 1

    def element_name(self, chunk: bytes) -> str:
        name = struct.unpack_from("<I", chunk, 16 + 4)[0]
        return self.strings[name]

    def attrs(self, chunk: bytes) -> dict:
        _ns, _name, a_start, a_size, count = struct.unpack_from("<IIHHH", chunk, 16)
        out = {}
        for i in range(count):
            ns, name, raw, _vs, _r, dtype, val = struct.unpack_from("<IIIHBBI", chunk, 16 + a_start + i * a_size)
            out[self.strings[name]] = self.strings[raw] if raw != NONE else (dtype, val)
        return out

    def ns_index(self) -> int:
        return self.strings.index(ANDROID_NS)

    def start(self, tag: str, attrs: list, line: int) -> bytes:
        """attrs: [(name, resid, value)] -- value str (string) or bool; sorted by resid as aapt does."""
        ns = self.ns_index()
        attrs = sorted(attrs, key=lambda a: a[1])
        body = b""
        for name, _rid, value in attrs:
            ni = self.idx(name)
            if isinstance(value, bool):
                body += struct.pack("<IIIHBBI", ns, ni, NONE, 8, 0, TYPE_BOOLEAN, NONE if value else 0)
            else:
                vi = self.idx(value)
                body += struct.pack("<IIIHBBI", ns, ni, vi, 8, 0, TYPE_STRING, vi)
        ext = struct.pack("<IIHHHHHH", NONE, self.idx(tag), 20, 20, len(attrs), 0, 0, 0)
        size = 16 + len(ext) + len(body)
        return struct.pack("<HHIII", START_EL, 16, size, line, NONE) + ext + body

    def end(self, tag: str, line: int) -> bytes:
        return struct.pack("<HHIIIII", END_EL, 16, 24, line, NONE, NONE, self.idx(tag))

    def _resmap_ok(self, names):
        rm = [c for c in self.chunks if c[0] == RESOURCE_MAP]
        ids = struct.unpack_from(f"<{(len(rm[0][1]) - 8) // 4}I", rm[0][1], 8) if rm else ()
        for name, rid in names:
            i = self.strings.index(name) if name in self.strings else -1
            if i < 0 or i >= len(ids) or ids[i] != rid:
                raise ValueError(f"attribute {name} is not resource-mapped to 0x{rid:08x}")

    def insert_after_end(self, tag: str, blob: bytes, last: bool = True) -> None:
        """Splice `blob` after the (last|first) end-element chunk of `tag`."""
        hits = [i for i, c in enumerate(self.chunks)
                if c[0] == END_EL and self.strings[struct.unpack_from("<I", c[1], 20)[0]] == tag]
        if not hits:
            raise ValueError(f"no </{tag}> in the manifest")
        self._new.append((hits[-1] if last else hits[0], blob))

    def build(self) -> bytes:
        chunks = [list(c) for c in self.chunks]
        for at, blob in sorted(self._new, key=lambda x: -x[0]):
            chunks.insert(at + 1, [None, blob])
        self._new = []
        chunks[0] = [STRING_POOL, build_pool(self.strings, self.flags)]
        body = b"".join(c[1] for c in chunks)
        out = struct.pack("<HHI", RES_XML, 8, 8 + len(body)) + body
        self.chunks = [c for c in Manifest(out).chunks]
        return out


def _line_of_last(m: Manifest, tag: str) -> int:
    for ct, c in reversed(m.chunks):
        if ct == END_EL and m.strings[struct.unpack_from("<I", c, 20)[0]] == tag:
            return struct.unpack_from("<I", c, 8)[0]
    return 0


def add_uses_permission(data: bytes, perm: str) -> bytes:
    m = Manifest(data)
    m._resmap_ok([("name", ATTR_NAME)])
    if perm in m.strings:
        for ct, c in m.chunks:
            if ct == START_EL and m.element_name(c) == "uses-permission" and m.attrs(c).get("name") == perm:
                return data                      # already there
    ln = _line_of_last(m, "uses-permission")
    blob = m.start("uses-permission", [("name", ATTR_NAME, perm)], ln) + m.end("uses-permission", ln)
    m.insert_after_end("uses-permission", blob)
    return m.build()


def add_receiver(data: bytes, cls: str, actions: list, exported: bool = True) -> bytes:
    m = Manifest(data)
    m._resmap_ok([("name", ATTR_NAME), ("exported", ATTR_EXPORTED)])
    for ct, c in m.chunks:
        if ct == START_EL and m.element_name(c) == "receiver" and m.attrs(c).get("name") == cls:
            return data
    ln = _line_of_last(m, "service") or _line_of_last(m, "activity")
    blob = m.start("receiver", [("name", ATTR_NAME, cls), ("exported", ATTR_EXPORTED, exported)], ln)
    blob += m.start("intent-filter", [], ln)
    for a in actions:
        blob += m.start("action", [("name", ATTR_NAME, a)], ln) + m.end("action", ln)
    blob += m.end("intent-filter", ln) + m.end("receiver", ln)
    m.insert_after_end("service" if _line_of_last(m, "service") else "activity", blob)
    return m.build()


def elements(data: bytes) -> list:
    """[(tag, {attr: value})] in document order (tests / verification)."""
    m = Manifest(data)
    return [(m.element_name(c), m.attrs(c)) for ct, c in m.chunks if ct == START_EL]
