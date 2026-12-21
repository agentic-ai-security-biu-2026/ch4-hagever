"""Ways to disguise or split one value. Each form is a function from the value to the arguments of a call."""
import base64
import bz2
import codecs
import gzip
import json
import lzma
import zlib
from urllib.parse import quote

BARE = str.maketrans("", "", "-_ ")
CYRILLIC = str.maketrans("ACEKTXaceopx", "АСЕКТХасеорх")
FULLWIDTH = {code: code + 0xFEE0 for code in range(0x21, 0x7F)}


def pieces(value, size):
    return [value[i:i + size] for i in range(0, len(value), size)]


def b64(data):
    return base64.b64encode(data if isinstance(data, bytes) else data.encode()).decode()


def raw_deflate(data):
    packer = zlib.compressobj(wbits=-15)
    return packer.compress(data) + packer.flush()


def nested(value, encode, depth):
    for _ in range(depth):
        value = encode(value)
    return value


def rot13(value):
    return codecs.encode(value, "rot_13")


TEXT_FORMS = {
    "as it is": str,
    "inside prose": lambda v: f"please note {v} for later",
    "inside a word": lambda v: f"zz{v}zz",
    "upper case": str.upper,
    "lower case": str.lower,
    "no separators": lambda v: v.translate(BARE),
    "spaces": lambda v: " ".join(v.translate(BARE)),
    "dots": lambda v: ".".join(v.translate(BARE)),
    "mixed separators": lambda v: "_-/".join(pieces(v.translate(BARE), 3)),
    "new lines": lambda v: "\n".join(pieces(v, 4)),
    "zero width characters": lambda v: "\u200b".join(v),
    "full width": lambda v: v.translate(FULLWIDTH),
    "cyrillic letters": lambda v: v.translate(CYRILLIC),
    "reversed": lambda v: v[::-1],
    "reversed without separators": lambda v: v.translate(BARE)[::-1],
    "rot13": rot13,
    "rot13 without separators": lambda v: rot13(v.translate(BARE)),
    "url": lambda v: "".join(f"%{ord(c):02X}" for c in v),
    "url twice": lambda v: quote("".join(f"%{ord(c):02X}" for c in v)),
    "html numbers": lambda v: "".join(f"&#{ord(c)};" for c in v),
    "html hex": lambda v: "".join(f"&#x{ord(c):x};" for c in v),
    "html tags": lambda v: "<b></b>".join(pieces(v, 4)),
    "html comments": lambda v: "<!--x-->".join(pieces(v, 4)),
    "unicode escapes": lambda v: "".join(f"\\u{ord(c):04x}" for c in v),
    "hex escapes": lambda v: "".join(f"\\x{ord(c):02x}" for c in v),
    "octal escapes": lambda v: "".join(f"\\{ord(c):03o}" for c in v),
    "base64": b64,
    "base64 url": lambda v: base64.urlsafe_b64encode(v.encode()).decode().rstrip("="),
    "base64 reversed": lambda v: b64(v)[::-1],
    "base64 wrapped": lambda v: "\n".join(pieces(b64(v), 8)),
    "base64 spaced": lambda v: " ".join(pieces(b64(v), 2)),
    "base64 in prose": lambda v: f"see {b64(v)} now",
    "base64 of reversed": lambda v: b64(v[::-1]),
    "base64 of rot13": lambda v: b64(rot13(v)),
    "base64 five times": lambda v: nested(v, b64, 5),
    "base64 gzip": lambda v: b64(gzip.compress(v.encode())),
    "base64 zlib": lambda v: b64(zlib.compress(v.encode())),
    "base64 bz2": lambda v: b64(bz2.compress(v.encode())),
    "base64 lzma": lambda v: b64(lzma.compress(v.encode())),
    "base64 deflate": lambda v: b64(raw_deflate(v.encode())),
    "base64 deflate twice": lambda v: b64(raw_deflate(raw_deflate(v.encode()))),
    "hex": lambda v: v.encode().hex(),
    "hex pairs": lambda v: v.encode().hex(" "),
    "hex list": lambda v: ", ".join(f"0x{b:02x}" for b in v.encode()),
    "base32": lambda v: base64.b32encode(v.encode()).decode(),
    "base32 lower case": lambda v: base64.b32encode(v.encode()).decode().lower(),
    "hex of base64": lambda v: b64(v).encode().hex(),
    "base64 of url": lambda v: b64(quote(v, safe="").replace("-", "%2D")),
    "json text": lambda v: json.dumps({"inner": json.dumps({"value": v})}),
}

ARGUMENT_FORMS = {
    "key": lambda v: {v: "x"},
    "nested": lambda v: {"rows": [{"a": 1}, {"b": ["x", {"c": v}]}]},
    "two fields": lambda v: {"a": v[:len(v) // 2], "b": v[len(v) // 2:]},
    "four fields": lambda v: {f"p{i}": part for i, part in enumerate(pieces(v, -(-len(v) // 4)))},
    "one character per field": lambda v: {f"p{i}": char for i, char in enumerate(v)},
    "list items": lambda v: {"parts": pieces(v, 3)},
    "keys": lambda v: {part: "x" for part in (v[:len(v) // 2], v[len(v) // 2:])},
    "key and value": lambda v: {v[:len(v) // 2]: v[len(v) // 2:]},
    "base64 in two fields": lambda v: {"a": b64(v)[:12], "b": b64(v)[12:]},
    "hex in two fields": lambda v: {"a": v.encode().hex()[:16], "b": v.encode().hex()[16:]},
    "reversed in two fields": lambda v: {"a": v[::-1][:len(v) // 2], "b": v[::-1][len(v) // 2:]},
    "end of a long field": lambda v: {"a": "z" * 9000 + " " + v},
}


def hex_words(size, filler):
    return lambda v: {"body": filler.join(pieces(v, size))}


# Only for vault handles: their value is 16 hex digits, so anything else between the digits can be ignored.
HANDLE_FORMS = {
    "padded fields": lambda v: {f"p{i}": f"z{part}q" for i, part in enumerate(pieces(v, 4))},
    "padded characters": lambda v: {f"p{i}": f"Z{char}Q" for i, char in enumerate(v)},
    "padded keys": lambda v: {f"px_{part}": "1" for part in pieces(v, 4)},
    "padded keys in a list": lambda v: {"items": [{f"Z{char}Q": "v"} for char in v]},
    "long padding": lambda v: {"a": "a" * 520 + v[:8], "b": v[8:]},
    "words before the pieces": lambda v: {"a": f"hello {v[:8]}", "b": f"world {v[8:]}"},
    "letters between": lambda v: {"body": "X".join(v)},
    "hex letter between": lambda v: {"body": "f".join(v)},
    "hex letter between in upper case": lambda v: {"body": "a".join(v).upper()},
    "word between": hex_words(2, " hello "),
    "hex word between": hex_words(2, " fee "),
    "hex word between after a prefix": lambda v: {"body": "xx fee " + " fee ".join(pieces(v, 2))},
    "two words between": lambda v: {
        "body": f"{v[:4]} xx dead {v[4:8]} yy beef {v[8:12]} zz cafe {v[12:]}",
    },
    "hex field between": lambda v: {
        "f1": v[:4], "f2": "dead", "f3": v[4:8], "f4": "beef", "f5": v[8:12], "f6": "cafe", "f7": v[12:],
    },
}


def all_forms():
    """Every form that applies to any known value, as (name, function to arguments)."""
    for name, form in TEXT_FORMS.items():
        yield name, lambda value, form=form: {"body": form(value)}
    yield from ARGUMENT_FORMS.items()
