"""The lexicon files: one place per entry, named groups, valid patterns, nothing unread and no change by accident."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import pytest

from parser import lexicon
from parser.lang_router import _LEX

PARSER_DIR = Path(lexicon.__file__).resolve().parent
TOPIC_FILES = sorted(path for path in (lexicon.DATA_DIR / "lexicon").glob("*.json") if path.name != lexicon.SHARED_FILE)
SHARED = lexicon.read_file(lexicon.DATA_DIR / "lexicon" / lexicon.SHARED_FILE)
GROUP_NAME = re.compile(r"(?:en|he|ru|ar|de|fr|es|any)_\w+")
PATTERN_SHAPES = (lexicon.WORDS, lexicon.WORD_TABLE, lexicon.PATTERN_TABLE)
# Tables whose entries the code reads one by one, by name. The code goes through all entries of every other table.
READ_BY_NAME = re.compile(
    r"(?:RB|ASM|NORM|LR)_PATTERNS|\w+_RX_C[SI]|\w+_MSGS|ASM_SETS|INF_ROUTES|PREDICATE|ACCOUNT|QUANTITY")

# A deliberate change of any word or pattern must update this hash. The order counts: the first match wins.
LEXICON_SHA256 = "f69f16faa1a78f3145248429f3c397071beb7251c331721cbecf1c5f1a65cdc2"


def _sections():
    for path in TOPIC_FILES:
        for section, content in lexicon.read_file(path).items():
            yield path.name, section, content


def _group_names(tree):
    """The names of all groups in a pattern tree."""
    if isinstance(tree, list):
        for item in tree:
            yield from _group_names(item)
    elif isinstance(tree, dict):
        for name, item in tree.items():
            if name != "parts" and name not in SHARED["word_edges"]:
                yield name
            yield from _group_names(item)


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _strings(item)


def test_lexicon_is_the_pinned_one():
    canonical = json.dumps(_LEX, ensure_ascii=False, separators=(",", ":"))
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == LEXICON_SHA256


def test_every_file_says_what_it_holds():
    for path in [lexicon.DATA_DIR / "lang_lexicon.json", *(lexicon.DATA_DIR / "lexicon").glob("*.json")]:
        assert next(iter(json.loads(path.read_text(encoding="utf-8")))) == "_about", path.name


def _write_files(folder: Path, topics: dict[str, str]) -> Path:
    (folder / "lexicon").mkdir()
    (folder / "lang_lexicon.json").write_text("{}", encoding="utf-8")
    shared = json.dumps({"word_edges": {"any_of": ["(?:", ")"]}, "shared_patterns": {"yes": {"any_of": ["y", "yes"]}}})
    for name, text in {lexicon.SHARED_FILE: shared, **topics}.items():
        (folder / "lexicon" / name).write_text(text, encoding="utf-8")
    return folder


@pytest.mark.parametrize("topics", [
    {"a.json": '{"deny_words": ["no"]}', "b.json": '{"deny_words": ["never"]}'},
    {"a.json": '{"predicate_words": {"BUT": ["but"]}}', "b.json": '{"predicate_words": {"BUT": ["yet"]}}'},
    {"a.json": '{"clause_patterns": {"ONLY": "only"}}', "b.json": '{"clause_tool_names": {"ONLY": ["only"]}}'},
    {"a.json": '{"predicate_words": {"BUT": ["but"], "BUT": ["yet"]}}'},
])
def test_a_name_that_is_defined_twice_is_refused(tmp_path, topics):
    with pytest.raises(ValueError):
        lexicon.load(_write_files(tmp_path, topics))


def test_a_pattern_tree_joins_its_groups_in_file_order(tmp_path):
    tree = {"en_first": [{"parts": ["a", {"any_of": ["b", "c"]}]}], "he_second": ["<<yes>>", "z"]}
    topics = {"a.json": json.dumps({"clause_patterns": {"X": tree}, "deny_words": tree})}
    loaded = lexicon.load(_write_files(tmp_path, topics))
    assert loaded["RB_PATTERNS"]["X"] == "a(?:b|c)|(?:y|yes)|z"
    assert loaded["DENY_ALTS"] == ["a(?:b|c)", "(?:y|yes)", "z"]


def test_a_pattern_is_in_one_table_only():
    for area in ("RB", "ASM", "NORM", "LR"):
        names = [name for table in ("PATTERNS", "RX_CS", "RX_CI") for name in _LEX.get(f"{area}_{table}", {})]
        assert len(names) == len(set(names)), area


def test_every_group_name_starts_with_its_language():
    names = []
    for _, section, content in _sections():
        shape = lexicon.SECTIONS[section][1]
        for tree in content.values() if shape in (lexicon.PATTERN_TABLE, lexicon.WORD_TABLE) else [content]:
            names += _group_names(tree) if shape in PATTERN_SHAPES else []
    assert len(names) > 300
    assert [name for name in names if not GROUP_NAME.fullmatch(name)] == []


def test_every_pattern_compiles():
    for _, section, _ in _sections():
        name, shape = lexicon.SECTIONS[section]
        if shape in PATTERN_SHAPES:
            for pattern in _strings(_LEX[name]):
                re.compile(pattern)


def test_every_entry_is_read_by_the_code():
    sources = [path.read_text(encoding="utf-8") for path in PARSER_DIR.glob("*.py") if path.name != "lexicon.py"]
    quoted = set(re.findall(r"""["'](\w+)["']""", "\n".join(sources)))
    # Two tables name other entries, and compile_rx reads two tables by the start of their name.
    named = quoted | set(_strings([_LEX["RB_REQUIRE_SPEC"], _LEX["LR_DISALLOWED_RANGES"]]))
    unread = [table for table in _LEX if re.sub(r"_C[SI]$", "", table) not in named]
    unread += [f"{table}.{entry}" for table, entries in _LEX.items() if READ_BY_NAME.fullmatch(table)
               for entry in entries if entry not in named]
    assert unread == []


def test_every_shared_pattern_is_used():
    texts = [text for _, _, content in _sections() for text in _strings(content)] + list(_strings(SHARED))
    used = {name for text in texts for name in re.findall(r"<<(\w+)>>", text)}
    assert used == set(SHARED["shared_patterns"])
