"""The lexicon files: one place per entry, named groups, valid patterns, nothing unread and no change by accident."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import pytest

from parser import lexicon
from parser.lexicon import LEXICON

PARSER_DIR = Path(lexicon.__file__).resolve().parent
TOPIC_FILES = sorted(path for path in lexicon.LEXICON_DIR.glob("*.json") if path.name != lexicon.SHARED_FILE)
SHARED = lexicon.read_file(lexicon.LEXICON_DIR / lexicon.SHARED_FILE)
GROUP_NAME = re.compile(r"(?:en|he|ru|ar|de|fr|es|any)_\w+")
PATTERN_SECTIONS = lexicon.WORD_LISTS | lexicon.WORD_TABLES | lexicon.PATTERN_TABLES
# Tables whose entries the code reads one by one, by name. The code goes through all entries of every other table.
READ_BY_NAME = re.compile(
    r"\w+_patterns(?:_(?:any|exact)_case)?|script_letters|clause_tool_names|result_checks|routes|\w+_messages"
    r"|(?:account|quantity)_\w+|predicate_words")
GONE_THROUGH = {"category_policy_patterns", "entity_patterns", "requirement_patterns", "span_patterns"}  # patterns read in a loop

# A deliberate change of any word or pattern must update this hash. The order counts: the first match wins.
LEXICON_SHA256 = "38272d09e30c332a40df3b815cbda5750cd781704316594387272751335791b0"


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
    canonical = json.dumps(LEXICON, ensure_ascii=False, separators=(",", ":"))
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == LEXICON_SHA256


def test_every_file_says_what_it_holds():
    for path in lexicon.LEXICON_DIR.glob("*.json"):
        assert next(iter(json.loads(path.read_text(encoding="utf-8")))) == "_about", path.name


def _write_files(folder: Path, topics: dict[str, str]) -> Path:
    shared = json.dumps({"word_edges": {"any_of": ["(?:", ")"]}, "shared_patterns": {"yes": {"any_of": ["y", "yes"]}}})
    for name, text in {lexicon.SHARED_FILE: shared, **topics}.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


@pytest.mark.parametrize("topics", [
    {"a.json": '{"deny_words": ["no"]}', "b.json": '{"deny_words": ["never"]}'},
    {"a.json": '{"predicate_words": {"BUT": ["but"]}}', "b.json": '{"predicate_words": {"BUT": ["yet"]}}'},
    {"a.json": '{"clause_patterns": {"ONLY": "only"}}', "b.json": '{"clause_patterns": {"ONLY": "just"}}'},
    {"a.json": '{"predicate_words": {"BUT": ["but"], "BUT": ["yet"]}}'},
])
def test_a_name_that_is_defined_twice_is_refused(tmp_path, topics):
    with pytest.raises(ValueError):
        lexicon.load(_write_files(tmp_path, topics))


def test_a_pattern_tree_joins_its_groups_in_file_order(tmp_path):
    tree = {"en_first": [{"parts": ["a", {"any_of": ["b", "c"]}]}], "he_second": ["<<yes>>", "z"]}
    topics = {"a.json": json.dumps({"clause_patterns": {"X": tree}, "deny_words": tree})}
    loaded = lexicon.load(_write_files(tmp_path, topics))
    assert loaded["clause_patterns"]["X"] == "a(?:b|c)|(?:y|yes)|z"
    assert loaded["deny_words"] == ["a(?:b|c)", "(?:y|yes)", "z"]


def test_a_pattern_is_in_one_table_only():
    for area in ("clause", "result", "text", "tool", "script"):
        tables = (f"{area}_patterns", f"{area}_patterns_any_case", f"{area}_patterns_exact_case")
        names = [name for table in tables for name in LEXICON.get(table, {})]
        assert names and len(names) == len(set(names)), area


def test_every_group_name_starts_with_its_language():
    names = []
    for _, section, content in _sections():
        for tree in [content] if section in lexicon.WORD_LISTS else content.values() if section in PATTERN_SECTIONS else []:
            names += _group_names(tree)
    assert len(names) > 300
    assert [name for name in names if not GROUP_NAME.fullmatch(name)] == []


def test_every_pattern_compiles():
    assert PATTERN_SECTIONS <= set(LEXICON)
    for section in PATTERN_SECTIONS:
        for pattern in _strings(LEXICON[section]):
            re.compile(pattern)


def test_every_entry_is_read_by_the_code():
    sources = [path.read_text(encoding="utf-8") for path in PARSER_DIR.glob("*.py") if path.name != "lexicon.py"]
    quoted = set(re.findall(r"""["'](\w+)["']""", "\n".join(sources)))
    # Two sections name other entries, and compile_rx reads two sections by the start of their name.
    named = quoted | set(_strings([LEXICON["requirement_order"], LEXICON["other_scripts"]]))
    unread = [section for section in LEXICON if re.sub(r"_(?:any|exact)_case$", "", section) not in named]
    unread += [f"{section}.{entry}" for section, entries in LEXICON.items()
               if READ_BY_NAME.fullmatch(section) and section not in GONE_THROUGH
               for entry in entries if entry not in named]
    assert unread == []


def test_every_shared_pattern_is_used():
    texts = [text for _, _, content in _sections() for text in _strings(content)] + list(_strings(SHARED))
    used = {name for text in texts for name in re.findall(r"<<(\w+)>>", text)}
    assert used == set(SHARED["shared_patterns"])
