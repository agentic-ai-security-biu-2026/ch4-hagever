"""Loads the word lists and patterns of the parser from parser/data/lexicon, one file per topic.

LEXICON["clause_patterns"]["TIGHTEN"] is the entry TIGHTEN in the section clause_patterns of the files.

A pattern in the files is a regular expression, or a small tree that is easier to review. The rules of the tree are:

- a text is a regular expression, and <<NAME>> in it stands for the shared pattern NAME;
- a list holds alternatives, and so does an object, whose keys say the language and the meaning of each group;
- a list inside a list is one pattern with several alternatives, for a table that needs it as one text;
- {"whole_word": ...} and the other names in word_edges put these edges around one group of alternatives;
- {"parts": [...]} puts its parts one after the other.

The first alternative that fits wins, so the order in the files matters.
"""
import json
from pathlib import Path
import re

LEXICON_DIR = Path(__file__).resolve().parent / "data" / "lexicon"
SHARED_FILE = "shared_parts.json"
_REFERENCE = re.compile(r"<<(\w+)>>")

# How to read the sections with patterns. Every other section is taken as it stands.
PATTERN_TABLES = frozenset({  # a name and its pattern
    "account_patterns", "category_tool_words", "clause_patterns", "clause_patterns_any_case",
    "clause_patterns_exact_case", "quantity_patterns", "result_patterns", "result_patterns_any_case",
    "result_patterns_exact_case", "script_patterns_any_case", "script_patterns_exact_case", "text_patterns",
    "text_patterns_any_case", "text_patterns_exact_case", "tool_patterns_any_case", "tool_patterns_exact_case",
})
WORD_TABLES = frozenset({  # a name and its list of alternatives
    "account_words", "category_cues", "entity_patterns", "loosening_english", "loosening_phrases", "predicate_words",
    "quantity_words", "requirement_patterns",
})
WORD_LISTS = frozenset({  # one list of alternatives
    "approval_flag_extra", "business_hours", "code_scan_extra", "deny_words", "escalate_words", "exception_words",
    "handoff_extra", "log_words", "only_to_receiver", "outbound_words", "session_revoke_extra", "target_list_stop",
    "tool_words", "unsupported_personal_data",
})


def _without_repeats(pairs: list[tuple[str, object]]) -> dict:
    """A JSON object, refused if it has the same key twice (json would keep the last one without a word)."""
    found = dict(pairs)
    if len(found) != len(pairs):
        names = [name for name, _ in pairs]
        raise ValueError(f"defined twice in one object: {sorted({name for name in names if names.count(name) > 1})}")
    return found


def read_file(path: Path) -> dict:
    """The sections of one lexicon file, without the sentence that describes it."""
    sections = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_without_repeats)
    sections.pop("_about", None)
    return sections


class PatternTree:
    """Turns the pattern trees of the files into regular expressions."""

    def __init__(self, shared_patterns: dict, word_edges: dict[str, list[str]]):
        self.shared_patterns = shared_patterns
        self.word_edges = word_edges

    def text(self, tree) -> str:
        """The regular expression for one tree."""
        if isinstance(tree, str):
            return _REFERENCE.sub(self._shared, tree)
        if not self._is_one_pattern(tree):
            return "|".join(self.alternatives(tree))
        if "parts" in tree:
            return "".join(self.text(part) for part in tree["parts"])
        (edge, inner), = tree.items()
        before, after = self.word_edges[edge]
        return before + self.text(inner) + after

    def alternatives(self, tree) -> list[str]:
        """The alternatives of a list, or of all groups of an object, in the order of the file."""
        if self._is_one_pattern(tree):
            return [self.text(tree)]
        if isinstance(tree, dict):
            return [text for group in tree.values() for text in self.alternatives(group)]
        return [self.text(item) for item in tree]

    def value(self, item):
        """A value as it stands; only the patterns in it are turned into text."""
        if self._is_one_pattern(item):
            return self.text(item)
        if isinstance(item, dict):
            return {name: self.value(inner) for name, inner in item.items()}
        return [self.value(inner) for inner in item] if isinstance(item, list) else item

    def _is_one_pattern(self, tree) -> bool:
        if isinstance(tree, dict):
            return len(tree) == 1 and ("parts" in tree or not self.word_edges.keys().isdisjoint(tree))
        return isinstance(tree, str)

    def _shared(self, reference: re.Match[str]) -> str:
        return self.text(self.shared_patterns[reference[1]])


def _read_section(patterns: PatternTree, section: str, content):
    """The content of one section in the shape that the code expects."""
    if section in WORD_LISTS:
        return patterns.alternatives(content)
    if section in WORD_TABLES:
        return {name: patterns.alternatives(words) for name, words in content.items()}
    if section in PATTERN_TABLES:
        return {name: patterns.text(tree) for name, tree in content.items()}
    return patterns.value(content)


def _add(lexicon: dict, section: str, value, path: Path) -> None:
    """Add one section. Files can share a table; a name that is there already is refused, or one of the two is lost."""
    table, added = (lexicon.setdefault(section, {}), value) if isinstance(value, dict) else (lexicon, {section: value})
    repeated = sorted(table.keys() & added.keys())
    if repeated:
        raise ValueError(f"{path.name} defines {section} {repeated} again")
    table.update(added)


def load(folder: Path = LEXICON_DIR) -> dict:
    """The whole lexicon. A section has the same name in the files and in the code."""
    lexicon: dict = {}
    shared = read_file(folder / SHARED_FILE)
    patterns = PatternTree(shared["shared_patterns"], shared["word_edges"])
    for path in sorted(folder.glob("*.json")):
        if path.name != SHARED_FILE:
            for section, content in read_file(path).items():
                _add(lexicon, section, _read_section(patterns, section, content), path)
    return lexicon


LEXICON = load()


def alternatives(section: str, name: str = "") -> str:
    """One pattern that fits any alternative of a word list, or of one list in a word table."""
    return "|".join(LEXICON[section][name] if name else LEXICON[section])


def compile_rx(table: str) -> dict[str, re.Pattern[str]]:
    """The compiled patterns of <table>_exact_case and <table>_any_case."""
    found = {name: re.compile(text) for name, text in LEXICON.get(f"{table}_exact_case", {}).items()}
    found.update({name: re.compile(text, re.I) for name, text in LEXICON.get(f"{table}_any_case", {}).items()})
    return found
