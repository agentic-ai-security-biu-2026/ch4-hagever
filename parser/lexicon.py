"""Loads the word lists and patterns of the parser from parser/data and gives them the names that the code uses.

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

DATA_DIR = Path(__file__).resolve().parent / "data"
SHARED_FILE = "shared_parts.json"
_REFERENCE = re.compile(r"<<(\w+)>>")

# How to read a section: one value as it stands, one list of alternatives, a table of lists, or a table of patterns.
VALUE, WORDS, TABLE, WORD_TABLE, PATTERN_TABLE = "value", "words", "table", "word table", "pattern table"

# Section in the files -> name in the code, and how to read it. Several sections can fill one table.
SECTIONS = {
    "clause_patterns": ("RB_PATTERNS", PATTERN_TABLE),
    "clause_patterns_any_case": ("RB_RX_CI", PATTERN_TABLE),
    "clause_patterns_exact_case": ("RB_RX_CS", PATTERN_TABLE),
    "clause_tool_names": ("RB_PATTERNS", TABLE),
    "result_patterns": ("ASM_PATTERNS", PATTERN_TABLE),
    "result_patterns_any_case": ("ASM_RX_CI", PATTERN_TABLE),
    "result_patterns_exact_case": ("ASM_RX_CS", PATTERN_TABLE),
    "text_patterns": ("NORM_PATTERNS", PATTERN_TABLE),
    "text_patterns_any_case": ("NORM_RX_CI", PATTERN_TABLE),
    "text_patterns_exact_case": ("NORM_RX_CS", PATTERN_TABLE),
    "tool_patterns_any_case": ("CAT_RX_CI", PATTERN_TABLE),
    "tool_patterns_exact_case": ("CAT_RX_CS", PATTERN_TABLE),
    "script_patterns_any_case": ("LR_RX_CI", PATTERN_TABLE),
    "script_patterns_exact_case": ("LR_RX_CS", PATTERN_TABLE),
    "script_letters": ("LR_PATTERNS", TABLE),
    "other_scripts": ("LR_DISALLOWED_RANGES", VALUE),
    "predicate_words": ("PREDICATE", WORD_TABLE),
    "account_words": ("ACCOUNT", WORD_TABLE),
    "account_patterns": ("ACCOUNT", PATTERN_TABLE),
    "account_questions": ("ACCOUNT", TABLE),
    "quantity_words": ("QUANTITY", WORD_TABLE),
    "quantity_patterns": ("QUANTITY", PATTERN_TABLE),
    "quantity_tables": ("QUANTITY", TABLE),
    "quantity_questions": ("QUANTITY", TABLE),
    "loosening_english": ("LOOSEN_EN_WORDS", WORD_TABLE),
    "loosening_phrases": ("LOOSEN_PHRASES", WORD_TABLE),
    "requirement_patterns": ("REQ_PATTERNS", WORD_TABLE),
    "requirement_order": ("RB_REQUIRE_SPEC", VALUE),
    "approval_flag_extra": ("APPROVAL_FLAG_EXTRA_ALTS", WORDS),
    "code_scan_extra": ("CODE_SCAN_EXTRA_ALTS", WORDS),
    "session_revoke_extra": ("SESSION_REVOKE_EXTRA_ALTS", WORDS),
    "deny_words": ("DENY_ALTS", WORDS),
    "escalate_words": ("ESCALATE_ALTS", WORDS),
    "handoff_extra": ("HANDOFF_EXTRA_ALTS", WORDS),
    "exception_words": ("EXC_TRIGGER_ALTS", WORDS),
    "only_to_receiver": ("EXC_ONLY_ALTS", WORDS),
    "target_list_stop": ("COORD_STOP_ALTS", WORDS),
    "determiners": ("DETERMINER", VALUE),
    "outbound_words": ("OUTBOUND_ALTS", WORDS),
    "log_words": ("LOGS_ALTS", WORDS),
    "entity_patterns": ("ENTITY", WORD_TABLE),
    "unsupported_personal_data": ("UNSUPPORTED_PII_ALTS", WORDS),
    "generic_data_nouns": ("_GENERIC_DATA_HEADS", VALUE),
    "generic_data_adjectives": ("_GENERIC_DATA_MODS", VALUE),
    "result_checks": ("ASM_SETS", TABLE),
    "tool_words": ("TOOL_WORD_ALTS", WORDS),
    "span_patterns": ("RB_SPANS", VALUE),
    "external_api_span_position": ("RB_SPANS_EXT_IDX", VALUE),
    "verb_stems": ("GERUND", VALUE),
    "local_tools": ("LOCAL_TOOLS", VALUE),
    "category_cues": ("_CATEGORY_CUES", WORD_TABLE),
    "category_prototypes": ("CATEGORY_PROTOTYPES", VALUE),
    "category_tool_words": ("_TOOL_KEYWORDS", PATTERN_TABLE),
    "category_policy_patterns": ("_EXPLICIT_POLICY_PATTERNS", VALUE),
    "category_annotations": ("CAT_ANN_MAP", VALUE),
    "number_words": ("NUM", VALUE),
    "unit_adjectives": ("UNIT_ADJ", VALUE),
    "fixed_durations": ("SPECIAL", VALUE),
    "plural_units": ("BARE_PLURAL_UNIT_ALTS", VALUE),
    "currencies": ("_CURR_MAP", VALUE),
    "business_hours": ("BUSINESS_ALTS", WORDS),
    "time_zone_short_names": ("TZ_ABBREV", VALUE),
    "time_zone_cities": ("TZ_CITY_MAP", VALUE),
    "capitals_not_time_zones": ("NON_TZ_CAPS", VALUE),
    "words_not_time_zones": ("NON_TZ_TIME_NAMES", VALUE),
    "questions_low_confidence": ("ASM_QUESTIONS", VALUE),
    "result_messages": ("ASM_MSGS", VALUE),
    "clause_messages": ("RB_MSGS", VALUE),
    "model_messages": ("INF_MSGS", VALUE),
    "routes": ("INF_ROUTES", VALUE),
    "readback": ("READBACK", VALUE),
}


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


def _read_section(patterns: PatternTree, shape: str, content):
    """The content of one section in the shape that the code expects."""
    if shape == WORDS:
        return patterns.alternatives(content)
    if shape == WORD_TABLE:
        return {name: patterns.alternatives(words) for name, words in content.items()}
    if shape == PATTERN_TABLE:
        return {name: patterns.text(tree) for name, tree in content.items()}
    return patterns.value(content)


def _add(lexicon: dict, name: str, value, shape: str, path: Path) -> None:
    """Add one section; refuse a name that is there already, because one of the two would get lost."""
    if shape in (VALUE, WORDS):
        value = {name: value}
        table = lexicon
    else:
        table = lexicon.setdefault(name, {})
    repeated = sorted(table.keys() & value.keys())
    if repeated:
        raise ValueError(f"{path.name} defines {name} {repeated} again")
    table.update(value)


def load(data_dir: Path = DATA_DIR) -> dict:
    """The whole lexicon under the names that the code uses: the language words, then every topic file."""
    lexicon = read_file(data_dir / "lang_lexicon.json")
    shared = read_file(data_dir / "lexicon" / SHARED_FILE)
    patterns = PatternTree(shared["shared_patterns"], shared["word_edges"])
    for path in sorted((data_dir / "lexicon").glob("*.json")):
        if path.name == SHARED_FILE:
            continue
        for section, content in read_file(path).items():
            name, shape = SECTIONS[section]
            _add(lexicon, name, _read_section(patterns, shape, content), shape, path)
    return lexicon


LEXICON = load()
