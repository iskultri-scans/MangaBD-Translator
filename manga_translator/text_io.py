"""
Canonical manual-translation exchange format for the zero-API
human-in-the-loop (HITL) copy/paste workflow (Phase 2).

The format is deliberately line oriented so it can be edited in any text
editor, pasted into a chat window, or round-tripped through a spreadsheet::

    # MangaBD-Translator manual translation payload
    # Page: 001.jpg (3 regions)
    # === 001.jpg ===
    [001.jpg:1] HELLO THERE ->
    [001.jpg:2] HOW ARE YOU -> ভালো আছো?
    [001.jpg:3] [SKIP:OCR_FAILED] ->

Rules (ported from MangaBD_V12 ``parse_ai_text``):

* A row is ``[<page>:<region_id>] <rest>``; ``region_id`` is 1-based and refers
  to the position of the region inside ``ctx.text_regions``.
* ``<rest>`` is split at the **first** arrow of ``-> => → ⇒ ➔ ➡``.
  Everything left of the arrow is the source text, everything right is the
  translation.
* An arrowless remainder that contains Bengali is accepted as a
  translation-only row (the left hand side is then empty).
* Placeholder remainders (``""`` ``"()"`` ``"(-)"`` ``"-"`` ``"n/a"``) and skip
  markers (``[SKIP]``, ``[SFX]``, ``[OCR_FAILED]`` ...) are never stored.
* Everything that cannot be parsed is collected instead of silently dropped.

Every module level helper here is **pure Python** (stdlib only) so the format
can be unit tested without ``cv2`` / ``torch`` / ``numpy`` installed.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    'SENTINEL_KEY',
    'ROW_RE',
    'ARROW_RE',
    'PLACEHOLDER_REMAINDERS',
    'SKIP_MARKERS',
    'ParseResult',
    'CoverageReport',
    'page_stem',
    'contains_bengali',
    'strip_llm_wrappers',
    'parse_payload',
    'export_payload',
    'apply_payload',
    'read_payload',
    'write_payload',
]

# --------------------------------------------------------------------------
# Format constants
# --------------------------------------------------------------------------

#: ``[<page>:<region_id>] <rest>`` -- the only structure a row must have.
ROW_RE = re.compile(r"^\s*\[([^:\]]+):(\d+)\]\s*(.*)$")

#: All arrow spellings accepted on import (V12 compatible).
ARROW_RE = re.compile(r"->|=>|\u2192|\u21d2|\u2794|\u27a1")

#: ``[<page>:<region_id>]`` without anchors -- used to find several rows that
#: an LLM collapsed onto a single physical line.
ROW_FIND_RE = re.compile(r"\[([^:\]]+):(\d+)\]")

#: Bengali codepoints U+0980-U+09FF.
BENGALI_RE = re.compile(r"[\u0980-\u09ff]")

#: Remainders that mean "nothing to translate yet".
PLACEHOLDER_REMAINDERS = {"", "()", "(-)", "-", "n/a"}

#: Remainders that mean "this region must not receive text".
SKIP_MARKERS = {
    "[SKIP]",
    "[SKIP:OCR_FAILED]",
    "[EMPTY]",
    "[OCR_FAILED]",
    "[SFX]",
    "[TRANS_FAILED]",
    "[UNTRANSLATED]",
}

#: V12 kept parse failures inside the translation dict under this key so the
#: apply path could skip them while the UI printed them.  :class:`ParseResult`
#: stores them in dedicated lists instead (cleaner), but the key is still
#: recognised and never applied so V12 shaped payloads keep working.
SENTINEL_KEY = ("_unparsed", 0)

_BANNER_PREFIX = "# MangaBD-Translator manual translation payload"


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _as_text(value: Any) -> str:
    """Coerce a region attribute into a single safe line."""
    if value is None:
        return ""
    text = str(value).replace("\r", " ").replace("\n", " / ")
    return text.strip()


def _safe_label(page_label: Any) -> str:
    """Make a page label safe for the ``[page:id]`` tag (no ``:`` / ``]``)."""
    label = _as_text(page_label) or "page"
    for bad in (":", "]", "["):
        label = label.replace(bad, "_")
    return label.strip() or "page"


def page_stem(name: Any) -> str:
    """Normalised page identity used for matching rows back to regions.

    ``001.jpg``, ``001.png`` and ``001_jp.png`` all collapse to ``001``.
    """
    label = _as_text(name)
    if not label:
        return ""
    base = os.path.basename(label)
    stem, _ext = os.path.splitext(base)
    stem = re.sub(r"_\d+$", "", stem)
    return stem.strip().lower()


def contains_bengali(text: Any) -> bool:
    """True when *text* contains at least one Bengali codepoint."""
    return bool(BENGALI_RE.search(_as_text(text)))


def _classify(value: str) -> Optional[str]:
    """Return ``None`` for real text, otherwise ``empty``/``placeholder``/``marker``."""
    value = value.strip()
    if value == "":
        return "empty"
    if value in PLACEHOLDER_REMAINDERS:
        return "placeholder"
    if value.upper() in SKIP_MARKERS or value in SKIP_MARKERS:
        return "marker"
    return None


def _is_fence(line: str) -> bool:
    return line.strip().startswith("```")


# --------------------------------------------------------------------------
# Lenient parsing
# --------------------------------------------------------------------------

def strip_llm_wrappers(content: str) -> str:
    """Drop markdown fences and anything an LLM wrote *before* the first row.

    The banner/header of an exported payload sits before the first row too, so
    it is dropped as well -- those lines are comments and carry no data.
    If no anchor is found the content is returned unchanged (fences removed),
    so an all-comment file still reaches the normal comment skipping path.
    """
    lines = _split_bom(content).split("\n")

    anchor = None
    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if ROW_RE.match(line) or stripped.startswith("# Page") or stripped.startswith("# ==="):
            anchor = idx
            break

    if anchor is None:
        return "\n".join(line for line in lines if not _is_fence(line))

    kept = [line for idx, line in enumerate(lines) if idx >= anchor and not _is_fence(line)]
    return "\n".join(kept)


def _split_bom(content: str) -> str:
    if content.startswith("\ufeff"):
        content = content[1:]
    return content


def _unescape_markdown(text: str) -> str:
    """Undo ``\\[`` / ``\\]`` escaping and trailing line-continuation backslashes."""
    previous = None
    while previous != text:
        previous = text
        text = text.replace("\\[", "[").replace("\\]", "]")
    return text.rstrip("\\")


def _split_multi_row(line: str) -> List[str]:
    """Split a single physical line that contains several ``[page:id]`` rows."""
    matches = list(ROW_FIND_RE.finditer(line))
    if len(matches) < 2:
        return [line]
    rows = []
    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(line)
        rows.append(line[match.start():end])
    return rows


@dataclass
class ParseResult:
    """Outcome of :func:`parse_payload`.

    ``translations`` maps ``(page_label, region_id) -> translation``.  Parse
    failures never raise: they land in :attr:`unparsed` / :attr:`skipped` /
    :attr:`empty` and are summarised in :attr:`stats`.
    """
    translations: Dict[Tuple[str, int], str] = field(default_factory=dict)
    unparsed: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    empty: List[str] = field(default_factory=list)
    stats: Dict[str, int] = field(default_factory=dict)

    @property
    def sentinel(self) -> Dict[str, Any]:
        """V12 shaped report dict stored under ``("_unparsed", 0)``."""
        return {
            "unparsed_lines": list(self.unparsed),
            "skipped_lines": list(self.skipped),
            "empty_rows": list(self.empty),
            "stats": dict(self.stats),
        }

    @property
    def has_failures(self) -> bool:
        return bool(self.unparsed or self.skipped)

    def summary(self) -> str:
        # NOTE: len(self.translations) can be one higher than the number of
        # applied rows because of the V12 sentinel key, so report the counters.
        applied = sum(1 for key in self.translations if key != SENTINEL_KEY)
        parts = [
            f"applied={applied}",
            f"unparsed={len(self.unparsed)}",
            f"skipped={len(self.skipped)}",
            f"empty={len(self.empty)}",
        ]
        return ", ".join(parts)


def parse_payload(content: str, default_page: Optional[str] = None) -> ParseResult:
    """Parse a pasted / uploaded translation payload.

    Never raises on malformed input; every problem is reported.
    """
    result = ParseResult()

    text = _unescape_markdown(strip_llm_wrappers(content))

    seen: Dict[Tuple[str, int], int] = {}
    for raw_line in text.split("\n"):
        line = raw_line.rstrip()
        if not line.strip():
            continue

        if line.lstrip().startswith("#"):
            result.stats["comments"] = result.stats.get("comments", 0) + 1
            continue

        for candidate in _split_multi_row(line):
            candidate = _unescape_markdown(candidate)
            if not candidate.strip():
                continue

            stripped = candidate.lstrip()
            if stripped.startswith("#"):
                result.stats["comments"] = result.stats.get("comments", 0) + 1
                continue

            match = ROW_RE.match(candidate)
            if not match:
                result.unparsed.append(candidate.strip())
                result.stats["unparsed"] = result.stats.get("unparsed", 0) + 1
                continue

            page = match.group(1).strip() or (default_page or "")
            region_id = int(match.group(2))
            rest = match.group(3).strip()

            arrow = ARROW_RE.search(rest)
            if arrow is not None:
                source = rest[:arrow.start()].strip()
                translation = rest[arrow.end():].strip()
                # "[page:1] -> বাংলা" style: nothing on the left, Bengali on the
                # right.  Also "[page:1] বাংলা ->" where only the arrow survived.
                if not translation and contains_bengali(source):
                    translation, source = source, ""
                    result.stats["trailing_arrow"] = result.stats.get("trailing_arrow", 0) + 1
            else:
                remainder = rest.strip()
                if contains_bengali(remainder):
                    translation, source = remainder, ""
                    result.stats["arrowless_bengali"] = result.stats.get("arrowless_bengali", 0) + 1
                else:
                    # Left of the (missing) arrow only: source text, no translation.
                    result.unparsed.append(candidate.strip())
                    result.stats["source_only"] = result.stats.get("source_only", 0) + 1
                    continue

            source_kind = _classify(source)
            translation_kind = _classify(translation)
            tag = f"{page}:{region_id}"

            if translation_kind is None:
                key = (page, region_id)
                if key in seen:
                    result.stats["duplicates"] = result.stats.get("duplicates", 0) + 1
                seen[key] = seen.get(key, 0) + 1
                # Last one wins (V12 behaviour).
                result.translations[key] = translation
                result.stats["applied"] = result.stats.get("applied", 0) + 1
            elif source_kind == "marker":
                result.skipped.append(f"{tag} marker on source side ({source})")
                result.stats["marker"] = result.stats.get("marker", 0) + 1
            elif translation_kind == "marker":
                result.skipped.append(f"{tag} marker ({translation})")
                result.stats["marker"] = result.stats.get("marker", 0) + 1
            elif translation_kind == "placeholder":
                result.skipped.append(f"{tag} placeholder ({translation or '<empty>'})")
                result.stats["placeholder"] = result.stats.get("placeholder", 0) + 1
            else:
                # translation is genuinely empty -> region still needs a translation
                result.empty.append(tag)
                result.stats["empty"] = result.stats.get("empty", 0) + 1

    # V12 compatibility: expose the failures under the sentinel key as well so
    # code that only knows about ``translations`` can still surface them.
    if result.unparsed or result.skipped:
        result.translations[SENTINEL_KEY] = ""  # type: ignore[assignment]

    return result


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------

def export_payload(page_label: str, regions: Sequence[Any], banner: str = _BANNER_PREFIX) -> str:
    """Render *regions* into the fill-in manual translation payload.

    *regions* only needs ``.text`` and ``.translation`` attributes, which keeps
    this function testable with plain stand-ins.
    """
    label = _safe_label(page_label)
    count = len(regions)
    lines = [
        banner,
        f"# Page: {label} ({count} regions)",
        "# Format: [<page>:<region_id>] source text -> translation",
        "# Edit the text AFTER the arrow. Keep the [<page>:<region_id>] tag unchanged.",
        "# Lines starting with '#' are comments; an empty translation leaves that region untouched.",
        "",
        f"# === {label} ({count} regions) ===",
    ]
    for idx, region in enumerate(regions, start=1):
        source = _as_text(getattr(region, "text", None))
        translation = _as_text(getattr(region, "translation", None))
        lines.append(f"[{label}:{idx}] {source} -> {translation}")
    lines.append("")
    return "\n".join(lines)


def read_payload(path: str) -> str:
    """Read a payload file as UTF-8 (BOM tolerant)."""
    with open(path, "r", encoding="utf-8-sig") as handle:
        return handle.read()


def write_payload(path: str, content: str) -> str:
    """Write *content* to *path*, creating parent directories."""
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)
    return path


# --------------------------------------------------------------------------
# Apply + coverage
# --------------------------------------------------------------------------

@dataclass
class CoverageReport:
    """Result of pushing a parsed payload onto the cached text regions."""
    page_label: str = ""
    total: int = 0
    applied: int = 0
    applied_ids: List[int] = field(default_factory=list)
    missing_ids: List[int] = field(default_factory=list)
    non_bengali_ids: List[int] = field(default_factory=list)
    unparsed: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    bengali_required: bool = False

    @property
    def renderable(self) -> int:
        """Regions that will actually receive text (have a source AND a translation)."""
        return self.total - len(self.missing_ids)

    @property
    def complete(self) -> bool:
        return not self.missing_ids

    @property
    def ready(self) -> bool:
        return self.complete and not (self.bengali_required and self.non_bengali_ids)

    def format(self) -> str:
        width = 58
        lines = ["\u2500" * width]
        title = f" manual payload report \u2014 {self.page_label or '(single page)'}"
        lines.append(title)
        lines.append(f"  regions            : {self.total}")
        lines.append(f"  from payload       : {self.applied} applied "
                     f"({', '.join('#%d' % i for i in self.applied_ids) or 'none'})")
        lines.append(f"  renderable         : {self.renderable} / {self.total}")
        if self.missing_ids:
            lines.append(f"  \u26a0 still untranslated : {', '.join('#%d' % i for i in self.missing_ids)}")
        if self.bengali_required and self.non_bengali_ids:
            lines.append(f"  \u26a0 no Bengali text     : {', '.join('#%d' % i for i in self.non_bengali_ids)}")
        if self.unparsed:
            lines.append(f"  \u26a0 unparsed lines ({len(self.unparsed)}):")
            lines.extend(f"        {line}" for line in self.unparsed[:10])
            if len(self.unparsed) > 10:
                lines.append(f"        ... {len(self.unparsed) - 10} more")
        if self.skipped:
            lines.append(f"  \u2169 skipped rows ({len(self.skipped)}):")
            lines.extend(f"        {entry}" for entry in self.skipped[:10])
            if len(self.skipped) > 10:
                lines.append(f"        ... {len(self.skipped) - 10} more")
        for note in self.notes:
            lines.append(f"  \u2139 {note}")
        lines.append(f"  {'\u2705 ready to render' if self.ready else '\u26a0 incomplete \u2014 the renderer will leave the listed regions blank'}")
        lines.append("\u2500" * width)
        return "\n".join(lines)


def apply_payload(
    regions: Sequence[Any],
    parsed: ParseResult,
    page_label: Optional[str] = None,
    bengali_required: bool = False,
) -> CoverageReport:
    """Push parsed translations onto *regions* (in place) and report coverage.

    *regions* must be the same ordered list that produced the payload: the
    region id is simply the 1-based position in this sequence.

    Rows are matched by page label first, then by stem, then -- when the file
    holds rows for exactly one page -- by region id alone.  Anything left over
    is reported rather than guessed.
    """
    index: Dict[Tuple[str, int], str] = {}
    for (page, region_id), value in parsed.translations.items():
        if page == SENTINEL_KEY[0]:
            continue  # V12 sentinel: never applied
        if not isinstance(region_id, int) or region_id <= 0:
            continue
        index[(page_stem(page), region_id)] = value

    stems = sorted({stem for stem, _rid in index})
    wanted_stem = page_stem(page_label) if page_label else ""

    notes: List[str] = []
    if page_label and stems and wanted_stem not in stems:
        if len(stems) == 1:
            notes.append(f"payload page '{stems[0]}' matched '{page_label}' by stem")
        else:
            notes.append(
                f"payload holds pages {stems} but this page is '{page_label}' \u2014 "
                "matching by region id only"
            )

    def lookup(region_id: int) -> Optional[str]:
        # 1. exact page label match
        if wanted_stem:
            value = index.get((wanted_stem, region_id))
            if value is not None:
                return value
        # 2. the payload only ever held one page -> trust the region id
        if len(stems) == 1:
            value = index.get((stems[0], region_id))
            if value is not None:
                return value
        # 3. several pages but this region id is unique across all of them
        if len(stems) > 1:
            matches = [
                value for (_stem, rid), value in index.items() if rid == region_id
            ]
            if len(matches) == 1:
                return matches[0]
        return None

    report = CoverageReport(
        page_label=_as_text(page_label),
        total=len(regions),
        unparsed=list(parsed.unparsed),
        skipped=list(parsed.skipped),
        notes=notes,
        bengali_required=bengali_required,
    )

    for idx, region in enumerate(regions, start=1):
        value = lookup(idx)
        if value is not None:
            region.translation = value
            report.applied += 1
            report.applied_ids.append(idx)

        source = _as_text(getattr(region, "text", None))
        translation = _as_text(getattr(region, "translation", None))
        if source and not translation:
            report.missing_ids.append(idx)
        elif translation and bengali_required and not contains_bengali(translation):
            report.non_bengali_ids.append(idx)

    return report
