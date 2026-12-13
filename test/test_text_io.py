"""
Unit tests for the Phase 2 zero-API copy/paste exchange format
(`manga_translator/text_io.py`).

These tests are intentionally dependency free: `text_io.py` is loaded straight
from disk so `manga_translator/__init__.py` (and therefore cv2 / torch) is
never imported.  They can run on any machine with nothing but pytest.
"""

import importlib.util
import pathlib
import sys

import pytest

# --------------------------------------------------------------------------
# Load text_io.py without triggering manga_translator/__init__.py
# --------------------------------------------------------------------------

_MODULE_PATH = pathlib.Path(__file__).resolve().parents[1] / 'manga_translator' / 'text_io.py'
assert _MODULE_PATH.is_file(), f'missing {_MODULE_PATH}'

_spec = importlib.util.spec_from_file_location('manga_translator_text_io_under_test', _MODULE_PATH)
text_io = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = text_io
_spec.loader.exec_module(text_io)


class FakeRegion:
    """Minimal stand-in for TextBlock (only the attributes text_io touches)."""

    def __init__(self, text='', translation=''):
        self.text = text
        self.translation = translation


def make_regions(*pairs):
    return [FakeRegion(text, translation) for text, translation in pairs]


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------

def test_export_payload_format():
    regions = make_regions(('HELLO', ''), ('HOW ARE YOU', ''))
    out = text_io.export_payload('001.jpg', regions)

    lines = out.split('\n')
    assert lines[0].startswith('# MangaBD-Translator')
    assert lines[1] == '# Page: 001.jpg (2 regions)'
    assert '[001.jpg:1] HELLO -> ' in out
    assert '[001.jpg:2] HOW ARE YOU -> ' in out
    # every data row must be parseable by ROW_RE
    data = [l for l in lines if l.startswith('[')]
    assert len(data) == 2
    for line in data:
        assert text_io.ROW_RE.match(line)


def test_export_payload_is_label_safe():
    # ':' and ']' would break the [page:id] tag
    regions = make_regions(('X', ''))
    out = text_io.export_payload('weird:name].png', regions)
    label = out.split('\n')[1].split('# Page: ')[1].split(' (')[0]
    assert ':' not in label and ']' not in label
    assert text_io.ROW_RE.match(out.split('\n')[7])


def test_export_payload_keeps_existing_translation():
    regions = make_regions(('HELLO', 'হাই'))
    out = text_io.export_payload('p.png', regions)
    assert '[p.png:1] HELLO -> হাই' in out


def test_export_payload_joins_multiline_source():
    regions = [FakeRegion(text='line1\nline2', translation='')]
    out = text_io.export_payload('p.png', regions)
    assert '[p.png:1] line1 / line2 -> ' in out


# --------------------------------------------------------------------------
# Round trip
# --------------------------------------------------------------------------

def test_export_parse_apply_roundtrip():
    regions = make_regions(('HELLO', ''), ('HOW ARE YOU', ''), ('BYE', ''))
    exported = text_io.export_payload('001.jpg', regions)

    # human fills in the translations, one of them is left blank on purpose
    filled = exported.replace('[001.jpg:1] HELLO -> ', '[001.jpg:1] HELLO -> হ্যালো')
    filled = filled.replace('[001.jpg:3] BYE -> ', '[001.jpg:3] BYE -> ')

    parsed = text_io.parse_payload(filled)
    report = text_io.apply_payload(regions, parsed, page_label='001.jpg',
                                   bengali_required=True)

    assert regions[0].translation == 'হ্যালো'
    assert report.applied == 1
    assert report.applied_ids == [1]
    assert report.missing_ids == [2, 3]
    assert not report.complete
    assert not report.ready


def test_roundtrip_all_filled_is_ready():
    regions = make_regions(('HELLO', ''), ('HOW ARE YOU', ''))
    exported = text_io.export_payload('001.jpg', regions)
    filled = (exported
              .replace('[001.jpg:1] HELLO -> ', '[001.jpg:1] HELLO -> হ্যালো')
              .replace('[001.jpg:2] HOW ARE YOU -> ', '[001.jpg:2] HOW ARE YOU -> কেমন আছো'))

    parsed = text_io.parse_payload(filled)
    report = text_io.apply_payload(regions, parsed, page_label='001.jpg',
                                   bengali_required=True)

    assert report.applied == 2
    assert report.missing_ids == []
    assert report.non_bengali_ids == []
    assert report.complete and report.ready
    text = report.format()
    assert 'ready to render' in text
    assert '2 / 2' in text


# --------------------------------------------------------------------------
# Lenient parsing
# --------------------------------------------------------------------------

@pytest.mark.parametrize('arrow', ['->', '=>', '\u2192', '\u21d2', '\u2794', '\u27a1'])
def test_parse_accepts_every_arrow_spelling(arrow):
    parsed = text_io.parse_payload(f'[p.png:1] HELLO {arrow} \u09b9\u09be\u09b2\u09cb')
    assert parsed.translations[('p.png', 1)] == '\u09b9\u09be\u09b2\u09cb'
    assert parsed.unparsed == []


def test_parse_splits_at_first_arrow_only():
    parsed = text_io.parse_payload('[p.png:1] A -> B -> \u0995\u09c7')
    # only the FIRST arrow is a separator, the rest belongs to the translation
    assert parsed.translations[('p.png', 1)] == 'B -> \u0995\u09c7'


def test_parse_strips_markdown_fences_and_llm_preamble():
    content = (
        'Sure! Here is the translation you asked for:\n'
        '```text\n'
        'I hope this helps.\n'
        '\n'
        '# Page: p.png (1 regions)\n'
        '[p.png:1] HELLO -> \u09b9\u09be\u09b2\u09cb\n'
        '```\n'
    )
    parsed = text_io.parse_payload(content)
    assert parsed.translations[('p.png', 1)] == '\u09b9\u09be\u09b2\u09cb'
    assert parsed.unparsed == []


def test_parse_trailing_llm_chatter_is_reported_not_applied():
    # Data is never silently dropped: anything after the payload is surfaced
    # in the unparsed report so the user can see it was ignored.
    content = (
        '# Page: p.png (1 regions)\n'
        '[p.png:1] HELLO -> \u09b9\u09be\u09b2\u09cb\n'
        '```\n'
        'Let me know if you need more.\n'
    )
    parsed = text_io.parse_payload(content)
    assert parsed.translations[('p.png', 1)] == '\u09b9\u09be\u09b2\u09cb'
    assert parsed.unparsed == ['Let me know if you need more.']


def test_parse_unescapes_markdown_escapes():
    parsed = text_io.parse_payload('\\[p.png:1\\] HELLO -> \u09b9\u09be\u09b2\u09cb')
    assert parsed.translations[('p.png', 1)] == '\u09b9\u09be\u09b2\u09cb'


def test_parse_arrowless_bengali_is_translation_only():
    parsed = text_io.parse_payload('[p.png:1] \u09ac\u09be\u0982\u09b2\u09be \u09ad\u09be\u09b2\u09cb')
    assert parsed.translations[('p.png', 1)] == '\u09ac\u09be\u0982\u09b2\u09be \u09ad\u09be\u09b2\u09cb'
    assert parsed.stats.get('arrowless_bengali') == 1


def test_parse_arrowless_english_is_reported_as_source_only():
    parsed = text_io.parse_payload('[p.png:1] HELLO THERE')
    assert parsed.translations == {} or all(k != ('p.png', 1) for k in parsed.translations)
    assert parsed.unparsed == ['[p.png:1] HELLO THERE']
    assert parsed.stats.get('source_only') == 1


def test_parse_trailing_arrow_with_bengali_on_the_left():
    parsed = text_io.parse_payload('[p.png:1] \u09b9\u09be\u09b2\u09cb ->')
    assert parsed.translations[('p.png', 1)] == '\u09b9\u09be\u09b2\u09cb'
    assert parsed.stats.get('trailing_arrow') == 1


@pytest.mark.parametrize('marker', ['[SKIP]', '[SKIP:OCR_FAILED]', '[EMPTY]',
                                    '[OCR_FAILED]', '[SFX]', '[TRANS_FAILED]',
                                    '[UNTRANSLATED]'])
def test_parse_skip_markers_are_never_stored(marker):
    parsed = text_io.parse_payload(f'[p.png:1] SOME TEXT -> {marker}')
    assert ('p.png', 1) not in parsed.translations
    assert any('p.png:1' in entry for entry in parsed.skipped)
    assert parsed.stats.get('marker') == 1


def test_parse_marker_on_source_side_is_skipped():
    parsed = text_io.parse_payload('[p.png:1] [SKIP:OCR_FAILED] -> ')
    assert ('p.png', 1) not in parsed.translations
    assert parsed.skipped and 'marker on source side' in parsed.skipped[0]


@pytest.mark.parametrize('placeholder', ['', '()', '(-)', '-', 'n/a'])
def test_parse_placeholders_are_not_applied(placeholder):
    parsed = text_io.parse_payload(f'[p.png:1] HELLO -> {placeholder}')
    assert ('p.png', 1) not in parsed.translations
    assert parsed.empty == ['p.png:1'] or parsed.skipped


def test_parse_malformed_lines_are_reported_not_dropped():
    content = (
        '[p.png:1] HELLO -> \u09b9\u09be\u09b2\u09cb\n'
        'this is not a row at all\n'
        '[p.png:2] HOW ARE YOU -> \u0995\u09c7\u09ae\u09a8\n'
    )
    parsed = text_io.parse_payload(content)
    assert len([k for k in parsed.translations if k != text_io.SENTINEL_KEY]) == 2
    assert parsed.unparsed == ['this is not a row at all']


def test_parse_sentinel_key_is_present_and_never_applied():
    # Garbage AFTER the payload rows is reported (garbage before the first row
    # is treated as an LLM preamble and dropped by strip_llm_wrappers).
    parsed = text_io.parse_payload('[p.png:1] A -> \u09b9\u09be\u09b2\u09cb\ngarbage line')
    assert text_io.SENTINEL_KEY in parsed.translations
    assert parsed.sentinel['unparsed_lines'] == ['garbage line']

    regions = make_regions(('A', ''))
    report = text_io.apply_payload(regions, parsed, page_label='p.png')
    assert regions[0].translation == '\u09b9\u09be\u09b2\u09cb'
    assert report.unparsed == ['garbage line']
    # the sentinel key itself never ends up being applied to a region
    assert text_io.SENTINEL_KEY[0] == '_unparsed'


def test_parse_preamble_before_first_row_is_dropped():
    parsed = text_io.parse_payload('Here is your translation:\n\n'
                                   '[p.png:1] A -> \u09b9\u09be\u09b2\u09cb\n')
    assert parsed.translations[('p.png', 1)] == '\u09b9\u09be\u09b2\u09cb'
    assert parsed.unparsed == []


def test_parse_duplicate_rows_last_wins():
    content = (
        '[p.png:1] A -> first\n'
        '[p.png:1] A -> second\n'
    )
    parsed = text_io.parse_payload(content)
    assert parsed.translations[('p.png', 1)] == 'second'
    assert parsed.stats.get('duplicates') == 1


def test_parse_single_line_blob_with_several_rows():
    content = '[p.png:1] A -> \u09b9\u09be\u09b2\u09cb [p.png:2] B -> \u0995\u09c7 [p.png:3] C -> \u09ac\u09be\u09b2'
    parsed = text_io.parse_payload(content)
    assert len([k for k in parsed.translations if k != text_io.SENTINEL_KEY]) == 3


def test_parse_comments_and_blank_lines_ignored():
    content = (
        '# a comment\n'
        '\n'
        '   \n'
        '[p.png:1] A -> \u09b9\u09be\u09b2\u09cb\n'
    )
    parsed = text_io.parse_payload(content)
    assert parsed.unparsed == []
    assert parsed.translations[('p.png', 1)] == '\u09b9\u09be\u09b2\u09cb'


def test_parse_bom_is_stripped():
    parsed = text_io.parse_payload('\ufeff[p.png:1] A -> \u09b9\u09be\u09b2\u09cb')
    assert parsed.translations[('p.png', 1)] == '\u09b9\u09be\u09b2\u09cb'


# --------------------------------------------------------------------------
# Matching back onto regions
# --------------------------------------------------------------------------

def test_page_stem_normalises_extension_and_suffix():
    assert text_io.page_stem('001.jpg') == '001'
    assert text_io.page_stem('001.png') == '001'
    assert text_io.page_stem('/a/b/001.png') == '001'
    # a trailing _<n> copy counter is dropped, other suffixes are kept
    assert text_io.page_stem('001_2.png') == '001'
    assert text_io.page_stem('001_jp.png') == '001_jp'
    assert text_io.page_stem('') == ''


def test_apply_matches_when_page_label_differs_by_extension():
    regions = make_regions(('A', ''), ('B', ''))
    parsed = text_io.parse_payload('[001.png:1] A -> \u09b9\u09be\u09b2\u09cb\n'
                                   '[001.png:2] B -> \u0995\u09c7')
    report = text_io.apply_payload(regions, parsed, page_label='001.jpg')
    assert report.applied == 2
    assert report.missing_ids == []
    assert regions[0].translation == '\u09b9\u09be\u09b2\u09cb'


def test_apply_without_page_label_uses_the_only_page_in_the_file():
    regions = make_regions(('A', ''))
    parsed = text_io.parse_payload('[whatever.jpg:1] A -> \u09b9\u09be\u09b2\u09cb')
    report = text_io.apply_payload(regions, parsed, page_label=None)
    assert report.applied == 1


def test_apply_reports_page_label_mismatch():
    regions = make_regions(('A', ''))
    parsed = text_io.parse_payload('[zzz.jpg:1] A -> \u09b9\u09be\u09b2\u09cb')
    report = text_io.apply_payload(regions, parsed, page_label='001.jpg')
    # only one page in the file -> matched anyway, but noted
    assert report.applied == 1
    assert report.notes and 'stem' in report.notes[0]


def test_apply_keeps_cached_translation_when_payload_row_is_blank():
    regions = make_regions(('A', '\u09b9\u09be\u09b2\u09cb (machine)'))
    parsed = text_io.parse_payload('[p.png:1] A -> ')
    report = text_io.apply_payload(regions, parsed, page_label='p.png')
    assert regions[0].translation == '\u09b9\u09be\u09b2\u09cb (machine)'
    assert report.applied == 0
    assert report.missing_ids == []


def test_apply_coverage_ignores_regions_without_source_text():
    regions = make_regions(('A', ''), ('', ''))
    parsed = text_io.parse_payload('[p.png:1] A -> \u09b9\u09be\u09b2\u09cb')
    report = text_io.apply_payload(regions, parsed, page_label='p.png')
    # region 2 has no source text -> it cannot be translated, so it is not "missing"
    assert report.missing_ids == []
    assert report.complete


def test_apply_bengali_required_flags_non_bengali_translations():
    regions = make_regions(('A', ''), ('B', ''))
    parsed = text_io.parse_payload('[p.png:1] A -> \u09b9\u09be\u09b2\u09cb\n'
                                   '[p.png:2] B -> STILL ENGLISH')
    report = text_io.apply_payload(regions, parsed, page_label='p.png',
                                   bengali_required=True)
    assert report.non_bengali_ids == [2]
    assert report.complete
    assert not report.ready
    assert 'no Bengali text' in report.format()


def test_apply_bengali_not_required_by_default():
    regions = make_regions(('B', ''))
    parsed = text_io.parse_payload('[p.png:1] B -> STILL ENGLISH')
    report = text_io.apply_payload(regions, parsed, page_label='p.png')
    assert report.non_bengali_ids == []
    assert report.ready


def test_report_format_mentions_missing_regions():
    regions = make_regions(('A', ''), ('B', ''))
    parsed = text_io.parse_payload('[p.png:1] A -> \u09b9\u09be\u09b2\u09cb')
    report = text_io.apply_payload(regions, parsed, page_label='p.png')
    text = report.format()
    assert '#2' in text
    assert 'incomplete' in text
    assert 'renderable         : 1 / 2' in text


# --------------------------------------------------------------------------
# File helpers
# --------------------------------------------------------------------------

def test_write_and_read_payload_roundtrip(tmp_path):
    path = str(tmp_path / 'sub' / 'page.manual.txt')
    regions = make_regions(('HELLO', ''))
    text_io.write_payload(path, text_io.export_payload('p.png', regions))
    assert pathlib.Path(path).is_file()
    assert text_io.read_payload(path) == text_io.export_payload('p.png', regions)


def test_read_payload_strips_bom(tmp_path):
    path = tmp_path / 'bom.txt'
    path.write_text('\ufeff[p.png:1] A -> \u09b9\u09be\u09b2\u09cb', encoding='utf-8')
    parsed = text_io.parse_payload(text_io.read_payload(str(path)))
    assert parsed.translations[('p.png', 1)] == '\u09b9\u09be\u09b2\u09cb'


def test_contains_bengali():
    assert text_io.contains_bengali('\u09ac\u09be\u0982\u09b2\u09be')
    assert text_io.contains_bengali('abc \u0995\u09c7 def')
    assert not text_io.contains_bengali('hello')
    assert not text_io.contains_bengali(None)


def test_never_raises_on_garbage():
    for garbage in ['', '\x00\x01', '[' * 50, '[a:b] x -> y', '[[[:::]]]',
                    '[p.png:0] zero -> x', '[p.png:-1] neg -> x']:
        parsed = text_io.parse_payload(garbage)
        assert isinstance(parsed, text_io.ParseResult)
        regions = make_regions(('x', ''))
        report = text_io.apply_payload(regions, parsed, page_label='p.png')
        assert isinstance(report, text_io.CoverageReport)
        assert isinstance(report.format(), str)


# ==========================================================================
# Phase 2 wiring: --save-cache / --load-cache / --paste-text
#
# manga_translator.py cannot be imported here (it pulls in cv2 / pydantic), so
# the cache helpers are extracted with ast + exec'd against stdlib-only
# globals, and the pipeline wiring is asserted structurally.
# ==========================================================================

import ast
import logging
import os
import pickle  # noqa: F401  (used by the exec'd functions)

_CORE_PATH = pathlib.Path(__file__).resolve().parents[1] / 'manga_translator' / 'manga_translator.py'
_ARGS_PATH = pathlib.Path(__file__).resolve().parents[1] / 'manga_translator' / 'args.py'
_LOCAL_PATH = pathlib.Path(__file__).resolve().parents[1] / 'manga_translator' / 'mode' / 'local.py'

_CACHE_FUNCS = ('save_render_cache', 'load_render_cache', 'save_manual_cache')
_CACHE_CONSTS = ('RENDER_CACHE_VERSION', 'RENDER_CACHE_SUFFIX', 'PAYLOAD_SUFFIX')


class FakeContext(dict):
    """Mirrors manga_translator.utils.generic.Context (dict + attribute access)."""

    def __getattr__(self, item):
        return self.get(item)

    def __setattr__(self, key, value):
        self[key] = value


def _load_cache_namespace():
    """Exec the real cache helpers out of manga_translator.py, stdlib only."""
    tree = ast.parse(_CORE_PATH.read_text(encoding='utf-8'), filename=str(_CORE_PATH))

    nodes = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in _CACHE_FUNCS:
            nodes.append(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in _CACHE_CONSTS:
                    nodes.append(node)

    found_funcs = {n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    found_consts = {t.id for n in nodes if isinstance(n, ast.Assign)
                    for t in n.targets if isinstance(t, ast.Name)}
    assert found_funcs == set(_CACHE_FUNCS), f'missing in {_CORE_PATH}: {set(_CACHE_FUNCS) - found_funcs}'
    assert found_consts == set(_CACHE_CONSTS), f'missing in {_CORE_PATH}: {set(_CACHE_CONSTS) - found_consts}'

    # keep source order so the constants are bound before the functions run
    nodes.sort(key=lambda n: n.lineno)
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)

    namespace = {
        '__name__': 'manga_translator_cache_under_test',
        'os': __import__('os'),
        'pickle': pickle,
        'logger': logging.getLogger('test_text_io.cache'),
        'text_io': text_io,
        'Context': FakeContext,
        'Optional': __import__('typing').Optional,
        'Tuple': __import__('typing').Tuple,
    }
    exec(compile(module, str(_CORE_PATH), 'exec'), namespace)
    return namespace


CACHE_NS = _load_cache_namespace()
save_render_cache = CACHE_NS['save_render_cache']
load_render_cache = CACHE_NS['load_render_cache']
save_manual_cache = CACHE_NS['save_manual_cache']


def _fake_ctx(regions=None, quality=92):
    ctx = FakeContext()
    ctx.input = 'PIL-IMAGE-PLACEHOLDER'
    ctx.img_alpha = None
    ctx.img_inpainted = b'not-really-an-array'
    ctx.text_regions = regions if regions is not None else make_regions(('HELLO', ''), ('BYE', ''))
    ctx.save_quality = quality
    return ctx


# --- save_render_cache / load_render_cache ---------------------------------

def test_save_and_load_render_cache_roundtrip(tmp_path):
    path = str(tmp_path / 'page.mtcache.pkl')
    regions = make_regions(('HELLO', ''), ('BYE', ''))
    ctx = _fake_ctx(regions, quality=88)

    save_render_cache(path, ctx, source_name='001.jpg', save_quality=88)

    payload = load_render_cache(path)
    assert payload['version'] == CACHE_NS['RENDER_CACHE_VERSION']
    assert payload['source_name'] == '001.jpg'
    assert payload['input'] == 'PIL-IMAGE-PLACEHOLDER'
    assert payload['img_alpha'] is None
    assert payload['img_inpainted'] == b'not-really-an-array'
    assert payload['save_quality'] == 88
    assert len(payload['text_regions']) == 2
    assert payload['text_regions'][0].text == 'HELLO'
    # nothing beyond the documented minimal payload
    assert set(payload) == {'version', 'source_name', 'input', 'img_alpha',
                            'img_inpainted', 'text_regions', 'save_quality'}


def test_save_render_cache_creates_parent_dir(tmp_path):
    path = str(tmp_path / 'a' / 'b' / 'page.mtcache.pkl')
    save_render_cache(path, _fake_ctx())
    assert pathlib.Path(path).is_file()
    # written atomically -> no stray temp file left behind
    assert not pathlib.Path(path + '.tmp').exists()


def test_load_render_cache_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_render_cache(str(tmp_path / 'nope.pkl'))
    with pytest.raises(FileNotFoundError):
        load_render_cache('')


def test_load_render_cache_rejects_wrong_version(tmp_path):
    path = str(tmp_path / 'bad.pkl')
    with open(path, 'wb') as handle:
        pickle.dump({'version': 999, 'img_inpainted': b'x', 'input': 'y'}, handle)
    with pytest.raises(ValueError, match='not a render cache'):
        load_render_cache(path)


def test_load_render_cache_rejects_non_dict(tmp_path):
    path = str(tmp_path / 'list.pkl')
    with open(path, 'wb') as handle:
        pickle.dump(['not', 'a', 'cache'], handle)
    with pytest.raises(ValueError, match='not a render cache'):
        load_render_cache(path)


def test_load_render_cache_requires_inpainted_image(tmp_path):
    path = str(tmp_path / 'noinpaint.pkl')
    save_render_cache(path, _fake_ctx())
    payload = load_render_cache(path)
    payload['img_inpainted'] = None
    with open(path, 'wb') as handle:
        pickle.dump(payload, handle)
    with pytest.raises(ValueError, match='no inpainted image'):
        load_render_cache(path)


def test_load_render_cache_requires_source_image(tmp_path):
    path = str(tmp_path / 'noinput.pkl')
    save_render_cache(path, _fake_ctx())
    payload = load_render_cache(path)
    payload['input'] = None
    with open(path, 'wb') as handle:
        pickle.dump(payload, handle)
    with pytest.raises(ValueError, match='no source image'):
        load_render_cache(path)


# --- save_manual_cache (extraction side) -----------------------------------

def test_save_manual_cache_writes_both_files(tmp_path, caplog):
    dest = str(tmp_path / 'out' / '001.png')
    regions = make_regions(('HELLO', ''), ('HOW ARE YOU', ''))
    ctx = _fake_ctx(regions)

    with caplog.at_level(logging.INFO):
        result = save_manual_cache(None, 'in/001.jpg', dest, ctx)

    cache_path = str(tmp_path / 'out' / '001.mtcache.pkl')
    payload_path = str(tmp_path / 'out' / '001.manual.txt')
    assert result == (cache_path, payload_path)
    assert pathlib.Path(cache_path).is_file()
    assert pathlib.Path(payload_path).is_file()

    content = pathlib.Path(payload_path).read_text(encoding='utf-8')
    assert '# Page: 001.jpg (2 regions)' in content
    assert '[001.jpg:1] HELLO -> ' in content
    assert '[001.jpg:2] HOW ARE YOU -> ' in content
    assert '001.mtcache.pkl' in caplog.text

    payload = load_render_cache(cache_path)
    assert payload['source_name'] == '001.jpg'


def test_save_manual_cache_skips_pages_without_text(tmp_path, caplog):
    ctx = _fake_ctx(regions=[])
    with caplog.at_level(logging.WARNING):
        result = save_manual_cache(None, 'in/001.jpg', str(tmp_path / '001.png'), ctx)
    assert result is None
    assert list(tmp_path.iterdir()) == []
    assert 'no text regions' in caplog.text


def test_save_manual_cache_skips_pages_without_inpainted_image(tmp_path, caplog):
    ctx = _fake_ctx()
    ctx.img_inpainted = None
    with caplog.at_level(logging.WARNING):
        result = save_manual_cache(None, 'in/001.jpg', str(tmp_path / '001.png'), ctx)
    assert result is None
    assert list(tmp_path.iterdir()) == []
    assert 'inpainting produced no image' in caplog.text


def test_full_hitl_flow_extract_fill_render(tmp_path):
    """The whole Phase 2 data flow, using the real cache + text_io code."""
    dest = str(tmp_path / '001.png')
    # region 3 is an OCR failure: no source text at all, so nothing to render
    regions = make_regions(('HELLO THERE', ''), ('HOW ARE YOU', ''), ('', ''))
    ctx = _fake_ctx(regions)

    # --- Step 11: extraction ------------------------------------------------
    cache_path, payload_path = save_manual_cache(None, 'pages/001.jpg', dest, ctx)
    assert pathlib.Path(cache_path).is_file() and pathlib.Path(payload_path).is_file()

    # --- Step 12: human edits the payload -----------------------------------
    filled = pathlib.Path(payload_path).read_text(encoding='utf-8')
    filled = filled.replace('[001.jpg:1] HELLO THERE -> ',
                            '[001.jpg:1] HELLO THERE -> \u09b9\u09be\u09b2\u09cb \u099c\u09be\u09a8\u09c1\u09a8')
    filled = filled.replace('[001.jpg:2] HOW ARE YOU -> ',
                            '[001.jpg:2] HOW ARE YOU -> \u0995\u09c7\u09ae\u09a8 \u0986\u099b\u09cb?')
    pathlib.Path(payload_path).write_text(filled, encoding='utf-8')

    # --- Step 13: render-only ----------------------------------------------
    payload = load_render_cache(cache_path)
    assert payload['source_name'] == '001.jpg'

    parsed = text_io.parse_payload(text_io.read_payload(payload_path))
    report = text_io.apply_payload(payload['text_regions'], parsed,
                                   page_label=payload['source_name'],
                                   bengali_required=True)

    assert report.applied == 2
    # region 3 has no source text at all -> never counted as "missing"
    assert report.missing_ids == []
    assert report.non_bengali_ids == []
    assert report.complete and report.ready
    assert payload['text_regions'][0].translation.startswith('\u09b9\u09be\u09b2\u09cb')
    assert 'ready to render' in report.format()


# --- structural wiring ------------------------------------------------------

def _source(path):
    return path.read_text(encoding='utf-8')


def test_args_declares_the_three_new_flags():
    source = _source(_ARGS_PATH)
    tree = ast.parse(source, filename=str(_ARGS_PATH))
    flags = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                flags[node.args[0].value] = {kw.arg: kw.value for kw in node.keywords}

    assert '--save-cache' in flags and '--load-cache' in flags and '--paste-text' in flags
    # extraction / render-only are mutually exclusive
    assert flags['--save-cache']['action'].value == 'store_true'
    assert isinstance(flags['--load-cache']['type'], ast.Name) and flags['--load-cache']['type'].id == 'str'
    assert isinstance(flags['--paste-text']['type'], ast.Name) and flags['--paste-text']['type'].id == 'str'
    assert 'mtcache.pkl' in flags['--save-cache']['help'].value
    assert 'manual.txt' in flags['--save-cache']['help'].value


def test_translate_short_circuits_to_render_only():
    tree = ast.parse(_source(_CORE_PATH), filename=str(_CORE_PATH))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MangaTranslator')
    method = next(n for n in cls.body
                  if isinstance(n, ast.AsyncFunctionDef) and n.name == '_translate')

    # first statement must be the --load-cache short circuit
    first = method.body[0]
    assert isinstance(first, ast.If), type(first).__name__
    assert ast.unparse(first.test) == 'self.load_cache'
    ret = first.body[0]
    assert isinstance(ret, ast.Return)
    assert '_translate_from_cache' in ast.unparse(ret.value)

    # ... and an extraction short circuit before rendering
    unparse = ast.unparse(method)
    assert unparse.index('self.save_cache') < unparse.index("_report_progress('rendering')")

    for name in ('_translate_from_cache', 'save_manual_cache'):
        assert any(isinstance(n, ast.AsyncFunctionDef if name.startswith('_translate')
                              else ast.FunctionDef) and n.name == name
                   for n in cls.body), f'{name} missing from MangaTranslator'


def test_model_preload_is_skipped_in_render_only_mode():
    tree = ast.parse(_source(_CORE_PATH), filename=str(_CORE_PATH))
    hits = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "'Loading models'" in ast.unparse(node):
            assert 'not self.load_cache' in ast.unparse(node.test), ast.unparse(node.test)
            hits += 1
    assert hits == 2, f'expected 2 preload guards, found {hits}'


def test_local_mode_persists_the_manual_cache():
    tree = ast.parse(_source(_LOCAL_PATH), filename=str(_LOCAL_PATH))
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and ast.unparse(n.func) == 'self.save_manual_cache']
    assert len(calls) == 2, f'expected 2 save_manual_cache call sites, found {len(calls)}'

    # every call site must sit under `if self.save_cache:`
    guarded = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and 'self.save_cache' in ast.unparse(node.test):
            for child in ast.walk(node):
                guarded.add(id(child))
    assert all(id(c) in guarded for c in calls), 'unguarded save_manual_cache call'


def test_conflicting_flag_combinations_are_rejected():
    source = _source(_CORE_PATH)
    assert "'--load-cache cannot be combined with --load-text" in source
    assert "'--paste-text requires --load-cache.'" in source
    assert '--save-cache is an extraction mode' in source
    assert '--save-cache / --load-cache require --batch-size 1' in source


def _load_resolve_paths():
    """Exec the real _resolve_cache_paths() out of manga_translator.py."""
    tree = ast.parse(_source(_CORE_PATH), filename=str(_CORE_PATH))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MangaTranslator')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_resolve_cache_paths')
    module = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = dict(CACHE_NS)
    exec(compile(module, str(_CORE_PATH), 'exec'), namespace)
    return namespace['_resolve_cache_paths']


resolve_cache_paths = _load_resolve_paths()


class FakeTranslator:
    def __init__(self, load_cache=None, paste_text=None):
        self.load_cache = load_cache
        self.paste_text = paste_text
        self._load_cache_path = None
        self._paste_text_path = None


def test_resolve_cache_paths_plain_file(tmp_path):
    cache = str(tmp_path / 'page.mtcache.pkl')
    paste = str(tmp_path / 'page.manual.txt')
    t = FakeTranslator(load_cache=cache, paste_text=paste)
    assert resolve_cache_paths(t, 'ignored.png') is True
    assert t._load_cache_path == cache
    assert t._paste_text_path == paste


def test_resolve_cache_paths_directory_mode(tmp_path):
    dest = str(tmp_path / 'rendered' / '001.png')
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    cache = str(tmp_path / '001.mtcache.pkl')
    paste = str(tmp_path / '001.manual.txt')
    open(cache, 'wb').close()
    with open(paste, 'w', encoding='utf-8') as fh:
        fh.write('# Page: 001.jpg (0 regions)\n')

    t = FakeTranslator(load_cache=str(tmp_path), paste_text=str(tmp_path))
    assert resolve_cache_paths(t, dest) is True
    assert t._load_cache_path == cache
    assert t._paste_text_path == paste


def test_resolve_cache_paths_skips_pages_without_cache(tmp_path, caplog):
    dest = str(tmp_path / 'rendered' / 'no_text.png')
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    t = FakeTranslator(load_cache=str(tmp_path), paste_text=str(tmp_path))
    with caplog.at_level(logging.INFO):
        assert resolve_cache_paths(t, dest) is False
    assert 'no render cache' in caplog.text


def test_resolve_cache_paths_missing_payload_falls_back_to_cache(tmp_path, caplog):
    dest = str(tmp_path / 'rendered' / '001.png')
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    open(str(tmp_path / '001.mtcache.pkl'), 'wb').close()

    t = FakeTranslator(load_cache=str(tmp_path), paste_text=str(tmp_path))
    with caplog.at_level(logging.WARNING):
        assert resolve_cache_paths(t, dest) is True
    assert t._load_cache_path == str(tmp_path / '001.mtcache.pkl')
    assert t._paste_text_path is None
    assert 'rendering the cached text as-is' in caplog.text


def test_resolve_cache_paths_noop_without_load_cache():
    t = FakeTranslator()
    assert resolve_cache_paths(t, 'whatever.png') is True
    assert t._load_cache_path is None and t._paste_text_path is None
