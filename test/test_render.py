import os
import sys
import cv2
import pytest
import numpy as np

from manga_translator.rendering import dispatch as dispatch_rendering, dispatch_eng_render, text_render
from manga_translator.utils import (
    TextBlock,
    visualize_textblocks,
)


RENDER_IMAGE_FOLDER = 'test/testdata/render'
os.makedirs(RENDER_IMAGE_FOLDER, exist_ok=True)

def save_result(path, img, regions):
    path = os.path.join(RENDER_IMAGE_FOLDER, path)
    cv2.imwrite(path, visualize_textblocks(img, regions))


@pytest.mark.asyncio
async def test_default_renderer():
    width, height = 1000, 1000
    img = np.zeros((height, width, 3))
    regions = [
        TextBlock(
            [[[10, 10], [200, 10], [10, 400], [200, 400]]],
            texts=['a', 'b','c', 'd', 'e', 'f'],
            translation='aaaaaa bbbbbbbbbbbb cccc ddddddddddd eeeeeeeeeeeeee fff'
        ),
        TextBlock(
            [[[410, 10], [900, 10], [410, 800], [900, 800]]],
            texts=['eng', 'pne'],
            translation=#'aaaaaa bbbbbbbbbbbb cccc' \
                # 'dddddddddddddddddddddddddddddddddddddddddddddddddddd eeeeeeeeeeeeee fff' \
                # 'dddddddddddddddddddddddddddddddddddddddddddddddddddd fff' \
                # 'dddddddddddddddddddddddddddddddddddddddddddddddddddd ' \
                'normal english sentences can be hyphenated! ' \
                'Pneumonoultramicroscopicsilicovolcanoconiosis'
        ),
    ]
    for region in regions:
        region.target_lang = 'ENG'
        region.set_font_colors([255, 255, 255], [200, 200, 200])
        region.font_size = 100

    img_rendered = await dispatch_rendering(img, regions, hyphenate=False)
    save_result('default1.png', img_rendered, regions)


ARABIC = 'مرحبا يا صديقي، هل أنت مستعد للمغامرة؟'

def test_arabic_wraps_in_reading_order():
    text_render.set_font('')
    lines, widths = text_render.calc_horizontal_rtl(48, ARABIC, 300, 140)
    # Lines break at spaces only, keep the space after the comma,
    # and the sentence starts on the first line
    assert len(lines) > 1
    assert ' '.join(lines) == ARABIC
    assert lines[0].startswith('مرحبا')
    assert widths == [text_render.get_rtl_string_width(48, line) for line in lines]

def test_arabic_translation_is_rendered_as_is():
    # Shaping and right-to-left layout happen in the renderer, so the
    # translation keeps its logical order, Latin words and digits included
    region = TextBlock([[[10, 10], [200, 10], [10, 400], [200, 400]]], texts=['a'], translation='اقرأ manga كل يوم 3 مرات')
    region.target_lang = 'ARA'
    assert region.get_translation_for_rendering() == 'اقرأ manga كل يوم 3 مرات'

@pytest.mark.asyncio
async def test_default_renderer_arabic():
    width, height = 600, 600
    img = np.zeros((height, width, 3))
    region = TextBlock([[[10, 10], [500, 10], [10, 300], [500, 300]]], texts=['a'], translation=ARABIC)
    region.target_lang = 'ARA'
    region.set_font_colors([255, 255, 255], [0, 0, 0])
    region.font_size = 48

    blank = img.copy()
    img_rendered = await dispatch_rendering(img, [region], hyphenate=False)
    assert (img_rendered != blank).any()
    save_result('default_arabic.png', img_rendered, [region])

BENGALI = 'ফ্রি জ্ঞান ক্ষমতা যুক্তাক্ষর বাংলা'

def test_bengali_is_registered_as_horizontal_language():
    from manga_translator.translators.common import VALID_LANGUAGES, ISO_639_1_TO_VALID_LANGUAGES
    from manga_translator.utils import LANGUAGE_ORIENTATION_PRESETS

    assert 'BEN' in VALID_LANGUAGES
    assert VALID_LANGUAGES['BEN'] == 'Bengali'
    assert ISO_639_1_TO_VALID_LANGUAGES['bn'] == 'BEN'
    # Bengali is left-to-right and must never render vertically
    assert LANGUAGE_ORIENTATION_PRESETS['BEN'] == 'h'

def test_contains_bengali():
    assert text_render.is_bengali_char('ক')
    assert text_render.is_bengali_char('ৎ')          # U+09CE, missing from Arial-Unicode
    assert text_render.is_bengali_char('১')          # Bengali digit
    assert not text_render.is_bengali_char('a')
    assert not text_render.is_bengali_char('')

    assert text_render.contains_bengali(BENGALI)
    assert text_render.contains_bengali('hello বাংলা 123')
    assert not text_render.contains_bengali('hello world 123')
    # Arabic must never be mistaken for Bengali (keeps the RTL path in charge)
    assert not text_render.contains_bengali(ARABIC)

def test_bengali_wraps_at_spaces_only():
    text_render.set_font('')
    lines, widths = text_render.calc_horizontal(48, BENGALI, 260, 400, language='BEN')

    # Lines break at spaces only and stay in left-to-right reading order
    assert len(lines) > 1
    assert ' '.join(lines).split() == BENGALI.split()
    assert lines[0].startswith('ফ্রি')
    # Widths are measured with khatt, so they match what gets drawn
    assert widths == [text_render.get_shaped_string_width(48, line) for line in lines]

def test_bengali_never_splits_a_word_into_characters():
    # A single word with no spaces must survive untouched: the generic path would
    # fall back to list(word) and tear apart the conjuncts.
    text_render.set_font('')
    word = 'যুক্তাক্ষর' * 8
    lines, _ = text_render.calc_horizontal(48, word, 120, 600, language='BEN')
    assert lines == [word]

def test_bengali_shaped_width_is_smaller_than_per_char_sum():
    text_render.set_font('')
    shaped = text_render.get_shaped_string_width(48, BENGALI)
    per_char = text_render.get_string_width(48, BENGALI)
    assert shaped > 0
    # khatt merges conjuncts and reuses marks, so the shaped run is narrower
    # than the naive sum of per-codepoint advances
    assert shaped < per_char

def test_bengali_font_chain_leads_with_notosansbengali():
    # Arial-Unicode (the default primary font) covers the Bengali codepoints but has no
    # GSUB conjunct lookups: HarfBuzz cannot form যুক্তাক্ষর with it. NotoSansBengali can,
    # so Bengali must measure and draw with it leading the chain -- while every other
    # language keeps Arial first, leaving CJK/Arabic/English rendering untouched.
    text_render.set_font('')
    assert text_render.FONT_PATHS[0].endswith('Arial-Unicode-Regular.ttf')
    assert text_render.font_paths_for(BENGALI)[0] == text_render.BENGALI_FONT_PATH
    assert text_render.BENGALI_FONT_PATH.endswith('NotoSansBengali-Regular.ttf')
    # the rest of the chain is preserved as fallbacks
    assert text_render.font_paths_for(BENGALI)[1:] == \
        [p for p in text_render.FONT_PATHS if p != text_render.BENGALI_FONT_PATH]
    # non-Bengali text is completely unaffected
    assert text_render.font_paths_for('hello world') == text_render.FONT_PATHS
    assert text_render.font_paths_for(ARABIC) == text_render.FONT_PATHS
    assert text_render.font_paths_for('') == text_render.FONT_PATHS

def test_calc_horizontal_routes_bengali_to_the_ben_branch():
    text_render.set_font('')
    lines, widths = text_render.calc_horizontal(48, BENGALI, 400, 400, language='BEN')
    assert lines == text_render.calc_horizontal_ben(48, BENGALI, 400, 400)[0]
    # ...and the generic path is still used for other languages
    en_lines, _ = text_render.calc_horizontal(48, 'normal english sentences can be hyphenated', 400, 400, language='en_US')
    assert en_lines != lines

def test_put_text_horizontal_bengali_renders():
    text_render.set_font('')
    for alignment in ('left', 'center', 'right'):
        box = text_render.put_text_horizontal(
            48, BENGALI, 400, 300, alignment, False,
            (255, 255, 255), (0, 0, 0), 'BEN', False, 0,
        )
        assert box is not None, alignment
        assert box.size > 0, alignment
        assert box.shape[0] > 0 and box.shape[1] > 0, alignment

    # No stroke (bg is None) must work too
    box = text_render.put_text_horizontal(
        48, BENGALI, 400, 300, 'center', False,
        (255, 255, 255), None, 'BEN', False, 0,
    )
    assert box is not None and box.size > 0

    # Empty text keeps the existing behaviour of the other renderers
    assert text_render.put_text_horizontal(
        48, '', 400, 300, 'center', False,
        (255, 255, 255), (0, 0, 0), 'BEN', False, 0,
    ) is None

@pytest.mark.asyncio
async def test_default_renderer_bengali():
    width, height = 600, 600
    img = np.zeros((height, width, 3))
    region = TextBlock([[[10, 10], [500, 10], [10, 300], [500, 300]]], texts=['a'], translation=BENGALI)
    region.target_lang = 'BEN'
    region.set_font_colors([255, 255, 255], [0, 0, 0])
    region.font_size = 48

    # BEN is registered as horizontal, so the region must not go vertical
    assert region.horizontal
    assert not region.vertical
    assert region.direction == 'h'

    blank = img.copy()
    img_rendered = await dispatch_rendering(img, [region], hyphenate=False)
    assert (img_rendered != blank).any()
    save_result('default_bengali.png', img_rendered, [region])

def test_bengali_translation_is_kept_in_logical_order():
    # Shaping happens in the renderer, so the translation keeps its logical order
    region = TextBlock([[[10, 10], [200, 10], [10, 400], [200, 400]]], texts=['a'], translation=BENGALI)
    region.target_lang = 'BEN'
    assert region.get_translation_for_rendering() == BENGALI
