"""Render both heading structures and check portability to standard Reveal.js."""
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class Structure(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.slides = {}
        self.headings = []
        self.toc_links = []
        self.in_toc = False
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'section' and 'slide' in attrs.get('class', '').split():
            self.slides[attrs.get('id')] = attrs
        if tag in ('h1', 'h2', 'h3', 'h4', 'h5', 'h6'):
            self.headings.append((tag, attrs))
        if tag == 'nav' and attrs.get('role') == 'doc-toc':
            self.in_toc = True
        if self.in_toc and tag == 'a':
            self.toc_links.append(attrs.get('href'))

    def handle_endtag(self, tag):
        if tag == 'nav':
            self.in_toc = False


@unittest.skipUnless(shutil.which('quarto'), 'Quarto is required')
class SlideLevelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix='uv-slide-levels-')
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        theme = Path(__file__).resolve().parents[1] / '_extensions' / 'theme-uv'
        shutil.copytree(theme, cls.root / '_extensions' / 'theme-uv')
        (cls.root / '_quarto.yml').write_text('project:\n  type: default\n')
        (cls.root / 'parts').mkdir()
        cls.html, cls.mapping, cls.source = {}, {}, {}
        for level in (2, 3):
            marks = '#' * level
            (cls.root / 'parts' / f'_included{level}.qmd').write_text(
                f'{marks} Included {{#included}}\n\nIncluded content.\n')
            source = f'''---
title: Slide levels
{'slide-level: 3' if level == 3 else ''}
number-sections: true
number-depth: {level - 1}
format:
  theme-uv-revealjs:
    mode: draft
    exercise-list: true
    center: false
    toc: true
---

# Section {{#section section-time="20"}}

{'## Subsection {#subsection section-time="5"}' if level == 3 else ''}

{marks} Centred {{#centred .center}}

Content.

{marks}# A detail

Inside this slide.

{{{{< include parts/_included{level}.qmd >}}}}

{'## Another subsection {#another-subsection}' if level == 3 else ''}

{marks} Practice {{#practice .scrollable}}

::: {{#exr-check name="Check the structure"}}
Prove a property.
:::

# Next section {{#next}}

{'## New subsection {#new-subsection}' if level == 3 else ''}

{marks} Next slide {{#next-slide}}

Content.

# Supplement {{#supplement .unnumbered}}

{marks} Reading {{#reading}}

Further reading.
'''
            cls.source[level] = source
            (cls.root / f'level{level}.qmd').write_text(source)
            cls.html[level] = cls.render(f'level{level}.qmd', f'level{level}.html')
            cls.mapping[level] = json.loads((cls.root / 'map.json').read_text())
        cls.html['clean'] = cls.render('level3.qmd', 'clean.html', '-M', 'mode:clean')
        cls.html['deep-toc'] = cls.render('level3.qmd', 'deep-toc.html',
                                         '-M', 'toc-depth:2')
        legacy = cls.source[2].replace('number-sections: true\nnumber-depth: 1\n', '')
        legacy = legacy.replace('# Section {', '# 1. Section {')
        (cls.root / 'legacy.qmd').write_text(legacy)
        cls.html['legacy'] = cls.render('legacy.qmd', 'legacy.html')
        standard = source.replace('theme-uv-revealjs:', 'revealjs:')
        standard = standard.replace('slide-level: 3\n', 'slide-level: 3\ntoc-depth: 1\n')
        (cls.root / 'standard.qmd').write_text(standard)
        cls.html['standard'] = cls.render('standard.qmd', 'standard.html')

    @classmethod
    def render(cls, source, output, *args):
        result = subprocess.run(
            ['quarto', 'render', source, '--output', output, *args], cwd=cls.root,
            env=dict(os.environ, XDG_CACHE_HOME=str(cls.root / 'cache'),
                     UV_TEACHING_MAP=str(cls.root / 'map.json')),
            capture_output=True, text=True, timeout=60)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)
        return (cls.root / output).read_text()

    def test_default_still_uses_level_two(self):
        self.assertIn('<meta name="uv-slide-level" content="2">', self.html[2])
        self.assertIn('level2', Structure(self.html[2]).slides['centred']['class'])

    def test_global_option_overrides_extension_default(self):
        self.assertIn('<meta name="uv-slide-level" content="3">', self.html[3])
        structure = Structure(self.html[3])
        self.assertIn('level3', structure.slides['centred']['class'])
        self.assertIn('uv-section-heading', structure.slides['subsection']['class'])
        self.assertIn('data-section-time="5"', self.html[3])
        self.assertTrue(any(tag == 'h4' and 'uv-slide-subheading' in attrs.get('class', '')
                            for tag, attrs in structure.headings))

    def test_contents_default_to_first_level_and_allow_override(self):
        for level in (2, 3):
            with self.subTest(level=level):
                self.assertEqual(Structure(self.html[level]).toc_links,
                                 ['#/section', '#/next', '#/supplement',
                                  '#/exercise-list-section'])
        deeper = Structure(self.html['deep-toc']).toc_links
        self.assertIn('#/subsection', deeper)
        self.assertIn('#/another-subsection', deeper)
        self.assertNotIn('#/centred', deeper)

    def test_all_levels_above_slides_have_numbered_title_screens(self):
        for level in (2, 3):
            with self.subTest(level=level):
                slides = Structure(self.html[level]).slides
                expected = {'section': '1', 'next': '2'}
                if level == 3:
                    expected.update({'subsection': '1.1', 'another-subsection': '1.2',
                                     'new-subsection': '2.1'})
                for identifier, number in expected.items():
                    self.assertIn('title-slide', slides[identifier]['class'])
                    self.assertIn('center', slides[identifier]['class'])
                    self.assertEqual(slides[identifier]['data-number'], number)
                for identifier in ('centred', 'included', 'practice', 'next-slide',
                                   'reading', 'supplement', 'exercise-list-section',
                                   'exercise-list'):
                    self.assertNotIn('data-number', slides[identifier])
                for identifier in ('centred', 'included', 'practice', 'next-slide'):
                    self.assertNotIn('title-slide', slides[identifier]['class'])

    def test_legacy_manual_numbers_remain_unchanged(self):
        self.assertIn('<h1>1. Section</h1>', self.html['legacy'])
        self.assertFalse(any('data-number' in attrs
                             for attrs in Structure(self.html['legacy']).slides.values()))

    def test_includes_source_links_and_exercise_index_follow_level(self):
        for level in (2, 3):
            with self.subTest(level=level):
                structure = Structure(self.html[level])
                self.assertIn(f'level{level}', structure.slides['included']['class'])
                self.assertIn('uv-slide-heading', structure.slides['exercise-list']['class'])
                self.assertIn(f'level{level}', structure.slides['exercise-list']['class'])
                self.assertIn(f'parts/_included{level}.qmd:1:1',
                              structure.slides['included']['data-uv-source-href'])
                self.assertEqual(self.mapping[level]['slide_level'], level)
                self.assertTrue(any(entry['id'] == 'included'
                                    for entry in self.mapping[level]['slides'].values()))

    def test_standard_reveal_preserves_authored_slide_boundaries(self):
        standard = Structure(self.html['standard']).slides
        themed = Structure(self.html[3]).slides
        self.assertEqual(Structure(self.html['standard']).toc_links,
                         Structure(self.html[3]).toc_links[:-1])
        for identifier in ('section', 'subsection', 'centred', 'included', 'practice'):
            self.assertIn(identifier, standard)
            self.assertIn(identifier, themed)
            for level in ('level1', 'level2', 'level3'):
                self.assertEqual(level in standard[identifier]['class'],
                                 level in themed[identifier]['class'])
            self.assertEqual(standard[identifier].get('data-number'),
                             themed[identifier].get('data-number'))

    def test_student_mode_retains_level_but_removes_source_details(self):
        self.assertIn('<meta name="uv-slide-level" content="3">', self.html['clean'])
        self.assertNotIn('vscode://', self.html['clean'])
        self.assertNotIn('data-section-time=', self.html['clean'])


if __name__ == '__main__':
    unittest.main()
