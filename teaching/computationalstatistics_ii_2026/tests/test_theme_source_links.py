"""Render isolated decks to check presentation modes, theme options and source links.

Run with: python3 -m unittest discover -s tests
Requires Quarto; uses only Python's standard library.
"""
import os
from html.parser import HTMLParser
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from urllib.parse import quote


class Elements(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.sources = []
        self.controls = []
        self.slides = []
        self.title_classes = []
        self.images = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'section' and attrs.get('id') == 'title-slide':
            self.title_classes = attrs.get('class', '').split()
        if tag == 'img':
            self.images.append(attrs)
        if tag == 'section' and 'slide' in attrs.get('class', '').split():
            self.slides.append((attrs.get('id'), attrs.get('class')))
        if 'data-uv-source-href' in attrs:
            self.sources.append((attrs.get('id'), attrs['data-uv-source-href']))
        if tag == 'a' and 'uv-source-link' in attrs.get('class', '').split():
            self.controls.append(attrs)


@unittest.skipUnless(shutil.which('quarto'), 'Quarto is required')
class SourceLinksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix='uv-source-links-test-')
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        theme = Path(__file__).resolve().parents[1] / '_extensions' / 'theme-uv'
        shutil.copytree(theme, cls.root / '_extensions' / 'theme-uv')
        (cls.root / '_quarto.yml').write_text('project:\n  type: default\n')
        (cls.root / 'computer_code').mkdir()
        (cls.root / 'computer_code' / '_included.qmd').write_text(
            '## Included\n\nContent.\n\n::: {.notes}\nPrivate included cue.\n:::\n\n'
            '{{< include computer_code/_nested.qmd >}}\n')
        (cls.root / 'computer_code' / '_nested.qmd').write_text(
            '## Nested\n\nContent.\n')
        (cls.root / 'images').mkdir()
        svg = '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40"><rect width="40" height="40" fill="blue"/></svg>'
        for name in ('logo', 'wordmark'):
            (cls.root / 'images' / f'{name}.svg').write_text(svg)
        cls.source = '''---
title: Source links
subtitle: Shared subtitle
author: Test Author
date: 2026-11-25
date-format: YYYY-MM-DD
lang: en-GB
format:
  theme-uv-revealjs:
    mode: draft
    course: Scoped course
    title-layout: lecture
    exercise-list: true
    title-logo: images/logo.svg
    title-wordmark: images/wordmark.svg
    title-logo-alt: Scoped logo
    title-wordmark-alt: Scoped wordmark
    slide-level: 2
    toc: true
---

# Section {section-time="15"}

## First **slide**

::: {.notes}
Private speaker cue with $x^2$.

::: {.box title="Private box"}
Private nested cue.
:::
:::

::: {.fragment data-notes="Private attribute cue"}
[Visible fragment]{.fragment data-notes="Private span cue"}.
:::

```markdown
## Repeated
---
{{{< include missing.qmd >}}}
```

<!--
## Repeated
-->

## Repeated

First occurrence.

---

## Repeated

Second occurrence.

{{< include "computer_code/_included.qmd" >}}

---

Untitled slide.

Setext heading
--------------

::: {#exr-test name="Check"}
Demonstrate a property.
:::

---
'''
        cls.input = cls.root / 'slides ü #1.qmd'
        # CRLF must not shift source line numbers.
        cls.input.write_bytes(cls.source.replace('\n', '\r\n').encode())
        cls.draft = cls.render(cls.input.name, 'draft.html')
        cls.teaching = cls.render(cls.input.name, 'teaching.html', '-M', 'mode:teaching')
        cls.clean = cls.render(cls.input.name, 'clean.html', '-M', 'mode:clean')
        cls.annotated = cls.render(cls.input.name, 'annotated.html', '-M', 'mode:annotated')
        default = cls.source.replace('    mode: draft\n', '')
        (cls.root / 'default.qmd').write_text(default)
        cls.default = cls.render('default.qmd', 'default.html')
        (cls.root / '_quarto.yml').write_text(
            'project:\n  type: default\nformat:\n  theme-uv-revealjs:\n'
            '    mode: draft\n    course: Project course\n    exercise-list: true\n')
        cls.project_draft = cls.render('default.qmd', 'project.html')
        (cls.root / 'scoped-clean.qmd').write_text(
            cls.source.replace('    mode: draft\n', '    mode: clean\n'))
        cls.scoped_clean = cls.render('scoped-clean.qmd', 'scoped-clean.html')
        (cls.root / 'scoped-teaching.qmd').write_text(
            cls.source.replace('    mode: draft\n', '    mode: teaching\n'))
        cls.scoped_teaching = cls.render('scoped-teaching.qmd', 'scoped-teaching.html')
        (cls.root / 'talk.qmd').write_text(
            default.replace('    title-layout: lecture\n',
                            '    title-layout: talk\n    venue: Scoped venue\n'))
        cls.talk = cls.render('talk.qmd', 'talk.html')
        (cls.root / 'no-exercises.qmd').write_text(
            default.replace('    exercise-list: true\n', '    exercise-list: false\n'))
        cls.no_exercises = cls.render('no-exercises.qmd', 'no-exercises.html')
        prefix, options = cls.source.split('format:\n', 1)
        _, body = options.split('\n---\n', 1)
        (cls.root / 'switched.qmd').write_text(
            prefix + 'format:\n  revealjs:\n    slide-level: 2\n---\n' + body)
        cls.switched = cls.render('switched.qmd', 'switched.html', '--to', 'revealjs')
        (cls.root / 'multi.qmd').write_text(cls.source.replace(
            '    toc: true\n', '    toc: true\n  revealjs:\n    slide-level: 2\n'))
        cls.inactive = cls.render('multi.qmd', 'inactive.html', '--to', 'revealjs')
        (cls.root / '_quarto.yml').write_text(
            'project:\n  type: default\nformat:\n  theme-uv-revealjs:\n    mode: teaching\n')
        cls.project_teaching = cls.render('default.qmd', 'project-teaching.html')

    @classmethod
    def run_quarto(cls, *args):
        env = dict(os.environ, XDG_CACHE_HOME=str(cls.root / 'cache'))
        return subprocess.run(['quarto', 'render', *args], cwd=cls.root, env=env,
                              capture_output=True, text=True, timeout=60)

    @classmethod
    def render(cls, source, output, *args):
        result = cls.run_quarto(source, '--output', output, *args)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)
        return (cls.root / output).read_text()

    def href(self, file, line):
        return f'vscode://file{quote(str(self.root / file), safe="/:")}:{line}:1'

    def test_slide_lines_and_includes(self):
        lines = self.source.splitlines()
        line = lambda text: lines.index(text) + 1
        repeated = [i + 1 for i, text in enumerate(lines) if text == '## Repeated']
        expected = [
            ('section', self.href(self.input.name, line('# Section {section-time="15"}'))),
            ('first-slide', self.href(self.input.name, line('## First **slide**'))),
            ('repeated', self.href(self.input.name, repeated[-2])),
            ('repeated-1', self.href(self.input.name, repeated[-1])),
            ('included', self.href('computer_code/_included.qmd', 1)),
            ('nested', self.href('computer_code/_nested.qmd', 1)),
            (None, self.href(self.input.name, line('Untitled slide.') - 2)),
            ('setext-heading', self.href(self.input.name, line('Setext heading'))),
            (None, self.href(self.input.name, len(lines))),
        ]
        # The appended exercise index has no literal source heading.
        self.assertEqual(Elements(self.draft).sources, expected)
        controls = Elements(self.draft).controls
        self.assertEqual(len(controls), 1)
        self.assertEqual(controls[0]['href'], self.href(self.input.name, 1))

    def test_teaching_clean_and_default_omit_source_information(self):
        for html in (self.teaching, self.scoped_teaching, self.project_teaching,
                     self.clean, self.annotated, self.default, self.scoped_clean):
            with self.subTest(mode=html[:80]):
                self.assertEqual(Elements(html).sources, [])
                self.assertEqual(Elements(html).controls, [])
                self.assertNotIn('vscode://file', html)
                self.assertNotIn(str(self.root), html)
                self.assertNotIn('const fallback = link.getAttribute', html)

    def test_clean_omits_private_notes_and_timing(self):
        for html in (self.clean, self.annotated, self.default, self.scoped_clean):
            with self.subTest(mode=html[:80]):
                for private in ('Private speaker cue', 'Private nested cue', 'Private included cue',
                                'Private attribute cue', 'Private span cue', 'data-notes=',
                                '<aside class="notes">', 'data-section-time=', 'uv-section-timer'):
                    self.assertNotIn(private, html)
                self.assertIn('Visible fragment', html)

    def test_presenter_modes_preserve_private_notes_and_timing(self):
        for html in (self.draft, self.project_draft, self.teaching, self.scoped_teaching, self.project_teaching):
            with self.subTest(mode=html[:80]):
                for private in ('Private speaker cue', 'Private nested cue', 'Private included cue',
                                'Private attribute cue', 'Private span cue', '<aside class="notes">',
                                'data-section-time="15"', 'uv-section-timer'):
                    self.assertIn(private, html)

    def test_mode_is_passed_to_reveal_before_initialisation(self):
        for mode, html in (('draft', self.draft), ('teaching', self.teaching),
                           ('clean', self.clean), ('annotated', self.annotated), ('teaching', self.scoped_teaching),
                           ('teaching', self.project_teaching)):
            with self.subTest(mode=mode):
                self.assertIn(f'<meta name="uv-presentation-mode" content="{mode}">', html)
                self.assertLess(html.index('presentation-mode.js'), html.index('Reveal.initialize({'))

    def test_project_mode(self):
        self.assertEqual(len(Elements(self.project_draft).controls), 1)
        self.assertIn('class="uv-course">Scoped course</p>', self.project_draft)

    def test_scoped_title_page_options(self):
        self.assertIn('class="uv-course">Scoped course</p>', self.draft)
        self.assertIn('class="uv-subtitle">Shared subtitle</p>', self.draft)
        elements = Elements(self.draft)
        self.assertIn('uv-title-slide', elements.title_classes)
        self.assertNotIn('uv-talk-title-slide', elements.title_classes)
        images = {image.get('alt'): image for image in elements.images}
        self.assertEqual(images['Scoped logo']['src'], 'images/logo.svg')
        self.assertEqual(images['Scoped wordmark']['src'], 'images/wordmark.svg')

    def test_scoped_talk_options(self):
        self.assertIn('uv-talk-title-slide', self.talk)
        self.assertIn('class="uv-talk-venue">Scoped venue</p>', self.talk)
        self.assertIn('class="uv-talk-date">2026-11-25</p>', self.talk)
        self.assertIn('alt="Scoped logo"', self.talk)
        self.assertIn('alt="Scoped wordmark"', self.talk)
        self.assertIn('Test Author', self.talk)

    def test_scoped_exercise_list_and_document_override(self):
        self.assertIn('class="exercise-index', self.project_draft)
        self.assertNotIn('class="exercise-index', self.no_exercises)

    def test_switching_formats_removes_uv_behaviour(self):
        for html in (self.switched, self.inactive):
            with self.subTest(switched=html == self.switched):
                self.assertNotIn('uv-title-slide', html)
                self.assertNotIn('class="exercise-index', html)
                self.assertNotIn('vscode://file', html)
                self.assertNotIn('Scoped course', html)
                self.assertNotIn('Scoped logo', html)
                self.assertIn('Source links', html)
                self.assertIn('Test Author', html)

    def test_modes_preserve_slide_boundaries(self):
        for html in (self.draft, self.teaching, self.annotated):
            self.assertEqual(Elements(html).slides, Elements(self.clean).slides)

    def test_invalid_mode_stops_rendering(self):
        result = self.run_quarto(self.input.name, '--output', 'invalid.html', '-M', 'mode:invalid')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('mode: choose draft, teaching, clean or annotated.', result.stdout + result.stderr)

    def test_removed_production_mode_stops_rendering(self):
        result = self.run_quarto(self.input.name, '--output', 'removed-mode.html', '-M', 'mode:production')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('production has been removed; choose clean or annotated.', result.stdout + result.stderr)

    def test_invalid_layout_stops_rendering(self):
        result = self.run_quarto(self.input.name, '--output', 'invalid-layout.html',
                                 '-M', 'title-layout:invalid')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('title-layout: choose lecture or talk.', result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
