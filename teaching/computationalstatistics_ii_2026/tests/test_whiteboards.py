"""Durability and Quarto integration for whiteboards; all edits use temporary decks."""
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
import zlib
import xml.etree.ElementTree as ET

THEME = Path(__file__).resolve().parents[1] / '_extensions' / 'theme-uv'
spec = importlib.util.spec_from_file_location('uv_teach', THEME / 'teach.py')
teach = importlib.util.module_from_spec(spec)
spec.loader.exec_module(teach)


def png(width=800, height=450):
    def chunk(kind, content):
        return struct.pack('>I', len(content)) + kind + content + struct.pack('>I', zlib.crc32(kind + content))
    raw = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
    raw += chunk(b'IDAT', zlib.compress((b'\x00' + b'\xff\xff\xff' * width) * height)) + chunk(b'IEND', b'')
    return 'data:image/png;base64,' + base64.b64encode(raw).decode()


class DrawingToolsTest(unittest.TestCase):
    def test_old_ink_and_new_tools_render_without_editor_controls(self):
        strokes = [{'colour': '#c62828', 'width': 3, 'points': [[20, 30], [200, 150]]}]
        strokes += [dict(strokes[0], type=kind) for kind in ('highlighter', 'line', 'arrow', 'rectangle', 'ellipse')]
        clean = teach.clean_strokes(strokes, 800, 450)
        self.assertNotIn('type', clean[0])
        self.assertEqual([s.get('type', 'pen') for s in clean], list(teach.INK_TYPES))
        root = ET.fromstring(teach.drawing_svg(800, 450, clean, 'grid'))
        ns = {'s': 'http://www.w3.org/2000/svg'}
        self.assertEqual(root.find('s:polyline[@opacity]', ns).get('opacity'), '0.3')
        self.assertIsNotNone(root.find('s:g/s:line', ns))  # Arrow shaft and head.
        self.assertIsNotNone(root.find('s:g/s:polyline', ns))
        self.assertIsNotNone(root.find('s:rect[@stroke]', ns))
        self.assertIsNotNone(root.find('s:ellipse', ns))
        self.assertEqual(root.find('.//s:pattern/s:path', ns).get('d'), 'M40 0H0V40')
        self.assertNotIn('selection', ET.tostring(root).decode())
        self.assertNotIn('laser', ET.tostring(root).decode())

    def test_unknown_tools_and_malformed_shapes_are_rejected(self):
        valid = {'colour': '#c62828', 'width': 3, 'points': [[20, 30], [200, 150]]}
        for invalid in (dict(valid, type='laser'), dict(valid, type='<script>'),
                        dict(valid, type='rectangle', points=[[20, 30]]),
                        dict(valid, type='arrow', points=[[20, 30], [40, 50], [60, 70]]),
                        dict(valid, points=[[float('nan'), 30]]), None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                teach.clean_strokes([invalid], 800, 450)


@unittest.skipUnless(shutil.which('quarto'), 'Quarto is required')
class WhiteboardsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='uv-boards-test-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        shutil.copytree(THEME, self.root / '_extensions' / 'theme-uv')
        (self.root / '_quarto.yml').write_text('project:\n  type: default\n')
        (self.root / 'parts').mkdir()
        self.include = self.root / 'parts' / '_extra.qmd'
        self.include.write_text('## Repeated\n\nIncluded content.\n')
        self.input = self.root / 'slides.qmd'
        self.input.write_bytes(b'''---\r
title: Test deck\r
lang: es-CL\r
format:\r
  theme-uv-revealjs:\r
    slide-level: 2\r
---\r
\r
## Repeated {.scrollable}\r
\r
First content.\r
\r
::: {.notes}\r
PRIVATE cue\r
:::\r
\r
{{< include parts/_extra.qmd >}}\r
\r
---\r
\r
Untitled content.\r
\r
Setext\r
------\r
\r
Last content.\r
''')
        self.mapping_path = self.root / 'map.json'
        self.teaching = self.render('teaching')
        self.mapping = json.loads(self.mapping_path.read_text())
        self.store = teach.Store(self.mapping)

    def render(self, mode):
        env = dict(os.environ, XDG_CACHE_HOME=str(self.root / 'cache'))
        if mode in ('draft', 'teaching'):
            env['UV_TEACHING_MAP'] = str(self.mapping_path)
        command = ['quarto', 'render', 'slides.qmd', '-M', 'mode:' + mode, '--output', mode + '.html']
        result = subprocess.run(command, cwd=self.root, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return (self.root / (mode + '.html')).read_text()

    def payload(self, key='source-1', kind='blank'):
        return {'kind': kind, 'key': key, 'title': 'Anotación <test>', 'width': 800, 'height': 450,
                'background': png() if kind == 'annotation' else None,
                'strokes': [{'colour': '#c62828', 'width': 3, 'points': [[10, 20], [100, 200]]}]}

    def test_ids_preserve_attributes_crlf_includes_and_boundaries(self):
        first = self.store.ensure_id('source-1')
        self.assertIn(('{#' + first['id'] + ' .scrollable}').encode(), self.input.read_bytes())
        self.assertNotIn(b'\n', self.input.read_bytes().replace(b'\r\n', b''))
        self.assertEqual(first, self.store.ensure_id('source-1'))
        included = self.store.ensure_id('source-2')
        self.assertIn('{#' + included['id'] + '}', self.include.read_text())
        rule = self.store.ensure_id('source-3')
        self.assertIn('## {#' + rule['id'] + ' .unnumbered .unlisted}', self.input.read_text())
        setext = self.store.ensure_id('source-4')
        self.assertIn('Setext {#' + setext['id'] + '}\n------', self.input.read_text())
        self.assertEqual(len(list((self.store.folder / '.source-backups').glob('*.qmd'))), 4)
        original_versions = {k: v['version'] for k, v in self.mapping['slides'].items()}
        self.render('teaching')
        fresh = json.loads(self.mapping_path.read_text())
        self.assertEqual(original_versions, {k:v['version'] for k,v in fresh['slides'].items()})

    def test_external_source_change_is_not_overwritten(self):
        self.input.write_text(self.input.read_text() + '\nAn external edit.\n')
        before = self.input.read_bytes()
        with self.assertRaises(teach.Conflict):
            self.store.ensure_id('source-1')
        self.assertEqual(before, self.input.read_bytes())
        self.assertFalse((self.store.folder / 'index.json').exists())

    def test_save_reopen_revisions_conflicts_and_reassign(self):
        result = self.store.save(self.payload(kind='annotation'))
        board = result['board']
        self.assertEqual(board['revision'], 1)
        loaded = self.store.load(board['id'])
        self.assertEqual(loaded['background'], png())
        loaded['strokes'].append({'colour': '#000000', 'width': 2, 'points': [[5, 8]]})
        result = self.store.save(loaded)
        self.assertEqual(result['board']['revision'], 2)
        self.assertTrue((self.store.folder / board['id'] / '1' / 'preview.svg').exists())
        with self.assertRaises(teach.Conflict):
            self.store.save(loaded)
        result = self.store.reassign(board['id'], 'source-2', 2)
        moved = self.store.load(board['id'])
        self.assertEqual(moved['revision'], 3)
        self.assertEqual(moved['parent'], self.mapping['slides']['source-2']['id'])
        self.assertEqual(len(moved['strokes']), 2)
        self.assertEqual(moved['background'], png())

    def test_annotated_is_static_private_data_free_and_tracks_versions(self):
        saved = self.store.save(self.payload())['board']
        html = self.render('annotated')
        self.assertNotIn('PRIVATE cue', html)
        self.assertNotIn('data-uv-slide-key', html)
        self.assertNotIn(str(self.root), html)
        self.assertNotIn('uv-whiteboards-session', html)
        data = json.loads(re.search(r'<script type="application/json" id="uv-whiteboards-data">(.*?)</script>', html).group(1))
        self.assertEqual(data['lang'], 'es-CL')
        self.assertEqual(data['boards'][0]['parent'], saved['parent'])
        self.assertTrue(data['boards'][0]['preview'].startswith('data:image/svg+xml;base64,'))
        self.assertIn('data-uv-slide-version="' + saved['source_version'] + '"', html)
        self.assertNotIn('strokes', data['boards'][0])
        self.input.write_text(self.input.read_text().replace('First content.', 'Different explanation.'))
        changed = self.render('annotated')
        # Saved version remains attached, but the live slide advertises the new fingerprint.
        self.assertNotIn('data-uv-slide-version="' + saved['source_version'] + '"', changed)
        self.assertIn(saved['id'], changed)
        self.input.write_text(self.input.read_text().replace('{#' + saved['parent'] + ' .scrollable}', '{.scrollable}'))
        orphaned = self.render('annotated')
        self.assertNotIn(saved['id'], orphaned)
        self.assertEqual(self.store.load(saved['id'])['parent'], saved['parent'])

    def test_draft_and_clean_exclude_saved_previews_and_do_not_need_their_files(self):
        blank = self.store.save(self.payload())['board']
        note = self.store.save(self.payload(kind='annotation'))['board']
        # Editing and clean decks do not depend on saved drawing files.
        (self.store.revision_dir(note) / 'preview.svg').unlink()
        for mode in ('draft', 'clean'):
            with self.subTest(mode=mode):
                html = self.render(mode)
                data = json.loads(re.search(r'<script type="application/json" id="uv-whiteboards-data">(.*?)</script>', html).group(1))
                self.assertEqual(data['boards'], [])
                for private in (blank['id'], note['id'], 'uv-whiteboards-session'):
                    self.assertNotIn(private, html)
                self.assertIn(f'<meta name="uv-presentation-mode" content="{mode}">', html)
                if mode == 'clean':
                    self.assertNotIn('PRIVATE cue', html)
                    self.assertNotIn(str(self.root), html)
                else:
                    self.assertIn('PRIVATE cue', html)
                    self.assertIn('uv-source-link', html)

    def test_invalid_upload_does_not_commit_a_board(self):
        payload = self.payload()
        payload['strokes'][0]['points'][0] = [float('nan'), 3]
        with self.assertRaises(ValueError):
            self.store.save(payload)
        self.assertEqual(self.store.manifest()['boards'], [])
        with self.assertRaises(ValueError):
            self.store.ensure_id('../../other-file')
        with self.assertRaises(ValueError):
            self.store.load('../../other-file')

    def test_drawing_tools_and_paper_survive_reopening_and_publication(self):
        payload = self.payload()
        payload['paper'] = 'ruled'
        payload['strokes'] += [dict(payload['strokes'][0], type=kind) for kind in ('highlighter', 'arrow', 'rectangle', 'ellipse')]
        saved = self.store.save(payload)['board']
        loaded = self.store.load(saved['id'])
        self.assertEqual(loaded['paper'], 'ruled')
        self.assertEqual(len(loaded['strokes']), 5)
        self.assertEqual(loaded['strokes'][1]['type'], 'highlighter')
        loaded['paper'] = 'grid'
        revised = self.store.save(loaded)['board']
        self.assertEqual(self.store.load(saved['id'])['paper'], 'grid')
        preview = (self.store.revision_dir(revised) / 'preview.svg').read_text()
        self.assertIn('opacity="0.3"', preview)
        self.assertIn('M40 0H0V40', preview)
        published = self.render('annotated')
        data = json.loads(re.search(r'<script type="application/json" id="uv-whiteboards-data">(.*?)</script>', published).group(1))
        self.assertEqual(base64.b64decode(data['boards'][0]['preview'].split(',', 1)[1]).decode(), preview)
        self.assertNotIn('strokes', data['boards'][0])
        loaded['revision'] = revised['revision']
        loaded['paper'] = '<script>'
        with self.assertRaises(ValueError):
            self.store.save(loaded)
        self.assertEqual(self.store.load(saved['id'])['revision'], revised['revision'])

    def test_one_blank_board_per_slide_including_import_and_reassign(self):
        first = self.store.save(self.payload())['board']
        with self.assertRaises(teach.Conflict):
            self.store.save(self.payload())
        # Imported JSON is also saved as a new drawing through this entry point.
        imported = self.store.load(first['id'])
        imported.pop('id')
        imported['key'] = 'source-1'
        with self.assertRaises(teach.Conflict):
            self.store.save(imported)
        second = self.store.save(self.payload(key='source-2'))['board']
        with self.assertRaises(teach.Conflict):
            self.store.reassign(second['id'], 'source-1', second['revision'])
        self.assertNotEqual(self.store.load(second['id'])['parent'], first['parent'])
        # Existing blank boards remain editable; annotations are unrestricted.
        self.assertEqual(self.store.save(self.store.load(first['id']))['board']['revision'], 2)
        self.store.save(self.payload(kind='annotation'))
        self.store.save(self.payload(kind='annotation'))
        self.assertEqual(len(self.store.manifest()['boards']), 4)

    def test_delete_checks_revision_keeps_recovery_and_allows_replacement(self):
        board = self.store.save(self.payload())['board']
        loaded = self.store.load(board['id'])
        with self.assertRaises(teach.Conflict):
            self.store.delete(board['id'], 0)
        self.assertEqual(len(self.store.manifest()['boards']), 1)
        result = self.store.delete(board['id'], board['revision'])
        self.assertEqual(result['boards'], [])
        self.assertTrue((self.store.revision_dir(board) / 'drawing.json').exists())
        with self.assertRaises(ValueError):
            self.store.load(board['id'])
        with self.assertRaises(teach.Conflict):
            self.store.save(loaded)
        self.assertNotIn(board['id'], self.render('annotated'))
        replacement = self.store.save(self.payload())['board']
        self.assertNotEqual(replacement['id'], board['id'])


if __name__ == '__main__':
    unittest.main()
