#!/usr/bin/env python3
"""Local UV teaching session. Python standard library only; no server needed for student decks.

python3 _extensions/theme-uv/teach.py lectures/lecture_3.qmd
"""
import argparse
import base64
import hashlib
import html
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shutil
import struct
import subprocess
import tempfile
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit
import uuid
import webbrowser


class Conflict(ValueError):
    pass


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.uv-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data if isinstance(data, bytes) else data.encode('utf-8'))
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            os.chmod(temporary, path.stat().st_mode & 0o777)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def number(value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError('Invalid drawing coordinates or size.')
    return round(value, 3)


SHAPES = ('line', 'arrow', 'rectangle', 'ellipse')
INK_TYPES = ('pen', 'highlighter') + SHAPES
PAPERS = ('plain', 'ruled', 'grid')


def clean_strokes(strokes, width, height):
    if not isinstance(strokes, list) or len(strokes) > 50000:
        raise ValueError('Invalid drawing.')
    clean, points_total = [], 0
    for stroke in strokes:
        if not isinstance(stroke, dict) or stroke.get('type', 'pen') not in INK_TYPES:
            raise ValueError('Invalid drawing tool.')
        colour = stroke.get('colour', '')
        if not isinstance(colour, str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', colour):
            raise ValueError('Invalid ink colour.')
        points = stroke.get('points')
        if not isinstance(points, list) or not points:
            raise ValueError('Empty pen stroke.')
        if stroke.get('type') in SHAPES and len(points) != 2:
            raise ValueError('Shapes require two endpoints.')
        points_total += len(points)
        if points_total > 500000:
            raise ValueError('This board is too large; start another whiteboard.')
        if any(not isinstance(p, list) or len(p) != 2 for p in points):
            raise ValueError('Invalid pen stroke coordinates.')
        item = {'colour': colour, 'width': number(stroke.get('width'), 0.2, 80),
                'points': [[number(p[0], 0, width), number(p[1], 0, height)] for p in points]}
        if stroke.get('type', 'pen') != 'pen':
            item['type'] = stroke['type']
        clean.append(item)
    return clean


def drawing_svg(width, height, strokes, paper='plain', background=None):
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>']
    if paper in ('ruled', 'grid'):
        path = 'M40 0H0V40' if paper == 'grid' else 'M0 0H40'
        svg.append(f'<defs><pattern id="uv-board-paper" width="40" height="40" patternUnits="userSpaceOnUse">'
                   f'<path d="{path}" fill="none" stroke="#cdd9e9" stroke-width="1"/></pattern></defs>'
                   '<rect width="100%" height="100%" fill="url(#uv-board-paper)"/>')
    if background:
        svg.append(f'<image width="{width}" height="{height}" href="data:image/png;base64,{base64.b64encode(background).decode()}"/>')
    for stroke in strokes:
        points, kind = stroke['points'], stroke.get('type', 'pen')
        (x, y), (ex, ey) = points[0], points[-1]
        attrs = (f'fill="none" stroke="{stroke["colour"]}" stroke-width="{stroke["width"]}" '
                 'stroke-linecap="round" stroke-linejoin="round"')
        if kind == 'rectangle':
            svg.append(f'<rect {attrs} x="{min(x, ex)}" y="{min(y, ey)}" width="{abs(ex - x)}" height="{abs(ey - y)}"/>')
        elif kind == 'ellipse':
            svg.append(f'<ellipse {attrs} cx="{(x + ex) / 2}" cy="{(y + ey) / 2}" rx="{abs(ex - x) / 2}" ry="{abs(ey - y) / 2}"/>')
        elif kind == 'arrow':
            angle = math.atan2(ey - y, ex - x)
            length = min(math.hypot(ex - x, ey - y) * .45, max(14, stroke['width'] * 4))
            head = [(ex - length * math.cos(a), ey - length * math.sin(a)) for a in (angle - .45, angle + .45)]
            coordinates = ' '.join(f'{a},{b}' for a, b in (head[0], (ex, ey), head[1]))
            svg.append(f'<g {attrs}><line x1="{x}" y1="{y}" x2="{ex}" y2="{ey}"/>'
                       f'<polyline points="{coordinates}"/></g>')
        elif kind == 'line':
            svg.append(f'<line {attrs} x1="{x}" y1="{y}" x2="{ex}" y2="{ey}"/>')
        else:
            opacity = ' opacity="0.3"' if kind == 'highlighter' else ''
            if len(points) == 1:
                svg.append(f'<circle cx="{x}" cy="{y}" r="{stroke["width"] / 2}" fill="{stroke["colour"]}"{opacity}/>')
            else:
                coordinates = ' '.join(f'{a},{b}' for a, b in points)
                svg.append(f'<polyline {attrs} points="{coordinates}"{opacity}/>')
    return ''.join(svg) + '</svg>'


class Store:
    def __init__(self, source_map):
        self.mapping = source_map
        self.input = Path(source_map['input']).resolve()
        self.folder = self.input.with_name(self.input.stem + '_annotations')
        self.lock = threading.RLock()
        # Expected digests move forward only after our own source edits.
        self.sources = {entry['file']: entry['digest'] for entry in source_map['slides'].values()}

    def manifest(self):
        path = self.folder / 'index.json'
        if not path.exists():
            return {'schema': 1, 'boards': []}
        result = json.loads(path.read_text())
        if result.get('schema') != 1:
            raise ValueError('Unsupported annotation format.')
        return result

    def entry(self, key):
        if key not in self.mapping['slides']:
            raise ValueError('This generated slide has no editable source heading.')
        return self.mapping['slides'][key]

    def ensure_id(self, key):
        with self.lock:
            entry = self.entry(key)
            path = Path(entry['file'])
            # Never search by title: repeated headings and included files need exact positions.
            raw = path.read_bytes()
            digest = hashlib.sha1(raw).hexdigest()
            if digest != self.sources[str(path)]:
                raise Conflict('The source changed outside this session. Save/download your drawing, then restart teaching before creating another board.')
            if entry['id']:
                return {'id': entry['id'], 'version': entry['version']}
            lines = raw.decode('utf-8').splitlines(keepends=True)
            start, end = entry['line'] - 1, entry['last']
            old = ''.join(lines[start:end]).rstrip('\r\n')
            if old.replace('\r\n', '\n') != entry['heading']:
                raise Conflict('The slide heading moved. Restart teaching to refresh its source location.')
            identifier = 'slide-' + uuid.uuid4().hex[:16]
            newline = '\r\n' if '\r\n' in raw.decode('utf-8') else '\n'
            if entry['kind'] == 'HorizontalRule':
                # An empty explicit heading is a persistent, untitled slide boundary.
                replacement = [f"{'#' * self.mapping.get('slide_level', 2)} {{#{identifier} .unnumbered .unlisted}}{newline}"]
            else:
                text = lines[start].rstrip('\r\n')
                # ATX closing hashes precede the attribute list in Pandoc Markdown.
                text = re.sub(r'\s+#+\s*$', '', text)
                attrs = re.search(r'\{[^{}]*\}\s*$', text)
                if attrs:
                    text = text[:attrs.start()] + text[attrs.start():].replace('{', '{#' + identifier + ' ', 1)
                else:
                    text = text.rstrip() + ' {#' + identifier + '}'
                replacement = [text + newline] + lines[start + 1:end]
            lines[start:end] = replacement
            updated = ''.join(lines).encode('utf-8')
            # A recovery copy predates the first change in this session; never exported.
            backup = self.folder / '.source-backups' / (hashlib.sha1(str(path).encode()).hexdigest() + '-' + digest + '.qmd')
            if not backup.exists():
                atomic_write(backup, raw)
            if path.read_bytes() != raw:
                raise Conflict('The source changed while assigning its ID; no source edit was applied.')
            atomic_write(path, updated)
            self.sources[str(path)] = hashlib.sha1(updated).hexdigest()
            delta = len(replacement) - (end - start)
            for other in self.mapping['slides'].values():
                if other['file'] == str(path) and other['line'] > entry['line']:
                    other['line'] += delta
                    other['last'] += delta
            entry.update(id=identifier, heading=''.join(replacement).rstrip('\r\n').replace('\r\n', '\n'))
            return {'id': identifier, 'version': entry['version']}

    def revision_dir(self, board):
        if not re.fullmatch(r'board-[a-f0-9]{32}', board['id']) or type(board['revision']) is not int or board['revision'] < 1:
            raise ValueError('Invalid saved board reference.')
        return self.folder / board['id'] / str(board['revision'])

    def public(self, manifest=None):
        result = []
        for board in (manifest or self.manifest())['boards']:
            item = dict(board)
            item['preview'] = 'data:image/svg+xml;base64,' + base64.b64encode((self.revision_dir(board) / 'preview.svg').read_bytes()).decode()
            result.append(item)
        return result

    def load(self, identifier):
        with self.lock:
            board = next((b for b in self.manifest()['boards'] if b['id'] == identifier), None)
            if not board:
                raise ValueError('Saved whiteboard not found.')
            folder = self.revision_dir(board)
            result = json.loads((folder / 'drawing.json').read_text())
            result.update(board)
            result['background'] = ('data:image/png;base64,' + base64.b64encode((folder / 'background.png').read_bytes()).decode()) if board['kind'] == 'annotation' else None
            return result

    def save(self, payload):
        with self.lock:
            manifest = self.manifest()
            identifier = payload.get('id')
            old = next((b for b in manifest['boards'] if b['id'] == identifier), None)
            if identifier and not old:
                raise Conflict('This board was removed from the catalogue.')
            if old and payload.get('revision') != old['revision']:
                raise Conflict('A newer version was saved in another tab. Download this drawing before reloading.')
            kind = payload.get('kind')
            if kind not in ('annotation', 'blank'):
                raise ValueError('Invalid whiteboard type.')
            if old:
                parent, version = old['parent'], old['source_version']
                if kind != old['kind']:
                    raise ValueError('Cannot change the board type.')
            else:
                parent_info = self.ensure_id(payload.get('key'))
                parent, version = parent_info['id'], parent_info['version']
                if kind == 'blank' and any(b['kind'] == 'blank' and b['parent'] == parent for b in manifest['boards']):
                    raise Conflict('This slide already has a blank whiteboard. Reopen it to add more space.')
                if payload.get('parent') and payload['parent'] != parent:
                    raise Conflict('The original slide is missing or moved. Import an editable copy onto the intended slide.')
                # A recovered unsaved snapshot may predate the current source render.
                if re.fullmatch(r'[a-f0-9]{40}', str(payload.get('source_version', ''))):
                    version = payload['source_version']
            width = number(payload.get('width'), 100, 8192)
            height = number(payload.get('height'), 100, 1000000)
            title = payload.get('title', '')
            if not isinstance(title, str) or len(title) > 200:
                raise ValueError('Board title must be at most 200 characters.')
            background = None
            if kind == 'annotation':
                background = payload.get('background', '')
                if not isinstance(background, str) or not background.startswith('data:image/png;base64,'):
                    raise ValueError('The slide snapshot must be PNG.')
                background = base64.b64decode(background.split(',', 1)[1], validate=True)
                if len(background) > 24 * 1024 * 1024 or background[:8] != b'\x89PNG\r\n\x1a\n' or len(background) < 24:
                    raise ValueError('Invalid slide snapshot.')
                pw, ph = struct.unpack('>II', background[16:24])
                if (pw, ph) != (width, height):
                    raise ValueError('Snapshot dimensions do not match the drawing.')
            paper = payload.get('paper', 'plain') if kind == 'blank' else 'plain'
            if paper not in PAPERS:
                raise ValueError('Invalid paper background.')
            clean = clean_strokes(payload.get('strokes'), width, height)
            now = stamp()
            board = {'id': identifier or 'board-' + uuid.uuid4().hex, 'parent': parent, 'kind': kind,
                     'title': title.strip(), 'source_version': version, 'width': width, 'height': height,
                     'revision': old['revision'] + 1 if old else 1,
                     'created': old['created'] if old else now, 'updated': now}
            if kind == 'blank':
                board['paper'] = paper
            drawing = dict(board, schema=1, strokes=clean)
            folder = self.revision_dir(board)
            # Revisions are immutable. Only index.json is replaced once all files exist.
            atomic_write(folder / 'drawing.json', json_bytes(drawing))
            if background:
                atomic_write(folder / 'background.png', background)
            atomic_write(folder / 'preview.svg', drawing_svg(width, height, clean, paper, background))
            if old:
                manifest['boards'][manifest['boards'].index(old)] = board
            else:
                manifest['boards'].append(board)
            atomic_write(self.folder / 'index.json', json_bytes(manifest))
            return {'board': board, 'boards': self.public(manifest)}

    def reassign(self, identifier, key, revision):
        with self.lock:
            manifest = self.manifest()
            board = next((b for b in manifest['boards'] if b['id'] == identifier), None)
            if not board or board['revision'] != revision:
                raise Conflict('The saved board changed. Reopen the catalogue.')
            target = self.ensure_id(key)
            if board['kind'] == 'blank' and any(b['kind'] == 'blank' and b['parent'] == target['id'] and b['id'] != identifier for b in manifest['boards']):
                raise Conflict('The target slide already has a blank whiteboard.')
            # Keep the old version marker: its background still depicts the old slide.
            previous = self.revision_dir(board)
            board['parent'] = target['id']
            board['updated'] = stamp()
            board['revision'] += 1
            destination = self.revision_dir(board)
            drawing = json.loads((previous / 'drawing.json').read_text())
            drawing.update(board)
            atomic_write(destination / 'drawing.json', json_bytes(drawing))
            atomic_write(destination / 'preview.svg', (previous / 'preview.svg').read_bytes())
            if (previous / 'background.png').exists():
                atomic_write(destination / 'background.png', (previous / 'background.png').read_bytes())
            atomic_write(self.folder / 'index.json', json_bytes(manifest))
            return {'boards': self.public(manifest)}

    def delete(self, identifier, revision):
        with self.lock:
            manifest = self.manifest()
            board = next((b for b in manifest['boards'] if b['id'] == identifier), None)
            if not board or board['revision'] != revision:
                raise Conflict('The saved board changed. Reopen it before deleting.')
            # Remove it from published content; immutable revisions remain a local recovery copy.
            manifest['boards'].remove(board)
            atomic_write(self.folder / 'index.json', json_bytes(manifest))
            return {'boards': self.public(manifest)}


def make_handler(store, output, deck, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if args and str(args[1]) not in ('200', '304'):
                super().log_message(fmt, *args)

        def reply(self, status, content, mime='application/json'):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.end_headers()
            self.wfile.write(content)

        def valid_host(self):
            return self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'

        def authorised(self):
            origin = self.headers.get('Origin')
            return self.valid_host() and secrets.compare_digest(self.headers.get('X-UV-Token', ''), token) and (
                not origin or origin == f'http://127.0.0.1:{self.server.server_port}')

        def do_GET(self):
            if not self.valid_host():
                return self.reply(403, b'{}')
            path = unquote(urlsplit(self.path).path)
            if path.startswith('/_uv/api/'):
                if not self.authorised():
                    return self.reply(403, b'{}')
                try:
                    if path == '/_uv/api/boards':
                        result = {'boards': store.public()}
                    elif path.startswith('/_uv/api/board/'):
                        result = store.load(path.rsplit('/', 1)[1])
                    else:
                        return self.reply(404, b'{}')
                    return self.reply(200, json_bytes(result))
                except (ValueError, OSError) as error:
                    return self.reply(400, json_bytes({'error': str(error)}))
            relative = deck.relative_to(output) if path == '/' else Path(path.lstrip('/'))
            file = (output / relative).resolve()
            if not file.is_relative_to(output) or not file.is_file() or any(p.startswith('.') for p in relative.parts):
                return self.reply(404, b'Not found', 'text/plain')
            data = file.read_bytes()
            mime = mimetypes.guess_type(file.name)[0] or 'application/octet-stream'
            if file == deck:
                session = json.dumps({'token': token, 'deck': hashlib.sha256(str(store.input).encode()).hexdigest(),
                                      'boards': store.public(), 'capabilities': ['delete', 'single-blank', 'drawing-tools'],
                                      'identities': {key: entry['id'] for key, entry in store.mapping['slides'].items() if entry['id']}}).replace('<', '\\u003c')
                data = data.replace(b'</head>', (f'<script type="application/json" id="uv-whiteboards-session">{session}</script></head>').encode(), 1)
            self.reply(200, data, mime)

        def do_POST(self):
            if not self.authorised():
                return self.reply(403, b'{}')
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 48 * 1024 * 1024:
                    return self.reply(413, json_bytes({'error': 'Drawing exceeds the upload limit.'}))
                payload = json.loads(self.rfile.read(size))
                path = urlsplit(self.path).path
                if path == '/_uv/api/ensure-id':
                    result = store.ensure_id(payload.get('key'))
                elif path == '/_uv/api/save':
                    result = store.save(payload)
                elif path == '/_uv/api/reassign':
                    result = store.reassign(payload.get('id'), payload.get('key'), payload.get('revision'))
                elif path == '/_uv/api/delete':
                    result = store.delete(payload.get('id'), payload.get('revision'))
                else:
                    return self.reply(404, b'{}')
                self.reply(200, json_bytes(result))
            except Conflict as error:
                self.reply(409, json_bytes({'error': str(error)}))
            except (ValueError, KeyError, TypeError, OSError) as error:
                self.reply(400, json_bytes({'error': str(error)}))
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lecture', type=Path)
    parser.add_argument('--port', type=int, help='Override the stable per-lecture port (0 chooses a temporary port).')
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--mode', choices=['teaching', 'draft'], default='teaching')
    args = parser.parse_args()
    source = args.lecture.resolve()
    if not source.is_file() or source.suffix != '.qmd':
        parser.error('Choose an existing lecture .qmd file.')
    if not shutil.which('quarto'):
        parser.error('Quarto is required.')
    # One writer session per lecture, independent of tabs. The lock is outside the course.
    import fcntl
    lock_path = Path(tempfile.gettempdir()) / ('uv-teaching-' + hashlib.sha256(str(source).encode()).hexdigest() + '.lock')
    with lock_path.open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('This lecture already has an active teaching server.')
        with tempfile.TemporaryDirectory(prefix='uv-teaching-') as temporary:
            temporary = Path(temporary)
            output = temporary / 'site'
            mapping = temporary / 'source-map.json'
            env = dict(os.environ, UV_TEACHING_MAP=str(mapping))
            command = ['quarto', 'render', str(source), '--to', 'theme-uv-revealjs',
                       '-M', 'mode:' + args.mode, '--output-dir', str(output)]
            result = subprocess.run(command, env=env)
            if result.returncode:
                raise SystemExit(result.returncode)
            if not mapping.exists():
                parser.error('The lecture must use the current theme-uv whiteboard extension.')
            candidates = list(output.rglob(source.stem + '.html'))
            if len(candidates) != 1:
                parser.error('Could not locate the rendered teaching deck; remove a custom output-file setting.')
            deck = candidates[0]
            store = Store(json.loads(mapping.read_text()))
            port = args.port if args.port is not None else 40000 + int(hashlib.sha256(str(source).encode()).hexdigest()[:6], 16) % 20000
            server = ThreadingHTTPServer(('127.0.0.1', port), make_handler(store, output, deck, secrets.token_urlsafe(32)))
            url = f'http://127.0.0.1:{server.server_port}/' + deck.relative_to(output).as_posix()
            print(f'\nTeaching: {url}\nSaved boards: {store.folder}\nNo automatic reloads. Press Ctrl+C to finish.\n', flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()


if __name__ == '__main__':
    main()
