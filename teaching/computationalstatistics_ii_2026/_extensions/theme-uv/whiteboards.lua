-- Keep authoring data on the local server. Published decks contain only previews.
local sources = dofile(pandoc.path.join({pandoc.path.directory(PANDOC_SCRIPT_FILE), 'slide-sources.lua'}))
local function read(path)
  local f = io.open(path, 'rb')
  if not f then return nil end
  local result = f:read('*a'); f:close(); return result
end
local function json_script(id, value)
  local json = quarto.json.encode(value):gsub('<', '\\u003c'):gsub('>', '\\u003e'):gsub('&', '\\u0026')
  quarto.doc.include_text('in-header', '<script type="application/json" id="' .. id .. '">' .. json .. '</script>')
end

function Pandoc(doc)
  if not quarto.doc.is_format('revealjs') then return nil end
  local mode = doc.meta.mode == nil and 'clean' or pandoc.utils.stringify(doc.meta.mode)
  local author = mode == 'draft' or mode == 'teaching'
  if mode == 'clean' then
    json_script('uv-whiteboards-data', {lang = doc.meta.lang and pandoc.utils.stringify(doc.meta.lang) or 'en', boards = {}})
    return nil
  end
  local input = quarto.doc.input_file
  if not pandoc.path.is_absolute(input) then input = pandoc.path.join({pandoc.system.get_working_directory(), input}) end
  input = pandoc.path.normalize(input)
  local folder = input:gsub('%.[^./]+$', '') .. '_annotations'
  local manifest_text = mode ~= 'draft' and read(pandoc.path.join({folder, 'index.json'})) or nil
  local manifest = manifest_text and quarto.json.decode(manifest_text) or {schema = 1, boards = {}}
  assert(manifest.schema == 1, 'Whiteboards: unsupported annotation format.')
  local map_path = author and os.getenv('UV_TEACHING_MAP') or nil
  local public = {lang = doc.meta.lang and pandoc.utils.stringify(doc.meta.lang) or 'en', boards = {}}
  for _, board in ipairs(manifest.boards) do
    assert(board.id:match('^board%-%x+$'), 'Whiteboards: invalid board ID.')
    -- The immutable revision is the manifest's commit point; no half-written exports.
    local revision = board.revision
    assert(type(revision) == 'number' and revision >= 1 and revision % 1 == 0, 'Whiteboards: invalid revision.')
    local preview = read(pandoc.path.join({folder, board.id, tostring(revision), 'preview.svg'}))
    assert(preview, 'Whiteboards: missing saved preview for ' .. board.id)
    table.insert(public.boards, {id = board.id, parent = board.parent, kind = board.kind,
      title = board.title, created = board.created, updated = board.updated,
      source_version = board.source_version, revision = revision, width = board.width, height = board.height,
      preview = 'data:image/svg+xml;base64,' .. quarto.base64.encode(preview)})
  end
  local used = {}
  if map_path or #public.boards > 0 then
    local level = PANDOC_WRITER_OPTIONS.slide_level or 2
    local locations = sources.locations(input, level)
    local cursor, current = 1, nil
    local map = {schema = 1, input = input, slide_level = level, slides = {}}
    local function finish()
      if not current then return end
      local copy = pandoc.Pandoc(current.blocks):walk({
        Header = function(h)
          if #h.content == 0 then return {} end
          h.identifier = ''
          for key in pairs(h.attributes) do if key:match('^data%-uv%-slide%-') then h.attributes[key] = nil end end
          return h
        end,
        Div = function(d) if d.classes:includes('uv-board-marker') then return {} end end
      })
      local version = pandoc.utils.sha1(pandoc.write(copy, 'json'))
      current.marker.attributes['data-uv-slide-version'] = version
      if current.entry then current.entry.version = version end
    end
    local output = pandoc.List()
    for index, block in ipairs(doc.blocks) do
      local boundary = (block.t == 'Header' and block.level <= level) or block.t == 'HorizontalRule'
      if boundary then
        finish(); current = nil
        local found
        for i = cursor, #locations do
          local entry = locations[i]
          if entry.kind == block.t and (block.t == 'HorizontalRule' or
              (entry.level == block.level and (entry.text == sources.heading_text(block) or
              (entry.id ~= '' and entry.id == block.identifier)))) then
            cursor = i + 1; found = entry; break
          end
        end
        local following = doc.blocks[index + 1]
        local owns_content = block.t == 'Header' or (following and following.t ~= 'HorizontalRule' and
          not (following.t == 'Header' and following.level <= level))
        if found and owns_content then
          local raw = read(found.file)
          local lines = {}; for line in (raw .. '\n'):gmatch('(.-)\n') do table.insert(lines, (line:gsub('\r$', ''))) end
          local heading = table.concat(lines, '\n', found.line, found.last)
          -- Only an explicit source attribute is durable; Pandoc's title slug is not.
          local explicit = heading:match('{[^}\n]*#([^%s}]+)[^}\n]*}%s*$')
          if explicit then
            assert(not used[explicit], 'Whiteboards: duplicate slide ID ' .. explicit)
            used[explicit] = true
          end
          local key = 'source-' .. tostring(cursor - 1)
          local marker = block.t == 'Header' and block or pandoc.Div({}, pandoc.Attr('', {'uv-board-marker'}))
          if explicit then marker.attributes['data-uv-slide-id'] = explicit end
          if map_path then
            marker.attributes['data-uv-slide-key'] = key
            found.id = explicit or ''; found.key = key; found.heading = heading
            map.slides[key] = found
          end
          current = {blocks = {}, marker = marker, entry = map_path and found or nil}
          if block.t == 'HorizontalRule' then output:insert(block); block = marker end
        end
      end
      if current then table.insert(current.blocks, block) end
      output:insert(block)
    end
    finish(); doc.blocks = output
    if map_path then
      local f = assert(io.open(map_path, 'w')); f:write(quarto.json.encode(map)); f:close()
    end
  end
  if not author then
    local linked = {}
    for _, board in ipairs(public.boards) do if used[board.parent] then table.insert(linked, board) end end
    public.boards = linked
  end
  json_script('uv-whiteboards-data', public)
  return doc
end
