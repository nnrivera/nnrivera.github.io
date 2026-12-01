-- Draft-only links to the original QMD, without changing its Markdown reader.
local function source_link(file, line)
  -- Encode UTF-8 bytes and URI delimiters, retaining path separators/drive colons.
  local path = file:gsub('\\', '/'):gsub('[^%w%-%._~/:]', function(char)
    return string.format('%%%02X', string.byte(char))
  end)
  return 'vscode://file' .. (path:sub(1, 1) == '/' and '' or '/') .. path .. ':' .. line .. ':1'
end

local sources = dofile(pandoc.path.join({pandoc.path.directory(PANDOC_SCRIPT_FILE), 'slide-sources.lua'}))
local source_locations, heading_text = sources.locations, sources.heading_text

function Pandoc(doc)
  -- Configure mode under format: theme-uv-revealjs:. Quarto merges the active
  -- format's options into doc.meta, including project/document/CLI overrides.
  local mode = doc.meta.mode == nil and 'clean' or pandoc.utils.stringify(doc.meta.mode)
  -- presentation-mode.lua validates all four modes before this filter runs.
  if mode ~= 'draft' or not quarto.doc.is_format('revealjs') then return nil end

  local input = quarto.doc.input_file
  if not pandoc.path.is_absolute(input) then
    input = pandoc.path.join({pandoc.system.get_working_directory(), input})
  end
  input = pandoc.path.normalize(input)
  local slide_level = PANDOC_WRITER_OPTIONS.slide_level or 2
  local locations = source_locations(input, slide_level)
  local cursor = 1
  local function location(block)
    for i = cursor, #locations do
      local entry = locations[i]
      if entry.kind == block.t and (block.t == 'HorizontalRule' or
          (entry.level == block.level and (entry.text == heading_text(block) or
            (block.identifier ~= '' and entry.id == block.identifier)))) then
        cursor = i + 1
        return source_link(entry.file, entry.line)
      end
    end
    -- Generated slides (e.g. the exercise index) have no literal heading.
    return source_link(input, 1)
  end

  local blocks = pandoc.List()
  for index, block in ipairs(doc.blocks) do
    if block.t == 'Header' and block.level <= slide_level then
      block.attributes['data-uv-source-href'] = location(block)
    end
    blocks:insert(block)
    if block.t == 'HorizontalRule' then
      local href = location(block)
      local following = doc.blocks[index + 1]
      -- A rule followed by a slide heading, another rule or EOF does not own
      -- content. A marker there would make Pandoc create an extra blank slide.
      if following and following.t ~= 'HorizontalRule' and
          not (following.t == 'Header' and following.level <= slide_level) then
        blocks:insert(pandoc.Div({}, pandoc.Attr('', {'uv-source-marker'},
          {['data-uv-source-href'] = href})))
      end
    end
  end
  doc.blocks = blocks

  local link = pandoc.Link('Edit slide', source_link(input, 1),
    'Open this slide in VS Code', pandoc.Attr('', {'uv-source-link'},
      {['data-preview-link'] = 'false'}))
  quarto.doc.include_text('after-body', pandoc.write(pandoc.Pandoc({pandoc.Plain({link})}), 'html'))
  quarto.doc.include_file('after-body', 'source-links.html')
  return doc
end
