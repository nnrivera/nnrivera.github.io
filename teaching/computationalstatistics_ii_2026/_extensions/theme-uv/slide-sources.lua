-- Source positions for authored slides; includes and fenced examples follow Pandoc.
local function bounds(block)
  local first, last
  for sl, sc, el, ec in (block.attributes and block.attributes['data-pos'] or ''):gmatch('(%d+):(%d+)%-(%d+):(%d+)') do
    sl, el, ec = tonumber(sl), tonumber(el), tonumber(ec)
    first = math.min(first or sl, sl)
    last = math.max(last or sl, ec == 1 and el - 1 or el)
  end
  return first, last
end

local function heading_text(header)
  return pandoc.utils.stringify(header.content):gsub('%s+', ' ')
end

local function source_locations(input, slide_level)
  local locations, active = {}, {}
  local input_dir = pandoc.path.directory(input)

  local function read_source(file, depth)
    assert(not active[file], 'mode: circular source include: ' .. file)
    local handle, message = io.open(file, 'r')
    if not handle then assert(false, 'mode: cannot read slide source: ' .. message) end
    local source = handle:read('*a')
    handle:close()
    active[file] = true
    local lines = {}
    for line in (source .. '\n'):gmatch('(.-)\n') do
      table.insert(lines, (line:gsub('\r$', '')))
    end

    -- Only this auxiliary parse uses sourcepos. The presentation keeps Quarto's
    -- normal QMD reader, cross-references, mathematics and custom environments.
    local parsed = pandoc.read(source, 'commonmark_x+sourcepos')
    local function scan(blocks, nesting, parent_line)
      for _, block in ipairs(blocks) do
        local line, last = bounds(block)
        line = line or parent_line
        if nesting == 0 and block.t == 'Header' and block.level <= slide_level then
          table.insert(locations, {kind = 'Header', level = block.level,
            text = heading_text(block), id = block.identifier,
            file = file, line = line or 1, last = last or line or 1, digest = pandoc.utils.sha1(source)})
        elseif nesting == 0 and block.t == 'HorizontalRule' then
          table.insert(locations, {kind = 'HorizontalRule', file = file, line = line or 1, last = last or line or 1, digest = pandoc.utils.sha1(source)})
        elseif block.t == 'Div' then
          local wrapper = block.attributes.wrapper == '1'
          scan(block.content, wrapper and nesting or nesting + 1, line)
        elseif block.t == 'Para' and line then
          -- Include shortcodes occupy their own lines. Code examples and HTML
          -- comments are different AST nodes and cannot create false slides.
          for n = line, last or line do
            local path = (lines[n] or ''):match('^%s*{{<%s*include%s+(.+)%s*>}}%s*$')
            if path then
              path = path:match('^%s*(.-)%s*$'):gsub('^["\'](.*)["\']$', '%1')
              -- Quarto resolves nested includes relative to the main document.
              if path:sub(1, 1) == '/' and quarto.project.directory then
                path = pandoc.path.join({quarto.project.directory, path:sub(2)})
              else
                path = pandoc.path.join({input_dir, path})
              end
              read_source(pandoc.path.normalize(path), nesting)
            end
          end
        end
      end
    end
    scan(parsed.blocks, depth, nil)
    active[file] = nil
  end

  read_source(input, 0)
  return locations
end


return {locations = source_locations, heading_text = heading_text}
