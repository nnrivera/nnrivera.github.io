-- Keep authoring in standard Quarto headings; classify their presentation roles.
function Pandoc(doc)
  if not quarto.doc.is_format('revealjs') then return nil end
  local level = PANDOC_WRITER_OPTIONS.slide_level or 2
  quarto.doc.include_text('in-header',
    '<meta name="uv-slide-level" content="' .. tostring(level) .. '">')

  for _, block in ipairs(doc.blocks) do
    if block.t == 'Header' and block.level <= level then
      -- Reveal.js moves these classes to the surrounding section element.
      block.classes:insert(block.level == level and 'uv-slide-heading' or 'uv-section-heading')
    end
  end
  return doc:walk({
    Header = function(header)
      if header.level == level + 1 then
        header.classes:insert('uv-slide-subheading')
        return header
      end
    end
  })
end
