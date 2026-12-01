-- Apply audience restrictions before other filters can copy or index notes.
function Pandoc(doc)
  local mode = doc.meta.mode == nil and 'clean' or pandoc.utils.stringify(doc.meta.mode)
  assert(mode ~= 'production', 'mode: production has been removed; choose clean or annotated.')
  assert(mode == 'draft' or mode == 'teaching' or mode == 'clean' or mode == 'annotated',
    'mode: choose draft, teaching, clean or annotated.')
  if not quarto.doc.is_format('revealjs') then return nil end
  -- Use the effective Pandoc metadata, including -M command-line overrides.
  quarto.doc.include_text('in-header', '<meta name="uv-presentation-mode" content="' .. mode .. '">')
  if mode == 'draft' or mode == 'teaching' then return nil end

  -- Remove the content itself: hiding notes with CSS would leave it in the HTML.
  local function remove_note_attribute(el)
    if el.attributes then el.attributes['data-notes'] = nil end
    return el
  end
  if doc.meta['title-slide-attributes'] then
    doc.meta['title-slide-attributes']['data-notes'] = nil
  end
  return doc:walk({
    traverse = 'topdown',
    Div = function(el)
      if el.classes:includes('notes') then return {}, false end
      return remove_note_attribute(el)
    end,
    Block = remove_note_attribute,
    Inline = remove_note_attribute
  })
end
