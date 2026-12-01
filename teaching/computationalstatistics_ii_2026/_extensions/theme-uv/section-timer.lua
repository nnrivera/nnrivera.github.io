-- Section allocations are minutes; headings above the slide level own timers.
function Pandoc(doc)
  local mode = doc.meta.mode and pandoc.utils.stringify(doc.meta.mode) or 'clean'
  local presenting = mode == 'draft' or mode == 'teaching'
  local slide_level = PANDOC_WRITER_OPTIONS.slide_level or 2
  if presenting then quarto.doc.include_file('after-body', 'section-timer.html') end
  return doc:walk({
    Header = function(el)
      local value = el.attributes['section-time']
      if not value then return nil end
      local minutes = tonumber(value)
      assert(el.level < slide_level and minutes and minutes > 0 and minutes < math.huge,
        'section-time: use a positive number of minutes on a heading above slide-level, e.g. # Topic {section-time="20"}.')
      el.attributes['section-time'] = nil
      el.attributes['data-section-time'] = presenting and tostring(minutes) or nil
      return el
    end
  })
end
