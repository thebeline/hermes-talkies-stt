// Desktop/Webapp half of talkies-stt: keep the newest dictation words visible.
//
// Hermes renders the live partial in a single-line pill that truncates at the
// end, hiding the words being spoken. This injects one global style that flips
// the truncation to the start for that span only. The pill has no dedicated
// data-* hook, so the selector follows Hermes's current markup
// (apps/desktop/src/app/chat/composer/voice-activity.tsx); `[title]` is only
// present while a partial is shown. Remove this file once Hermes ships an
// upstream fix (e.g. NousResearch/hermes-agent#161932).
//
// The left-to-right marks keep trailing punctuation on the right for English
// text under `direction: rtl`. This is an LTR workaround, not a bidi fix.

import { TITLEBAR_AREAS } from '@hermes/plugin-sdk'
import { useEffect } from 'react'
import { jsx } from 'react/jsx-runtime'

const PARTIAL =
  '[data-slot="composer-fade"] > [role="status"][aria-live="polite"] > div > ' +
  'span.truncate.font-medium[title][class~="text-foreground/85"]'

function DictationTailStyle() {
  useEffect(() => {
    const style = document.createElement('style')
    style.dataset.plugin = 'talkies-stt'
    style.textContent = String.raw`
      ${PARTIAL} { direction: rtl; text-align: left; }
      ${PARTIAL}::before, ${PARTIAL}::after { content: "\200e"; }
    `
    document.head.append(style)
    return () => style.remove()
  }, [])
  return null
}

export default {
  id: 'talkies-stt',
  name: 'Talkies STT',
  register(ctx) {
    ctx.register({
      id: 'dictation-tail',
      area: TITLEBAR_AREAS.center,
      render: () => jsx(DictationTailStyle, {}),
    })
  },
}
