// Desktop/Webapp half of talkies-stt: keep the newest dictation words visible.
//
// Hermes renders the live partial in a single-line pill that truncates at the
// end, hiding the words being spoken. This injects one global style that flips
// the truncation to the start for that span only. The pill has no dedicated
// data-* hook, so the selector follows Hermes's current markup
// (apps/desktop/src/app/chat/composer/voice-activity.tsx); `[title]` is only
// present while a partial is shown. The Classic style and the version-gated
// Portal preview below are independent workarounds.
//
// The left-to-right marks keep trailing punctuation on the right for English
// text under `direction: rtl`. This is an LTR workaround, not a bidi fix.

import * as sdk from '@hermes/plugin-sdk'
import { useEffect, useLayoutEffect, useRef } from 'react'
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

const PORTAL_PREVIEW_VERSIONS = new Set(['1.0.0'])
const loggedSkips = new Set()
const RECORDING = ':scope > [data-slot="portal-dictation-strip"][data-status="recording"]'
const PREVIEW = 'talkies-portal-partial'
const PREVIEW_STYLE = String.raw`
  .${PREVIEW} { white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    direction: rtl; text-align: left; line-height: 28px; }
  .${PREVIEW}::before, .${PREVIEW}::after { content: "\200e"; }
  [data-slot="portal-dictation-strip"]:not([data-status="recording"]) > .${PREVIEW} { display: none; }
  .${PREVIEW} + [data-slot="portal-dictation-waveform"] { display: none !important; }
`

// Portal 1.0.0 places the strip and composer.bottom in the SAME body. React
// DOM keeps the last committed host props there. This private key is the only
// React-internal dependency; no Fiber walk, global socket tap or tile guessing.
function recordingPartial(body) {
  const key = Object.keys(body).find(key => key.startsWith('__reactProps$'))
  const children = body[key]?.children
  if (!Array.isArray(children)) return ''
  const activity = children.find(child => child?.props?.activity?.status === 'recording')?.props.activity
  return typeof activity?.partial === 'string' ? activity.partial.trim() : ''
}

function mountPortalPreview(body) {
  const span = document.createElement('span')
  span.className = `portal-dictation-lane ${PREVIEW}`
  let timer
  function paint() {
    const waveform = body.querySelector(`${RECORDING} > [data-slot="portal-dictation-waveform"]`)
    const partial = waveform && recordingPartial(body)
    if (!partial) {
      span.remove()
      span.textContent = ''
      return
    }
    // Full hypothesis; the rtl + ellipsis style clips the oldest words on the
    // left so the lane fills and the newest words stay visible at any width.
    const text = partial
    if (span.textContent !== text) span.textContent = text
    if (waveform.previousElementSibling !== span) waveform.before(span)
  }
  function syncRecording() {
    clearInterval(timer)
    paint()
    // Partial updates don't mutate the DOM. Sample at the waveform cadence,
    // only while this composer is dictating (never scan the whole document).
    if (body.hasAttribute('data-dictating')) timer = setInterval(paint, 120)
  }
  const observer = new MutationObserver(syncRecording)
  observer.observe(body, { attributes: true, attributeFilter: ['data-dictating'] })
  syncRecording()
  return () => { observer.disconnect(); clearInterval(timer); span.remove() }
}

function PortalPreview() {
  const anchor = useRef(null)
  useLayoutEffect(() => {
    const body = anchor.current?.closest('[data-slot="portal-composer-body"]')
    if (body) return mountPortalPreview(body)
  }, [])
  return jsx('style', { ref: anchor, children: PREVIEW_STYLE })
}

async function registerPortalPreview(ctx) {
  let active = true
  ctx.onDispose?.(() => { active = false })
  // Same renderer identity used by Hermes's client hello. On Webapp this is
  // GET /api/health.displayVersion; native Desktop prefers its local build.
  let version = 'unknown'
  let bundleOutOfSync = false
  try {
    const info = await window.hermesDesktop.getVersion()
    version = (info.clientVersion ?? info.appVersion) || 'unknown'
    bundleOutOfSync = info.bundleOutOfSync === true
  } catch { /* Missing bridge / offline: never guess a compatible version. */ }
  if (!active) return
  if (bundleOutOfSync || !PORTAL_PREVIEW_VERSIONS.has(version)) {
    if (!loggedSkips.has(version)) {
      console.info(`[talkies-stt] Portal preview patch skipped for version ${version}`)
      loggedSkips.add(version)
    }
    return
  }
  ctx.register({ id: 'portal-preview', area: sdk.COMPOSER_AREAS.bottom, render: PortalPreview })
}

export default {
  id: 'talkies-stt',
  name: 'Talkies STT',
  register(ctx) {
    ctx.register({
      id: 'dictation-tail',
      area: sdk.TITLEBAR_AREAS.center,
      render: () => jsx(DictationTailStyle, {}),
    })
    return registerPortalPreview(ctx)
  },
}
