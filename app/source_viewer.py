from base64 import b64encode
from html import escape

import streamlit.components.v1 as components

from app.annotation.sources import SourcePage

SOURCE_VIEWER_HEIGHT_PX = 480


def build_source_viewer_html(page: SourcePage, alt_text: str) -> str:
    image_data = b64encode(page.image_bytes).decode("ascii")
    image_format = (
        "image/jpeg"
        if page.image_bytes.startswith(b"\xff\xd8\xff")
        else "image/png"
    )
    safe_alt_text = escape(alt_text, quote=True)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  * {{ box-sizing: border-box; }}
  html, body {{ width: 100%; height: 100%; margin: 0; overflow: hidden; }}
  body {{ font: 14px system-ui, sans-serif; color: #172033; }}
  .viewer {{
    position: relative; width: 100%; height: 100%; overflow: hidden;
    border: 1px solid #d5dce7; border-radius: 8px; background: #f3f5f8;
  }}
  .toolbar {{
    position: absolute; z-index: 2; top: 8px; left: 8px; right: 8px;
    display: flex; align-items: center; gap: 6px; min-height: 34px;
  }}
  .toolbar button {{
    min-width: 34px; min-height: 32px; border: 1px solid #aeb8c7;
    border-radius: 5px; background: white; color: inherit; cursor: pointer;
  }}
  .toolbar button:hover {{ background: #e8edf5; }}
  .zoom-level {{
    min-width: 46px; padding: 5px 3px; border-radius: 4px;
    background: rgba(255,255,255,.92); text-align: center;
  }}
  .hint {{ margin-left: auto; padding: 5px 7px; color: #39465a;
    background: rgba(255,255,255,.92); border-radius: 4px; }}
  .viewport {{
    position: absolute; inset: 48px 0 0; overflow: hidden;
    touch-action: none; cursor: grab;
  }}
  .viewport.dragging {{ cursor: grabbing; }}
  img {{
    position: absolute; top: 50%; left: 50%; display: block;
    max-width: 100%; max-height: 100%; width: auto; height: auto;
    object-fit: contain; user-select: none; -webkit-user-drag: none;
    transform: translate(calc(-50% + var(--pan-x, 0px)),
                         calc(-50% + var(--pan-y, 0px)))
               scale(var(--zoom, 1));
    transform-origin: center center;
  }}
  @media (max-width: 420px) {{
    .hint {{ display: none; }}
    .toolbar {{ gap: 4px; }}
  }}
</style>
</head>
<body>
<div class="viewer">
  <div class="toolbar" role="toolbar" aria-label="Source image controls">
    <button id="zoom-out" type="button" aria-label="Zoom out" title="Zoom out">−</button>
    <button id="zoom-in" type="button" aria-label="Zoom in" title="Zoom in">+</button>
    <button id="reset" type="button" aria-label="Fit image" title="Fit image">Fit</button>
    <span class="zoom-level" id="zoom-level" aria-live="polite">100%</span>
    <span class="hint">Scroll to zoom · Drag to pan</span>
  </div>
  <div class="viewport" id="viewport">
    <img id="source-image" alt="{safe_alt_text}"
         src="data:{image_format};base64,{image_data}">
  </div>
</div>
<script>
(() => {{
  const viewport = document.getElementById("viewport");
  const image = document.getElementById("source-image");
  const zoomLabel = document.getElementById("zoom-level");
  let zoom = 1;
  let panX = 0;
  let panY = 0;
  let drag = null;
  const paint = () => {{
    viewport.style.setProperty("--zoom", String(zoom));
    viewport.style.setProperty("--pan-x", `${{panX}}px`);
    viewport.style.setProperty("--pan-y", `${{panY}}px`);
    zoomLabel.textContent = `${{Math.round(zoom * 100)}}%`;
  }};
  const setZoom = (value) => {{
    zoom = Math.max(0.5, Math.min(4, value));
    if (zoom === 1) {{ panX = 0; panY = 0; }}
    paint();
  }};
  document.getElementById("zoom-in").addEventListener("click", () => setZoom(zoom + 0.25));
  document.getElementById("zoom-out").addEventListener("click", () => setZoom(zoom - 0.25));
  document.getElementById("reset").addEventListener("click", () => {{
    zoom = 1; panX = 0; panY = 0; paint();
  }});
  viewport.addEventListener("wheel", (event) => {{
    event.preventDefault();
    setZoom(zoom + (event.deltaY < 0 ? 0.1 : -0.1));
  }}, {{ passive: false }});
  viewport.addEventListener("pointerdown", (event) => {{
    if (event.button !== 0) return;
    drag = {{ x: event.clientX, y: event.clientY, panX, panY }};
    viewport.classList.add("dragging");
    viewport.setPointerCapture(event.pointerId);
  }});
  viewport.addEventListener("pointermove", (event) => {{
    if (!drag) return;
    panX = drag.panX + event.clientX - drag.x;
    panY = drag.panY + event.clientY - drag.y;
    paint();
  }});
  const finishDrag = () => {{
    drag = null;
    viewport.classList.remove("dragging");
  }};
  viewport.addEventListener("pointerup", finishDrag);
  viewport.addEventListener("pointercancel", finishDrag);
  image.addEventListener("load", paint, {{ once: true }});
}})();
</script>
</body>
</html>"""


def render_source_viewer(page: SourcePage, alt_text: str) -> None:
    components.html(
        build_source_viewer_html(page, alt_text),
        height=SOURCE_VIEWER_HEIGHT_PX,
        scrolling=False,
        tab_index=0,
    )
