/* Plains Cree camp, drawn as ASCII.
   A tipi camp on the prairie: nine cones in three depths, poles crossing above
   each apex, horizon, grass. Everything is drawn as characters on a grid laid
   over the canvas, so the picture is real ASCII rather than a filtered image.
   Static by design; it redraws only when the canvas changes size. */
(function () {
  'use strict';

  var canvas = document.getElementById('cree-art');
  if (!canvas) return;
  var ctx = canvas.getContext('2d');
  if (!ctx) return;

  var INK = '242, 240, 234';       // warm white, matches the page text
  var art = { w: 0, h: 0 };
  var cols = 0, rows = 0, cellW = 0, cellH = 0;
  var CH = [], LU = [];

  function hash2(x, y, s) {
    var n = (x * 374761393 + y * 668265263 + s * 1274126177) | 0;
    n = (n ^ (n >>> 13)) * 1274126177 | 0;
    return ((n ^ (n >>> 16)) & 0xFFFFFF) / 0xFFFFFF;
  }

  function put(x, y, ch, lum) {
    var xi = Math.round(x), yi = Math.round(y);
    if (xi < 0 || yi < 0 || xi >= cols || yi >= rows) return;
    if (ch === ' ' || lum < LU[yi][xi]) return;
    CH[yi][xi] = ch;
    LU[yi][xi] = lum;
  }

  // pick a stroke glyph that follows the direction of the line
  function glyph(dx, dy) {
    var adx = Math.abs(dx), ady = Math.abs(dy);
    if (ady <= 0.55 * adx) return '-';
    if (adx <= 0.40 * ady) return '|';
    return (dx > 0) === (dy > 0) ? '\\' : '/';
  }

  function seg(x0, y0, x1, y1, lum, step, thick) {
    var dx = x1 - x0, dy = y1 - y0;
    var n = Math.max(1, Math.round(Math.hypot(dx, dy) / (step || 0.30)));
    var ch = glyph(dx, dy);
    for (var i = 0; i <= n; i++) {
      var t = i / n, x = x0 + dx * t, y = y0 + dy * t;
      put(x, y, ch, lum);
      if (thick) {
        if (Math.abs(dy) > Math.abs(dx)) { put(x - 0.55, y, ch, lum); put(x + 0.55, y, ch, lum); }
        else { put(x, y - 0.5, ch, lum); put(x, y + 0.5, ch, lum); }
      }
    }
  }

  function tipi(cx, base, hw, apex, lum, detail, poles) {
    var h = base - apex, k, y, x, t, halfw, u, v, hh, dens;

    // poles first: the cone is drawn over where they enter it
    var ws = [-0.52, -0.30, -0.06, 0.20, 0.46].slice(0, poles);
    for (k = 0; k < ws.length; k++) {
      var top = apex - h * (0.10 + 0.04 * ((k * 5) % 3) / 2);
      seg(cx + ws[k] * hw * 0.04, apex + h * 0.13, cx + ws[k] * hw * 0.42, top, lum * 0.40);
    }

    // canvas: a halftone of dots, denser on the sunlit left flank
    for (y = Math.ceil(apex) + 1; y < base; y++) {
      t = (y - apex) / h;
      halfw = hw * t;
      if (halfw < 0.6) continue;
      for (x = Math.ceil(cx - halfw) + 1; x < cx + halfw; x++) {
        u = (x - (cx - halfw)) / (2 * halfw + 1e-9);
        v = t;
        hh = hash2(x, y, 17);
        if (v < 0.28) {                       // smoke flap band reads as the darkest mass
          put(x, y, ':', lum * 0.92);
          continue;
        }
        dens = 0.94;
        if (v < 0.325) dens *= 0.34;
        if (v > 0.94) dens *= 0.55;
        if (Math.abs(x - cx) < hw * 0.20 && (base - y) < h * 0.11) continue;  // doorway
        if (hh < dens) {
          put(x, y, ':', (0.80 + 0.20 * (1 - u)) * lum);
        }
      }
    }

    // silhouette
    seg(cx - hw, base, cx, apex, lum, 0.30, true);
    seg(cx, apex, cx + hw, base, lum, 0.30, true);

    // ground line and doorway posts
    seg(cx - hw * 0.97, base, cx - hw * 0.21, base, lum * 0.72);
    seg(cx + hw * 0.21, base, cx + hw * 0.97, base, lum * 0.72);
    seg(cx - hw * 0.21, base, cx - hw * 0.15, base - h * 0.13, lum * 0.86);
    seg(cx + hw * 0.21, base, cx + hw * 0.15, base - h * 0.13, lum * 0.86);

    // shadow pooling at the base
    var sw = hw * 0.92;
    for (var sx = -sw; sx <= sw; sx += 0.9) {
      put(cx + sx, base + 0.6, '-', 0.30 * lum);
      if (Math.abs(sx) < sw * 0.6) put(cx + sx, base + 1.4, '.', 0.20 * lum);
    }

    // flap line and, on the near tipis, the canvas seam
    if (detail) {
      seg(cx - hw * 0.27, apex + h * 0.28, cx + hw * 0.27, apex + h * 0.28, lum * 0.45);
      seg(cx, apex + h * 0.30, cx, base - h * 0.12, lum * 0.34);
    }
  }

  function ridgeY(x) {
    return rows * 0.615 - 0.9 - 0.8 * Math.sin(x * 0.043) - 0.5 * Math.sin(x * 0.017 + 1.1);
  }

  function build() {
    var rect = canvas.getBoundingClientRect();
    art.w = Math.max(160, Math.round(rect.width));
    art.h = Math.max(140, Math.round(rect.height));

    // whole-pixel cells: fractional cell heights beat against the pixel grid
    // and print as horizontal bands
    cellW = Math.max(3, Math.round(art.w / 235));
    cellH = cellW * 2;
    cols = Math.max(96, Math.floor(art.w / cellW));
    rows = Math.max(24, Math.floor(art.h / cellH));

    CH = []; LU = [];
    for (var r = 0; r < rows; r++) {
      CH.push(new Array(cols).fill(' '));
      LU.push(new Array(cols).fill(0));
    }

    var COLS = cols, ROWS = rows;
    var HOR = ROWS * 0.615;

    // horizon and treeline
    for (var x = 0; x < COLS; x++) {
      put(x, ridgeY(x), '-', 0.26);
      if (x < COLS * 0.27 && x % 2 === 0) {
        var ty = HOR - 1.0 - 0.8 * Math.sin(x * 0.043) - 0.9 * Math.abs(Math.sin(x * 0.63));
        put(x, ty, x % 4 === 0 ? '|' : "'", 0.17);
      }
    }

    // prairie: short dashes that lengthen toward the viewer
    var seed = 12345;
    function rnd() { seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF; return seed / 0x7FFFFFFF; }
    for (var y = Math.ceil(HOR) + 2; y < ROWS - 3; y++) {
      var dep = (y - HOR) / (ROWS - HOR);
      var n = 2 + Math.floor(5 * dep);
      for (var i = 0; i < n; i++) {
        var gx = rnd() * (COLS - 5);
        var ln = 1.6 + 2.4 * dep + rnd() * 2.0;
        seg(gx, y, Math.min(COLS - 1, gx + ln), y, 0.16 + 0.18 * dep);
      }
    }

    // the camp, far to near
    tipi(COLS * 0.530, ROWS * 0.740, COLS * 0.034, ROWS * 0.505, 0.34, 0, 4);
    tipi(COLS * 0.610, ROWS * 0.772, COLS * 0.028, ROWS * 0.535, 0.34, 0, 3);
    tipi(COLS * 0.865, ROWS * 0.775, COLS * 0.040, ROWS * 0.500, 0.34, 0, 4);
    tipi(COLS * 0.960, ROWS * 0.800, COLS * 0.028, ROWS * 0.545, 0.34, 0, 3);
    tipi(COLS * 0.330, ROWS * 0.800, COLS * 0.048, ROWS * 0.470, 0.48, 0, 4);
    tipi(COLS * 0.690, ROWS * 0.840, COLS * 0.055, ROWS * 0.430, 0.55, 1, 4);
    tipi(COLS * 0.180, ROWS * 0.915, COLS * 0.078, ROWS * 0.360, 0.66, 1, 5);
    tipi(COLS * 0.735, ROWS * 0.895, COLS * 0.084, ROWS * 0.320, 0.70, 1, 5);
    tipi(COLS * 0.445, ROWS * 0.880, COLS * 0.125, ROWS * 0.150, 1.00, 1, 6);

    // grass tufts in front
    for (var t = 0; t < 16; t++) {
      var tx = 3 + rnd() * (COLS - 7);
      var ty2 = HOR + 3 + rnd() * (ROWS - HOR - 7);
      var l = 0.20 + 0.24 * ((ty2 - HOR) / (ROWS - HOR));
      put(tx, ty2, ',', l);
      put(tx + 1, ty2 - 1, "'", l);
      if (rnd() < 0.6) put(tx - 1, ty2 - 2, '.', l * 0.7);
    }

    paint();
  }

  function paint() {
    var dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(art.w * dpr);
    canvas.height = Math.round(art.h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, art.w, art.h);

    var fs = Math.max(5, cellH - 0.5);
    ctx.font = fs + 'px ui-monospace, "SFMono-Regular", Menlo, Consolas, "DejaVu Sans Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    for (var y = 0; y < rows; y++) {
      for (var x = 0; x < cols; x++) {
        var ch = CH[y][x];
        if (ch === ' ') continue;
        var a = Math.min(1, LU[y][x] * 2.25);
        ctx.fillStyle = 'rgba(' + INK + ',' + a.toFixed(3) + ')';
        ctx.fillText(ch, x * cellW + cellW / 2, y * cellH + cellH * 0.54);
      }
    }
  }

  if ('ResizeObserver' in window) {
    var ro = new ResizeObserver(function () {
      var r = canvas.getBoundingClientRect();
      if (Math.abs(r.width - art.w) < 6 && Math.abs(r.height - art.h) < 6) return;
      build();
    });
    ro.observe(canvas);
  } else {
    window.addEventListener('resize', build);
  }

  build();
})();
