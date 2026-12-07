/* Charts and small shared behaviour. No dependencies. */
(function () {
  "use strict";

  var NS = "http://www.w3.org/2000/svg";
  var INK = "#f3f1ec";
  var MUTED = "#94918a";
  var DIM = "#6a6761";
  var LINE = "rgba(255,255,255,0.10)";
  var ACCENT = "#d9a552";
  var BASE = "#46464b";
  var BLUE = "#7d93b8";
  var CREAM = "#ded8c9";
  var BASELINE = "#93b2c9";
  var GREEN = "#8fc7a2";

  function el(name, attrs) {
    var node = document.createElementNS(NS, name);
    for (var k in attrs) {
      if (Object.prototype.hasOwnProperty.call(attrs, k)) node.setAttribute(k, attrs[k]);
    }
    return node;
  }

  function txt(x, y, s, opts) {
    opts = opts || {};
    var t = el("text", {
      x: x,
      y: y,
      fill: opts.fill || MUTED,
      "text-anchor": opts.anchor || "start",
      "font-size": opts.size || 10,
      "letter-spacing": opts.spacing || "0.04em"
    });
    t.textContent = s;
    return t;
  }

  function fmt(n, d) {
    if (n === null || n === undefined) return "n/a";
    var v = Number(n);
    var digits = d === undefined ? 3 : d;
    return v.toFixed(digits).replace(/0+$/, "").replace(/\.$/, "");
  }

  /* Grouped bars */
  function groupedBars(spec) {
    var W = 900;
    var H = spec.height || 340;
    var m = { t: 26, r: 12, b: 46, l: 52 };
    var iw = W - m.l - m.r;
    var ih = H - m.t - m.b;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img" });
    svg.setAttribute("aria-label", spec.aria || spec.title || "chart");

    var lo = spec.yMin;
    var hi = spec.yMax;
    var span = hi - lo;
    var y = function (v) { return m.t + ih - ((v - lo) / span) * ih; };

    var ticks = spec.ticks || 5;
    for (var i = 0; i <= ticks; i++) {
      var v = lo + (span * i) / ticks;
      svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: LINE }));
      svg.appendChild(txt(m.l - 10, y(v) + 3, fmt(v, spec.tickDigits === undefined ? 2 : spec.tickDigits), { anchor: "end", fill: DIM }));
    }

    if (spec.yTitle) {
      svg.appendChild(txt(m.l, 14, spec.yTitle, { fill: DIM, size: 9.5, spacing: "0.1em" }));
    }

    var cats = spec.categories;
    var series = spec.series;
    var band = iw / cats.length;
    var groupW = band * 0.62;
    var barW = groupW / series.length;

    cats.forEach(function (cat, ci) {
      var x0 = m.l + band * ci + (band - groupW) / 2;
      svg.appendChild(txt(m.l + band * ci + band / 2, H - 18, cat, { anchor: "middle", fill: MUTED, size: 10.5 }));

      series.forEach(function (s, si) {
        var value = s.values[ci];
        if (value === null || value === undefined) return;
        var bx = x0 + barW * si;
        var by = y(value);
        var bh = Math.max(1, m.t + ih - by);
        var rect = el("rect", {
          x: bx + 1,
          y: by,
          width: Math.max(2, barW - 2),
          height: bh,
          fill: s.color
        });
        var title = el("title");
        title.textContent = cat + " · " + s.label + ": " + Number(value).toFixed(4);
        rect.appendChild(title);
        svg.appendChild(rect);
        svg.appendChild(
          txt(bx + barW / 2, by - 7, Number(value).toFixed(2), {
            anchor: "middle",
            fill: s.color === BASE ? MUTED : INK,
            size: 9.5
          })
        );
      });
    });

    svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: m.t + ih, y2: m.t + ih, stroke: "rgba(255,255,255,0.2)" }));
    return svg;
  }

  /* Horizontal bars */
  function horizontalBars(spec) {
    var rows = spec.rows;
    var W = 900;
    var rowH = spec.rowH || 42;
    var H = rows.length * rowH + 58;
    var labelW = spec.labelW || 190;
    var m = { t: 22, r: 76, b: 32, l: labelW };
    var iw = W - m.l - m.r;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img" });
    svg.setAttribute("aria-label", spec.aria || spec.title || "chart");

    var lo = spec.xMin;
    var hi = spec.xMax;
    var span = hi - lo;
    var x = function (v) { return m.l + ((v - lo) / span) * iw; };
    var bandH = 16;

    var ticks = spec.ticks || 5;
    for (var i = 0; i <= ticks; i++) {
      var v = lo + (span * i) / ticks;
      svg.appendChild(el("line", { x1: x(v), x2: x(v), y1: m.t - 6, y2: m.t + rows.length * rowH, stroke: LINE }));
      svg.appendChild(txt(x(v), H - 10, fmt(v, spec.tickDigits === undefined ? 2 : spec.tickDigits), { anchor: "middle", fill: DIM, size: 11 }));
    }

    rows.forEach(function (row, i) {
      var cy = m.t + rowH * i + rowH / 2;
      var fill = row.baseline ? BASELINE : (row.color || CREAM);
      var endX = x(row.value);

      svg.appendChild(
        txt(m.l - 14, cy + 4, row.label, {
          anchor: "end",
          fill: row.baseline ? BASELINE : INK,
          size: 12.5
        })
      );

      svg.appendChild(
        el("rect", {
          x: m.l,
          y: cy - bandH / 2,
          width: Math.max(1, endX - m.l),
          height: bandH,
          rx: 2,
          fill: fill
        })
      );

      if (spec.range && row.lo !== row.hi) {
        var x1 = x(row.lo);
        var x2 = x(row.hi);
        svg.appendChild(el("line", { x1: x1, x2: x2, y1: cy, y2: cy, stroke: "rgba(12,11,9,0.62)", "stroke-width": 1.5 }));
        svg.appendChild(el("line", { x1: x1, x2: x1, y1: cy - 5, y2: cy + 5, stroke: "rgba(12,11,9,0.62)", "stroke-width": 1.5 }));
        svg.appendChild(el("line", { x1: x2, x2: x2, y1: cy - 5, y2: cy + 5, stroke: "rgba(12,11,9,0.62)", "stroke-width": 1.5 }));
      }

      svg.appendChild(
        txt(Math.max(endX, spec.range ? x(row.hi) : endX) + 10, cy + 4, row.display, {
          fill: INK,
          size: 12
        })
      );
    });

    svg.appendChild(el("line", { x1: m.l, x2: m.l, y1: m.t - 6, y2: m.t + rows.length * rowH, stroke: "rgba(255,255,255,0.22)" }));
    return svg;
  }

  /* Specs */
  var CHARTS = {
    budget: function (f) {
      return {
        title: "Vocabulary budget against held-out bits per character",
        aria: "Grouped bars. Standard BPE reaches 4.44 nats per character at 4,138 pieces; the FST morphology vocabulary reaches 4.46. At 642 pieces standard reaches 5.02.",
        categories: ["642 pieces", "1,066 pieces", "4,138 pieces"],
        series: [
          { label: "Standard BPE", color: BASE, values: [f.budget.standard["642"], f.budget.standard["1066"], f.budget.standard["4138"]] },
          { label: "FST morph vocabulary", color: ACCENT, values: [null, f.budget.morph["1066"], f.budget.morph["4138"]] }
        ],
        yMin: 4.2,
        yMax: 5.1,
        ticks: 3,
        tickDigits: 2,
        yTitle: "NATS / CHAR, LOWER IS BETTER"
      };
    },
    transient: function (f) {
      return {
        title: "The morphology advantage at 2,000 and 4,000 steps",
        aria: "Grouped bars of nats per character at two training budgets. The FST morphology vocabulary is ahead at 2,000 steps and behind at 4,000. The hybrid vocabulary is ahead at 4,000.",
        categories: ["2,000 steps", "4,000 steps"],
        series: [
          { label: "Standard BPE", color: BASE, values: [f.transient.bpe[0], f.transient.bpe[1]] },
          { label: "FST morph", color: ACCENT, values: [f.transient.morph[0], f.transient.morph[1]] },
          { label: "Induced, fertility-matched", color: BLUE, values: [f.transient.induced[0], f.transient.induced[1]] },
          { label: "Hybrid morph + BPE", color: GREEN, values: [null, f.hybrid["4000"].hybrid] }
        ],
        yMin: 4.1,
        yMax: 5.15,
        ticks: 3,
        tickDigits: 2,
        yTitle: "NATS / CHAR, LOWER IS BETTER"
      };
    },
    intrinsic: function (f) {
      var i = f.intrinsic;
      return {
        title: "Intrinsic alignment with the validated benchmark",
        aria: "Horizontal bars of alignment score. Chance is 0.212, BPE 0.420, induced 0.428, the largest FST vocabulary 0.600, and the oracle 1.0.",
        xMin: 0,
        xMax: 1.05,
        ticks: 5,
        rows: [
          { label: "Chance", value: i.chance, display: i.chance.toFixed(3), color: BASE },
          { label: "BPE, 1,066", value: i.bpe1066, display: i.bpe1066.toFixed(3), color: BASE },
          { label: "BPE, 4,138", value: i.bpe4138, display: i.bpe4138.toFixed(3), color: BASE },
          { label: "Induced, 1,024", value: i.induced1024, display: i.induced1024.toFixed(3), color: BLUE },
          { label: "FST morph, 1,066", value: i.morph1066, display: i.morph1066.toFixed(3), color: ACCENT },
          { label: "FST morph, 4,138", value: i.morph4138, display: i.morph4138.toFixed(3), color: ACCENT, highlight: true },
          { label: "FST morph, 7,588", value: i.morph7588, display: i.morph7588.toFixed(3), color: ACCENT },
          { label: "Oracle", value: i.oracle, display: "1.000", color: DIM }
        ]
      };
    },
    human: function (f) {
      var k = f.keyf1;
      return {
        title: "Boundary F1 on the human-written key",
        aria: "Horizontal bars from zero to boundary F1 on the 463-word human key. The analyser scores 0.8823 on the 315 words it analyses and 0.6758 when the words it cannot analyse count as missed boundaries. Nine learned arms run from 0.2518 to 0.3629.",
        labelW: 210,
        xMin: 0,
        xMax: 1,
        ticks: 5,
        range: true,
        rowH: 38,
        rows: k.rows.map(function (row) {
          return {
            label: row.label,
            value: row.value,
            lo: row.lo,
            hi: row.hi,
            display: row.value.toFixed(3),
            baseline: row.baseline
          };
        })
      };
    },
    e28: function (f) {
      var rows = f.e28.arms
        .slice()
        .sort(function (a, b) { return a.bpc - b.bpc; })
        .map(function (a, i) {
          return {
            label: a.arm.replace(/_/g, " "),
            value: a.bpc,
            display: a.bpc.toFixed(4),
            color: a.arm === "bpe" ? ACCENT : BASE,
            highlight: i === 0
          };
        });
      return {
        title: "Dictionary-free arms at a matched budget",
        aria: "Horizontal bars of nats per character for seven dictionary-free arms. All sit between 2.39 and 2.65.",
        xMin: 2.3,
        xMax: 2.72,
        ticks: 4,
        tickDigits: 2,
        rows: rows
      };
    },
    e31kn: function (f) {
      var rows = f.e31.kn.map(function (a) {
        return {
          label: a.arm,
          value: a.bpc,
          display: a.bpc.toFixed(4),
          color: a.arm === "bpe" ? BASE : ACCENT
        };
      });
      return {
        title: "Kneser-Ney bits per character, E31",
        aria: "Horizontal bars for four arms between 2.2013 and 2.2170 bits per character.",
        xMin: 2.19,
        xMax: 2.222,
        ticks: 4,
        tickDigits: 3,
        rows: rows
      };
    }
  };

  function legendFor(spec) {
    if (!spec.series) return null;
    var box = document.createElement("div");
    box.className = "legend";
    spec.series.forEach(function (s) {
      var item = document.createElement("span");
      var sw = document.createElement("i");
      sw.style.background = s.color;
      item.appendChild(sw);
      item.appendChild(document.createTextNode(s.label));
      box.appendChild(item);
    });
    return box;
  }

  function renderCharts() {
    var nodes = document.querySelectorAll("[data-chart]");
    if (!nodes.length) return;
          fetch("assets/data/figures.json?v=20261209a")
      .then(function (r) { return r.json(); })
      .then(function (f) {
        Array.prototype.forEach.call(nodes, function (node) {
          var build = CHARTS[node.dataset.chart];
          if (!build) return;
          var spec = build(f);
          var svg = spec.rows ? horizontalBars(spec) : groupedBars(spec);
          var legend = legendFor(spec);
          node.innerHTML = "";
          if (legend) node.appendChild(legend);
          node.appendChild(svg);
        });
      })
      .catch(function () {
        Array.prototype.forEach.call(nodes, function (node) {
          node.textContent = "Chart data could not be loaded.";
        });
      });
  }

  function copyButtons() {
    Array.prototype.forEach.call(document.querySelectorAll("[data-copy]"), function (btn) {
      btn.addEventListener("click", function () {
        var target = document.getElementById(btn.dataset.copy);
        if (!target) return;
        var text = target.textContent;
        var done = function () {
          var old = btn.textContent;
          btn.textContent = "Copied";
          window.setTimeout(function () { btn.textContent = old; }, 1600);
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(done, function () {});
        }
      });
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    renderCharts();
    copyButtons();
  });
})();

/* Study figures and tables.
   Values come from assets/data/figures.json, built from results/*.json. */
(function () {
  "use strict";

  var NS = "http://www.w3.org/2000/svg";
  var INK = "#f3f1ec", SOFT = "#d3d0c9", MUTED = "#94918a", DIM = "#6a6761";
  var GRID = "rgba(255,255,255,0.08)", RULE = "rgba(255,255,255,0.18)";
  var ACCENT = "#d9a552", CREAM = "#ded8c9", BASE = "#93b2c9";
  var GREEN = "#8fc7a2", RED = "#cf8b7c", BLUE = "#7d93b8";
  var BAND = "rgba(217,165,82,0.10)";
  var HEAVY = "rgba(207,139,124,0.13)";

  var NAMES = {
    bpe: "BPE",
    unigram: "Unigram",
    morfessor: "Morfessor",
    samds: "SAMDS",
    bpe_dropout: "BPE with dropout",
    unigram_sample: "Sampled unigram",
    morph_bpe: "Seam-blocked BPE",
    samds_no_slot: "SAMDS without the slot template",
    samds_no_mdl: "SAMDS without the MDL term",
    fst: "The analyser (FST)"
  };
  var E32NAMES = {
    bpe_morphpos: "Position in morpheme",
    bpe_auxbound: "Boundary side information",
    bpe_morphpos_aux: "Position and boundary",
    morf_marg_is: "Marginal importance sampling",
    morf_samp_bestpath: "Sampled Morfessor, best path",
    bpe_charcomp: "Character composition",
    bpe_fixed: "Fixed-width BPE",
    samds_fixed: "SAMDS on fixed-width pieces"
  };

  /* Helpers */
  function el(n, a) {
    var node = document.createElementNS(NS, n);
    for (var k in a) {
      if (Object.prototype.hasOwnProperty.call(a, k) && a[k] !== null && a[k] !== undefined) {
        node.setAttribute(k, a[k]);
      }
    }
    return node;
  }

  function txt(x, y, s, o) {
    o = o || {};
    var t = el("text", {
      x: x, y: y,
      fill: o.fill || MUTED,
      "text-anchor": o.anchor || "start",
      "font-size": o.size || 10.5,
      "letter-spacing": o.spacing || "0.03em",
      "font-weight": o.weight || 400
    });
    t.textContent = s;
    return t;
  }

  function isNum(v) { return typeof v === "number" && isFinite(v); }

  function fx(v, d) {
    if (!isNum(v)) return "n/a";
    return Number(v).toFixed(d === undefined ? 3 : d);
  }

  function fp(v) {
    if (!isNum(v)) return "n/a";
    if (v < 0.0001) return "<0.0001";
    return Number(v).toFixed(4);
  }

  function px(v, lo, hi, x0, x1) { return x0 + ((v - lo) / (hi - lo)) * (x1 - x0); }

  function hnode(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function verdictOf(r, baseline, better) {
    var status = String(r.status || "");
    if (/NOT_RUN/.test(status)) return "not run";
    if (/INVALID/i.test(status)) return "invalid, no verdict";
    if (!isNum(r.delta)) return "not applicable";
    var orient = better === "higher" ? -r.delta : r.delta;
    if (orient >= r.floor) {
      return /pass/.test(status) ? "passes, unconfirmed" : "worse than " + baseline;
    }
    if (orient <= -r.floor) {
      return /pass/.test(status) ? "passes, unconfirmed" : "better, interval includes zero";
    }
    return "smaller than the minimum effect";
  }

  /* Styles */
  var CSS = [
    ".figure.is-plain{border:0;background:transparent;padding:0;margin:clamp(30px,4vh,44px) 0}",
    ".fig-body .data-card{margin:0;background:#0c0c0e;border:1px solid rgba(255,255,255,0.09)}",
    ".fig-body .table-card{background:#0c0c0e;border:1px solid rgba(255,255,255,0.09)}",
    ".fig-body .data-card .card-head{align-items:center;margin-bottom:clamp(20px,2.2vh,26px)}",
    ".fx-head-l{display:flex;align-items:center;gap:14px;min-width:0}",
    ".fx-map{display:block;width:100%;height:auto}",
    ".fx-map text{font-family:var(--sans)}",
    ".fx-map text.m{font-family:var(--mono)}",
    ".fx-map .fx-box{fill:rgba(255,255,255,0.05);stroke:rgba(255,255,255,0.11);stroke-width:1}",
    ".fx-map .fx-box.is-dash{fill:rgba(217,165,82,0.06);stroke:rgba(217,165,82,0.42);stroke-dasharray:5 4}",
    ".fx-map .fx-zone{fill:rgba(255,255,255,0.022);stroke:rgba(255,255,255,0.12);stroke-width:1}",
    ".fx-map .fx-link{fill:none;stroke:rgba(255,255,255,0.26);stroke-width:1.2}",
    ".fx-map .fx-link-dash{fill:none;stroke:rgba(217,165,82,0.6);stroke-width:1.2;stroke-dasharray:5 4}",
    ".fig-body .fx{display:grid;gap:clamp(10px,1.2vw,14px)}",
    ".fig-body .fx-flow{display:flex;align-items:stretch}",
    ".fig-body .fx-card{flex:1 1 0;min-width:0;display:flex;flex-direction:column;padding:clamp(16px,1.7vw,21px);border:1px solid rgba(255,255,255,0.1);border-radius:12px;background:rgba(255,255,255,0.038)}",
    ".fig-body .fx-card .k{font-family:var(--mono);font-size:11px;letter-spacing:1px;text-transform:uppercase;color:#8b8882}",
    ".fig-body .fx-card .big{display:block;margin-top:14px;font-size:clamp(24px,2.3vw,31px);font-weight:500;letter-spacing:-0.03em;line-height:1;color:#f3f1ed;font-variant-numeric:tabular-nums}",
    ".fig-body .fx-card .lb{display:block;margin-top:10px;font-size:13.5px;line-height:1.5;color:#a8a5a0}",
    ".fig-body .fx-card b{display:block;margin-top:9px;font-size:16px;font-weight:600;letter-spacing:-0.01em;line-height:1.3;color:#eeece7}",
    ".fig-body .fx-card.is-key{border-color:rgba(217,165,82,0.4);background:rgba(217,165,82,0.07)}",
    ".fig-body .fx-card.is-key .k{color:#c99b53}",
    ".fig-body .fx-arrow{flex:0 0 34px;display:flex;align-items:center;justify-content:center;color:rgba(217,165,82,0.55)}",
    ".fig-body .fx-arrow svg{width:12px;height:12px}",
    ".fig-body .fx-label{margin:24px 0 12px;font-family:var(--mono);font-size:11px;letter-spacing:1px;text-transform:uppercase;color:#8b8882}",
    ".fig-body .fx-pairs{display:grid;grid-template-columns:1fr 1fr;gap:clamp(10px,1.2vw,14px)}",
    ".fig-body .fx-group{padding:clamp(16px,1.7vw,21px);border:1px solid rgba(255,255,255,0.1);border-radius:12px;background:rgba(255,255,255,0.038)}",
    ".fig-body .fx-group h4{margin:0 0 6px;font-family:var(--mono);font-size:11px;letter-spacing:1px;text-transform:uppercase;color:#8b8882;font-weight:400}",
    ".fig-body .fx-line{display:flex;justify-content:space-between;align-items:baseline;gap:14px;padding:11px 0;border-top:1px solid rgba(255,255,255,0.08)}",
    ".fig-body .fx-group h4+.fx-line{border-top:0;padding-top:2px}",
    ".fig-body .fx-line .nm{font-size:14.5px;line-height:1.4;color:#d8d5ce}",
    ".fig-body .fx-line .st{font-family:var(--mono);font-size:11px;letter-spacing:1px;text-transform:uppercase;color:#94918a;white-space:nowrap}",
    ".fig-body .fx-line.is-off .nm{color:#7d7a74;text-decoration:line-through}",
    ".fig-body .fx-entry{display:grid;grid-template-columns:38px 200px minmax(0,1fr);gap:16px;align-items:baseline;padding:15px 0;border-top:1px solid rgba(255,255,255,0.08)}",
    ".fig-body .fx-entry:first-child{border-top:0;padding-top:0}",
    ".fig-body .fx-entry .n{font-family:var(--mono);font-size:11px;letter-spacing:1px;color:#c99b53}",
    ".fig-body .fx-entry .nm{font-size:15.5px;font-weight:500;color:#eeece7}",
    ".fig-body .fx-entry .st{font-size:14.5px;line-height:1.55;color:#a8a5a0}",
    ".figdata{margin-top:18px;border-top:1px solid rgba(255,255,255,0.09);padding-top:11px}",
    ".figdata>summary{cursor:pointer;font-family:var(--mono);font-size:11px;letter-spacing:1px;text-transform:uppercase;color:#8b8882;list-style:none;outline:none;width:fit-content}",
    ".figdata>summary::-webkit-details-marker{display:none}",
    ".figdata>summary::before{content:'+ '}",
    ".figdata[open]>summary::before{content:'\\2212 '}",
    ".figdata>summary:hover,.figdata>summary:focus-visible{color:#f0c47c}",
    ".figdata .scroll{overflow-x:auto;margin-top:10px}",
    ".figdata table{width:100%;border-collapse:collapse;font-size:12.5px;min-width:420px}",
    ".figdata th,.figdata td{padding:7px 12px;border-bottom:1px solid rgba(255,255,255,0.07);text-align:left;color:#d3d0c9;vertical-align:top}",
    ".figdata th{font-family:var(--mono);font-size:11px;letter-spacing:1px;text-transform:uppercase;color:#8b8882;font-weight:400;white-space:nowrap}",
    ".figdata td.n,.figdata th.n{text-align:right;font-family:var(--mono);font-size:11px;white-space:nowrap}",
    ".scorebox{margin-top:22px;padding:clamp(20px,2.2vw,26px);background:#0c0c0e;border:1px solid rgba(255,255,255,0.09);border-radius:14px}",
    ".scorebox h3{margin:0 0 12px;font-family:var(--mono);font-size:11px;letter-spacing:2px;text-transform:uppercase;color:#d9a552;font-weight:400}",
    ".paper-body .scorebox p{margin:0 0 10px;font-size:14px;line-height:1.7;color:#d8d5ce;max-width:none}",
    ".scorebox table{width:100%;border-collapse:collapse;margin:12px 0 4px;font-family:var(--mono);font-size:11px}",
    ".scorebox th,.scorebox td{padding:5px 8px;border-bottom:1px solid rgba(255,255,255,0.07);text-align:left;color:#d3d0c9;font-weight:400}",
    ".scorebox th{color:#94918a;font-size:11px;letter-spacing:1px;text-transform:uppercase}",
    ".chartscroll{overflow-x:auto;overflow-y:hidden}",
    ".chartscroll::-webkit-scrollbar{height:5px}",
    ".chartscroll::-webkit-scrollbar-thumb{background:rgba(255,255,255,0.16);border-radius:3px}",
    "@media (max-width:760px){.fig-body .fx-flow{flex-direction:column}.fig-body .fx-arrow{flex:0 0 22px}.fig-body .fx-arrow svg{transform:rotate(90deg)}.fig-body .fx-pairs{grid-template-columns:1fr}.fig-body .fx-entry{grid-template-columns:30px minmax(0,1fr);gap:4px 12px}.fig-body .fx-entry .st{grid-column:2}}",
    "@media (prefers-reduced-motion:no-preference){.figdata>summary{transition:color .2s}}"
  ].join("");

  function injectCSS() {
    if (document.getElementById("figure-kit")) return;
    var s = document.createElement("style");
    s.id = "figure-kit";
    s.textContent = CSS;
    document.head.appendChild(s);
  }

  /* Framing */
  function svgFrame(w, h, alt, minWidth) {
    var svg = el("svg", {
      viewBox: "0 0 " + w + " " + h,
      role: "img",
      "aria-label": alt,
      preserveAspectRatio: "xMidYMid meet"
    });
    if (minWidth) svg.style.minWidth = minWidth + "px";
    return svg;
  }

  function wrapScroll(svg) {
    var box = hnode("div", "chartscroll");
    box.appendChild(svg);
    return box;
  }

  function xAxis(svg, spec) {
    var m = spec.m;
    spec.ticks.forEach(function (v) {
      var x = px(v, spec.xMin, spec.xMax, m.l, spec.w - m.r);
      svg.appendChild(el("line", { x1: x, x2: x, y1: m.t, y2: spec.h - m.b, stroke: GRID }));
      svg.appendChild(txt(x, spec.h - m.b + 18, spec.tickFormat(v), { anchor: "middle", fill: DIM, size: 10.5 }));
    });
    svg.appendChild(el("line", {
      x1: m.l, x2: spec.w - m.r, y1: spec.h - m.b, y2: spec.h - m.b, stroke: RULE
    }));
    if (spec.xTitle) {
      svg.appendChild(txt(m.l, spec.h - 8, spec.xTitle, { fill: MUTED, size: 10, spacing: "0.08em" }));
    }
  }

  function tableHTML(spec) {
    var wrap = hnode("div", "scroll");
    var t = hnode("table");
    var thead = hnode("thead");
    var tr = hnode("tr");
    spec.head.forEach(function (cell, i) {
      tr.appendChild(hnode("th", i > 0 ? "n" : "", cell));
    });
    thead.appendChild(tr);
    t.appendChild(thead);
    var tb = hnode("tbody");
    spec.rows.forEach(function (row) {
      var r = hnode("tr");
      row.forEach(function (cell, i) {
        r.appendChild(hnode("td", i > 0 ? "n" : "", cell));
      });
      tb.appendChild(r);
    });
    t.appendChild(tb);
    wrap.appendChild(t);
    return wrap;
  }

  function num(v) {
    if (!isNum(v)) return "n/a";
    return Math.round(v).toLocaleString("en-US");
  }

  /* One figure: the Data page card with a header and a body. */
  function figureCard(title, unit, body) {
    var card = hnode("div", "data-card");
    var head = hnode("div", "card-head");
    var left = hnode("div", "fx-head-l");
    left.appendChild(hnode("span", "card-title", title));
    head.appendChild(left);
    if (unit) head.appendChild(hnode("span", "card-unit", unit));
    card.appendChild(head);
    card.appendChild(body);
    return card;
  }

  function fxCard(kicker, big, label, opts) {
    opts = opts || {};
    var c = hnode("div", "fx-card" + (opts.key ? " is-key" : "") + (opts.mute ? " is-mute" : ""));
    c.appendChild(hnode("span", "k", kicker || ""));
    if (big !== null && big !== undefined) c.appendChild(hnode("span", "big", String(big)));
    if (opts.title) c.appendChild(hnode("b", null, opts.title));
    if (label) c.appendChild(hnode("span", "lb", label));
    return c;
  }

  function fxArrow() {
    var a = hnode("div", "fx-arrow");
    a.innerHTML = '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M1.5 6h8M6.5 2.6 10 6l-3.5 3.4" fill="none" stroke="currentColor" stroke-width="1.1" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    return a;
  }

  function fxFlow(cards) {
    var row = hnode("div", "fx-flow");
    cards.forEach(function (c, i) {
      if (i) row.appendChild(fxArrow());
      row.appendChild(c);
    });
    return row;
  }

  /* Diagram kit */
  /* One drawing language: titled box, zone, solid data arrow, dashed external arrow. */
  function mapKit(viewBox, alt, tag) {
    var svg = el("svg", { viewBox: viewBox, class: "fx-map", role: "img", "aria-label": alt });
    svg.style.minWidth = "700px";
    var defs = el("defs");
    [["fxhead-" + tag, "rgba(255,255,255,0.34)"], ["fxheadgold-" + tag, "rgba(217,165,82,0.7)"]].forEach(function (d) {
      var mk = el("marker", { id: d[0], viewBox: "0 0 8 8", refX: "7", refY: "4", markerWidth: "7", markerHeight: "7", orient: "auto" });
      mk.appendChild(el("path", { d: "M0 0 L8 4 L0 8 Z", fill: d[1] }));
      defs.appendChild(mk);
    });
    svg.appendChild(defs);

    function label(x, y, text, o) {
      o = o || {};
      var t = el("text", {
        x: x, y: y,
        "font-size": o.size || 12.5,
        "font-weight": o.weight || 400,
        fill: o.fill || "#a8a5a0",
        "letter-spacing": o.spacing || "0"
      });
      if (o.mono) t.setAttribute("class", "m");
      t.textContent = text;
      svg.appendChild(t);
      return t;
    }

    function box(x, y, w, h, title, lines, opts) {
      opts = opts || {};
      var g = el("g");
      g.appendChild(el("rect", { x: x, y: y, width: w, height: h, rx: 9, class: opts.zone ? "fx-zone" : (opts.dash ? "fx-box is-dash" : "fx-box") }));
      if (opts.zone) { svg.appendChild(g); return g; }
      g.appendChild(label(x + 18, y + 30, title, { size: 15.5, weight: 600, fill: "#f0efec", spacing: "-0.01em" }));
      lines.forEach(function (line, i) {
        g.appendChild(label(x + 18, y + 52 + i * 18, line, { size: 12.5 }));
      });
      svg.appendChild(g);
      return g;
    }

    function link(d, dashed) {
      svg.appendChild(el("path", {
        d: d,
        class: dashed ? "fx-link-dash" : "fx-link",
        "marker-end": "url(#" + (dashed ? "fxheadgold-" : "fxhead-") + tag + ")"
      }));
    }

    var wrap = hnode("div", "chartscroll");
    wrap.style.paddingBottom = "4px";
    wrap.appendChild(svg);
    return { svg: svg, wrap: wrap, label: label, box: box, link: link };
  }

  /* F1 flow */
  function pipeline(s) {
    var m = s.meta;
    var alt = "System map. The text passes into one training run, which holds the tokenizer and the language model, and comes out as two scores: boundary F1 against the key, and bits per character on held-out text. The human key reaches the boundary score only, by a scoring path outside the run.";
    var k = mapKit("0 40 940 344", alt, "a");

    k.box(246, 52, 266, 232, null, [], { zone: true });
    k.label(266, 78, "One training run", { size: 11, fill: "#8b8882", spacing: "0.16em" });

    k.box(16, 126, 180, 84, "The text", [num(m.corpus_words) + " words", num(m.train_docs) + " documents"]);
    k.box(16, 286, 180, 84, "Human key", [num(m.key_words) + " words"], { dash: true });
    k.box(266, 92, 226, 72, "Tokenizer", [num(m.vocab_pieces) + " pieces"]);
    k.box(266, 180, 226, 72, "Language model", [m.epochs + " epochs, " + m.seeds + " seeds"]);
    k.box(584, 92, 280, 72, "Boundary F1", ["against the key"]);
    k.box(584, 180, 280, 72, "Bits per character", ["on " + num(m.test_docs) + " documents"]);

    k.link("M196 168 H240");
    k.link("M512 128 H574");
    k.link("M512 216 H574");
    k.link("M196 328 H898 V128 H868", true);
    k.label(414, 318, "scoring only", { mono: true, fill: "rgba(217,165,82,0.85)", size: 11 });

    return { body: figureCard("One run, from text to two scores", "system map", k.wrap), alt: alt, table: null };
  }

  /* F2 split */
  function splitDemo(s) {
    var ex = s.example;
    var rows = [["Human key", ex.key_split.join(" | "), "printed"]];
    var keyJoin = ex.key_split.join("|");
    ex.systems.forEach(function (sys) {
      rows.push([sys.name, sys.pieces.join(" | "), sys.pieces.join("|") === keyJoin ? "same seam" : "cuts the stem"]);
    });
    var card = hnode("div", "table-card");
    var t = hnode("table");
    t.appendChild(hnode("caption", null, "The key's printed split of one word, and what three systems stored for it."));
    var thead = hnode("thead");
    var hr = hnode("tr");
    ["Source", "Split", "Verdict"].forEach(function (h, i) { hr.appendChild(hnode("th", i ? "num" : "", h)); });
    thead.appendChild(hr);
    t.appendChild(thead);
    var tb = hnode("tbody");
    rows.forEach(function (row, ri) {
      var tr = hnode("tr", ri === 0 ? "is-key" : "");
      row.forEach(function (cell, i) {
        var td = hnode("td", i ? "num" : "", cell);
        if (i) td.setAttribute("data-label", ["", "Split", "Verdict"][i]);
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
    t.appendChild(tb);
    card.appendChild(t);
    return {
      body: card,
      alt: "One word, asamihk, cut four ways: the printed key split, then what BPE, Unigram and Morfessor produce.",
      table: null
    };
  }

  /* F3 split */
  function dataSplit(s) {
    var m = s.meta;
    var body = hnode("div");
    body.style.display = "grid";
    body.style.gap = "0";

    function group(title, rows) {
      body.appendChild(hnode("p", "fx-label", title));
      var bars = hnode("div", "hbars");
      var max = Math.max.apply(null, rows.map(function (r) { return r.value; }));
      rows.forEach(function (r) {
        var line = hnode("div", "hbar");
        line.appendChild(hnode("span", "hbar-label", r.label));
        var track = hnode("span", "hbar-track");
        var fill = hnode("span", "hbar-fill" + (r.accent ? " is-accent" : ""));
        fill.style.width = (100 * r.value / max) + "%";
        track.appendChild(fill);
        line.appendChild(track);
        line.appendChild(hnode("span", "hbar-value", num(r.value)));
        bars.appendChild(line);
      });
      body.appendChild(bars);
    }

    group("Documents", [
      { label: "Training", value: m.train_docs },
      { label: "Test", value: m.test_docs, accent: true },
      { label: "Dropped", value: m.removed_docs }
    ]);
    group("Sentences", [
      { label: "Training", value: m.train_sentences },
      { label: "Test", value: m.test_sentences, accent: true },
      { label: "Dropped", value: m.removed_sentences }
    ]);

    return {
      body: figureCard("How the text is divided", "documents and sentences", body),
      alt: "Bars for the documents and the sentences on each side of the split, with the dropped test documents counted separately.",
      table: null
    };
  }

  /* F5 setup */
  function setup(s) {
    var m = s.meta;
    var alt = "Training setup map. The text passes into one training run, which holds the model and the schedule. The run produces a model of " + num(m.params_small) + " or " + num(m.params_large) + " parameters, scored on held-out text that shares no document with training. A tuning path outside the run, on development text only, sets width and dropout.";
    var k = mapKit("0 44 940 340", alt, "b");

    k.box(246, 56, 266, 210, null, [], { zone: true });
    k.label(266, 76, "One training run", { size: 11, fill: "#8b8882", spacing: "2px" });

    k.box(16, 119, 180, 84, "The text", [num(m.corpus_words) + " words", "one fixed order"]);
    k.box(266, 84, 226, 88, "The model", [m.layers + " layers, " + m.heads + " heads", m.context + " pieces, " + num(m.vocab_pieces) + " vocabulary"]);
    k.box(266, 182, 226, 72, "The schedule", [m.epochs + " epochs, " + m.seeds + " seeds"]);
    k.box(560, 84, 364, 88, "Held-out text", [num(m.test_docs) + " documents", "no shared documents"]);
    k.box(560, 182, 364, 88, "Model size", [num(m.params_small) + " or " + num(m.params_large), "parameters, by width"]);
    k.box(16, 290, 180, 88, "Tuning", [m.tuning_grid + " settings, " + m.tuning_configs + " runs", "development text only"], { dash: true });

    k.link("M196 161 H240");
    k.link("M512 128 H550");
    k.link("M512 226 H550");
    k.link("M196 334 H500 V272", true);
    k.label(250, 327, "width and dropout only", { mono: true, fill: "rgba(217,165,82,0.85)", size: 11 });

    return { body: figureCard("The training setup", "system map", k.wrap), alt: alt, table: null };
  }

  /* F6 gates */
  function validation(s) {
    var m = s.meta;
    var list = hnode("div", "fx-ledger");
    [
      ["Ten seeds", "The same seed list for every system."],
      ["A paired test", "Compared seed by seed."],
      ["A minimum effect", fx(m.floor_bits, 2) + " bits, " + fx(m.floor_key, 2) + " F1 on the key, " + fx(m.floor_e32, 2) + " in the follow-up."],
      ["A correction", m.holm_e31 + " comparisons in the main block, " + m.holm_e32 + " in the follow-up."],
      ["An interval without zero", "Resampled by word on the key, by document on the text."]
    ].forEach(function (g, i) {
      var line = hnode("div", "fx-entry");
      line.appendChild(hnode("span", "n", "0" + (i + 1)));
      line.appendChild(hnode("span", "nm", g[0]));
      line.appendChild(hnode("span", "st", g[1]));
      list.appendChild(line);
    });
    return {
      body: figureCard("How a result is counted", "five gates", list),
      alt: "Five numbered gates: ten seeds, a paired test, a minimum effect, a correction for many comparisons, and an interval that excludes zero.",
      table: null
    };
  }

  /* R1 scatter */
  function scatter(s) {
    var W = 900, H = 430, m = { t: 34, r: 24, b: 62, l: 64 };
    var pts = s.systems.filter(function (x) { return isNum(x.f1) && isNum(x.bpc); });
    var ys = pts.map(function (x) { return x.bpc; });
    var yMin = Math.floor((Math.min.apply(null, ys) - 0.06) * 10) / 10;
    var yMax = Math.ceil((Math.max.apply(null, ys) + 0.06) * 10) / 10;
    var alt = "Scatter plot. Boundary F1 against the human key on the horizontal axis, bits per character on the vertical axis, one labelled point per system. The points do not line up.";
    var svg = svgFrame(W, H, alt, 900);
    var iw = W - m.l - m.r, ih = H - m.t - m.b;
    var x = function (v) { return px(v, 0, 1, m.l, W - m.r); };
    var y = function (v) { return m.t + ih - px(v, yMin, yMax, 0, ih); };

    for (var i = 0; i <= 5; i++) {
      var gy = y(yMin + (yMax - yMin) * i / 5);
      svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: gy, y2: gy, stroke: GRID }));
      svg.appendChild(txt(m.l - 10, gy + 3.5, fx(yMin + (yMax - yMin) * i / 5, 2), { anchor: "end", fill: DIM }));
    }
    [0, 0.25, 0.5, 0.75, 1].forEach(function (v) {
      svg.appendChild(el("line", { x1: x(v), x2: x(v), y1: m.t, y2: m.t + ih, stroke: GRID }));
      svg.appendChild(txt(x(v), m.t + ih + 18, fx(v, 2), { anchor: "middle", fill: DIM }));
    });
    svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: m.t + ih, y2: m.t + ih, stroke: RULE }));
    svg.appendChild(txt(m.l, H - 14, "BOUNDARY F1 AGAINST THE KEY (0 TO 1, HIGHER IS BETTER)", { fill: MUTED, size: 10, spacing: "0.09em" }));
    svg.appendChild(txt(m.l - 10, 18, "BITS PER CHARACTER (LOWER IS BETTER)", { anchor: "start", fill: MUTED, size: 10, spacing: "0.09em" }));

    function marker(cx, cy, kind, fill) {
      if (kind === "square") return el("rect", { x: cx - 5, y: cy - 5, width: 10, height: 10, fill: fill });
      if (kind === "triangle") return el("path", { d: "M" + cx + " " + (cy - 6) + " L" + (cx + 6) + " " + (cy + 5) + " L" + (cx - 6) + " " + (cy + 5) + " Z", fill: fill });
      if (kind === "diamond") return el("path", { d: "M" + cx + " " + (cy - 6) + " L" + (cx + 6) + " " + cy + " L" + cx + " " + (cy + 6) + " L" + (cx - 6) + " " + cy + " Z", fill: fill });
      if (kind === "cross") return el("path", { d: "M" + (cx - 5) + " " + (cy - 5) + " L" + (cx + 5) + " " + (cy + 5) + " M" + (cx + 5) + " " + (cy - 5) + " L" + (cx - 5) + " " + (cy + 5), stroke: fill, "stroke-width": 2 });
      return el("circle", { cx: cx, cy: cy, r: 5.5, fill: fill });
    }

    var kinds = { bpe: "square", morph_bpe: "triangle", morfessor: "diamond", unigram: "circle", bpe_dropout: "cross", samds: "circle", unigram_sample: "circle" };
    var colours = { bpe: BASE, morph_bpe: GREEN, morfessor: ACCENT, unigram: CREAM, bpe_dropout: BLUE, samds: CREAM, unigram_sample: CREAM };
    var labelSide = { bpe: "left", morph_bpe: "right", morfessor: "right", unigram: "right", bpe_dropout: "right", samds: "right", unigram_sample: "right" };
    var taken = [];
    pts.forEach(function (p) {
      var cx = x(p.f1), cy = y(p.bpc);
      svg.appendChild(el("line", { x1: cx, x2: cx, y1: cy, y2: m.t + ih, stroke: "rgba(255,255,255,0.06)" }));
      svg.appendChild(marker(cx, cy, kinds[p.id] || "circle", colours[p.id] || CREAM));
      var left = labelSide[p.id] === "left";
      /* Nudge a label clear of any label already placed on the same side. */
      var ly = cy + 3.5;
      for (var n = 0; n < 14; n++) {
        var clash = false;
        for (var q = 0; q < taken.length; q++) {
          if (taken[q].side === left && Math.abs(taken[q].y - ly) < 12) { clash = true; break; }
        }
        if (!clash) break;
        ly += 12;
      }
      taken.push({ side: left, y: ly });
      svg.appendChild(txt(cx + (left ? -10 : 10), ly, NAMES[p.id] + " " + fx(p.bpc, 2),
        { anchor: left ? "end" : "start", fill: INK, size: 10.5 }));
    });
    svg.appendChild(txt(W - m.r, 18, "THE TWO SCORES DO NOT MOVE TOGETHER",
      { anchor: "end", fill: ACCENT, size: 10, spacing: "0.12em" }));

    return {
      body: wrapScroll(svg),
      table: {
        head: ["System", "Key F1, all " + s.meta.key_words, "Bits per character"],
        rows: pts.map(function (p) { return [NAMES[p.id], fx(p.f1, 4), fx(p.bpc, 4)]; })
          .concat([["The analyser (FST)", fx(s.systems[0].f1, 4), "not run"]])
      }
    };
  }

  /* R2 bars */
  function neuralBars(s) {
    var rows = s.neural.slice();
    var W = 900, rowH = 46, m = { t: 46, r: 96, b: 58, l: 238 };
    var H = rows.length * rowH + m.t + m.b;
    var vals = rows.map(function (r) { return r.delta; });
    var xMin = Math.min.apply(null, vals.concat([-0.03])) - 0.01;
    var xMax = Math.max.apply(null, vals) + 0.04;
    var alt = "Horizontal bars of each system's difference from BPE in bits per character, with intervals and a zero line. Every alternative is at or above zero.";
    var svg = svgFrame(W, H, alt, 900);
    var x = function (v) { return px(v, xMin, xMax, m.l, W - m.r); };
    var ih = rows.length * rowH;

    var band0 = x(-s.meta.floor_bits), band1 = x(s.meta.floor_bits);
    svg.appendChild(el("rect", { x: band0, y: m.t - 8, width: band1 - band0, height: ih + 8, fill: BAND }));
    svg.appendChild(txt((band0 + band1) / 2, m.t - 14, "MINIMUM EFFECT", { anchor: "middle", fill: ACCENT, size: 10, spacing: "0.12em" }));

    [ -0.0, 0.1, 0.2, 0.3, 0.4, 0.5 ].forEach(function (v) {
      if (v < xMin || v > xMax) return;
      svg.appendChild(el("line", { x1: x(v), x2: x(v), y1: m.t - 8, y2: m.t + ih, stroke: GRID }));
      svg.appendChild(txt(x(v), m.t + ih + 18, fx(v, 1), { anchor: "middle", fill: DIM }));
    });
    svg.appendChild(el("line", { x1: x(0), x2: x(0), y1: m.t - 8, y2: m.t + ih, stroke: RULE }));
    svg.appendChild(txt(x(0), m.t + ih + 36, "SAME AS BPE", { anchor: "middle", fill: MUTED, size: 10, spacing: "0.1em" }));
    svg.appendChild(txt(m.l, H - 8, "DIFFERENCE FROM BPE IN BITS PER CHARACTER (POSITIVE IS WORSE, LOWER IS BETTER)", { fill: MUTED, size: 9.5, spacing: "0.08em" }));

    rows.forEach(function (r, i) {
      var cy = m.t + rowH * i + rowH / 2;
      svg.appendChild(txt(m.l - 12, cy + 4, NAMES[r.arm], { anchor: "end", fill: INK, size: 11.5 }));
      var x0 = Math.min(x(0), x(r.delta)), x1 = Math.max(x(0), x(r.delta));
      svg.appendChild(el("rect", { x: x0, y: cy - 8, width: Math.max(1.5, x1 - x0), height: 16, fill: r.delta >= 0 ? RED : GREEN, opacity: 0.85 }));
      if (r.ci) {
        var c0 = x(r.ci[0]), c1 = x(r.ci[1]);
        svg.appendChild(el("line", { x1: c0, x2: c1, y1: cy, y2: cy, stroke: INK, "stroke-width": 1.4 }));
        svg.appendChild(el("line", { x1: c0, x2: c0, y1: cy - 6, y2: cy + 6, stroke: INK, "stroke-width": 1.4 }));
        svg.appendChild(el("line", { x1: c1, x2: c1, y1: cy - 6, y2: cy + 6, stroke: INK, "stroke-width": 1.4 }));
      }
      svg.appendChild(txt(W - m.r + 10, cy + 4, (r.delta >= 0 ? "+" : "") + fx(r.delta, 4), { fill: INK, size: 11 }));
    });

    return {
      body: wrapScroll(svg),
      table: {
        head: ["System", "Bits per character", "Difference from BPE", "Interval", "Corrected p", "Verdict"],
        rows: rows.map(function (r) {
          return [NAMES[r.arm], fx(r.mean, 4), (r.delta >= 0 ? "+" : "") + fx(r.delta, 4),
            r.ci ? fx(r.ci[0], 4) + " to " + fx(r.ci[1], 4) : "no interval",
            fp(r.p_corrected), verdictOf(r, "BPE", "lower")];
        })
      }
    };
  }

  /* R3 key */
  function keyBars(s) {
    var fst = s.systems[0];
    var arms = s.systems.filter(function (x) { return x.id !== "fst"; })
      .slice().sort(function (a, b) { return b.f1 - a.f1; });
    var rows = [
      { label: "The analyser, words it reads", value: fst.f1, lo: fst.f1_ci[0], hi: fst.f1_ci[1],
        display: fx(fst.f1, 3) + " on " + fst.analysed + " of " + s.meta.key_words, kind: "fst" },
      { label: "The analyser, unread words as misses", value: fst.f1_penalised, lo: fst.f1_penalised_ci[0], hi: fst.f1_penalised_ci[1],
        display: fx(fst.f1_penalised, 3), kind: "fst" }
    ].concat(arms.map(function (a) {
      return { label: NAMES[a.id], value: a.f1, lo: a.f1_ci[0], hi: a.f1_ci[1],
        display: fx(a.f1, 3), kind: a.id === "bpe" ? "bpe" : "arm",
        ind: a.f1_independent, unseen: a.f1_unseen };
    }));

    var W = 900, rowH = 40, m = { t: 52, r: 226, b: 58, l: 238 };
    var H = rows.length * rowH + m.t + m.b;
    var alt = "Bars of key F1 for every system, with intervals and subset markers. The analyser is far ahead of every learned system; the learned systems sit between 0.25 and 0.36.";
    var svg = svgFrame(W, H, alt, 900);
    var x = function (v) { return px(v, 0, 1, m.l, W - m.r); };
    var ih = rows.length * rowH;

    [0, 0.25, 0.5, 0.75, 1].forEach(function (v) {
      svg.appendChild(el("line", { x1: x(v), x2: x(v), y1: m.t - 10, y2: m.t + ih, stroke: GRID }));
      svg.appendChild(txt(x(v), m.t + ih + 18, fx(v, 2), { anchor: "middle", fill: DIM }));
    });
    svg.appendChild(el("line", { x1: m.l, x2: m.l, y1: m.t - 10, y2: m.t + ih, stroke: RULE }));

    svg.appendChild(el("rect", { x: x(0.88), y: m.t - 26, width: 8, height: 8, fill: BASE }));
    svg.appendChild(txt(x(0.88) + 14, m.t - 19, "INTERVAL", { fill: MUTED, size: 10, spacing: "0.1em" }));
    svg.appendChild(el("line", { x1: x(0.88) + 86, x2: x(0.88) + 100, y1: m.t - 22, y2: m.t - 22, stroke: INK, "stroke-width": 2 }));
    svg.appendChild(txt(x(0.88) + 106, m.t - 19, "SUBSET MARKERS", { fill: MUTED, size: 10, spacing: "0.1em" }));

    rows.forEach(function (r, i) {
      var cy = m.t + rowH * i + rowH / 2;
      var fill = r.kind === "fst" ? BASE : (r.kind === "bpe" ? "rgba(222,216,201,0.35)" : CREAM);
      svg.appendChild(txt(m.l - 12, cy + 4, r.label, { anchor: "end", fill: r.kind === "fst" ? BASE : INK, size: 11.5 }));
      svg.appendChild(el("rect", { x: x(0), y: cy - 7, width: Math.max(1, x(r.value)), height: 14, fill: fill }));
      svg.appendChild(el("line", { x1: x(r.lo), x2: x(r.hi), y1: cy, y2: cy, stroke: "rgba(12,11,9,0.65)", "stroke-width": 1.6 }));
      svg.appendChild(el("line", { x1: x(r.lo), x2: x(r.lo), y1: cy - 5, y2: cy + 5, stroke: "rgba(12,11,9,0.65)", "stroke-width": 1.6 }));
      svg.appendChild(el("line", { x1: x(r.hi), x2: x(r.hi), y1: cy - 5, y2: cy + 5, stroke: "rgba(12,11,9,0.65)", "stroke-width": 1.6 }));
      if (isNum(r.ind)) {
        svg.appendChild(el("circle", { cx: x(r.ind), cy: cy, r: 3.2, fill: INK }));
        svg.appendChild(el("rect", { x: x(r.unseen) - 3.2, y: cy - 7.4, width: 6.4, height: 6.4, fill: "none", stroke: INK, "stroke-width": 1.3 }));
      }
      svg.appendChild(txt(W - m.r + 12, cy + 4, r.display, { fill: INK, size: 10.5 }));
    });
    svg.appendChild(txt(m.l, H - 8, "BOUNDARY F1 (0 TO 1, HIGHER IS BETTER)", { fill: MUTED, size: 9.5, spacing: "0.08em" }));

    return {
      body: wrapScroll(svg),
      table: {
        head: ["System", "All " + s.meta.key_words, "Independent " + s.meta.independent_words, "Unseen " + s.meta.unseen_words, "Coverage"],
        rows: [
          ["The analyser, words it reads", fx(fst.f1, 4), fx(fst.f1_independent, 4), fx(fst.f1_unseen, 4), fx(fst.coverage, 4)],
          ["The analyser, unread words as misses", fx(fst.f1_penalised, 4), fx(fst.f1_independent_penalised, 4), fx(fst.f1_unseen_penalised, 4), "1.0000"]
        ].concat(arms.map(function (a) {
          return [NAMES[a.id], fx(a.f1, 4), fx(a.f1_independent, 4), fx(a.f1_unseen, 4), fx(a.coverage, 4)];
        }))
      }
    };
  }

  /* R4 gate */
  function gateFig(s) {
    var fst = s.systems[0];
    var W = 900, H = 322;
    var alt = "Two panels. A bar shows the analyser reads 315 of 463 key words; three bars compare its scores with unread words counted as misses against the 0.95 gate.";
    var svg = svgFrame(W, H, alt, 900);
    var m = { l: 22, r: 22 };
    var sTop = 26, sH = 46;
    var total = fst.analysed + fst.unanalysed;
    var wRead = (fst.analysed / total) * (W - m.l - m.r);
    svg.appendChild(txt(m.l, 16, "WORDS THE ANALYSER CAN READ, OF " + total, { fill: MUTED, size: 9.5, spacing: "0.1em" }));
    svg.appendChild(el("rect", { x: m.l, y: sTop, width: wRead, height: sH, fill: BASE }));
    svg.appendChild(el("rect", { x: m.l + wRead, y: sTop, width: (W - m.l - m.r) - wRead, height: sH, fill: "rgba(255,255,255,0.06)", stroke: "rgba(255,255,255,0.16)", "stroke-dasharray": "4 3" }));
    svg.appendChild(txt(m.l + 12, sTop + sH / 2 + 4, fst.analysed + " read", { fill: "#0b0b0c", size: 11.5 }));
    svg.appendChild(txt(m.l + wRead + 12, sTop + sH / 2 + 4, fst.unanalysed + " not read", { fill: MUTED, size: 11.5 }));
    svg.appendChild(txt(m.l, sTop + sH + 16, fx(fst.coverage, 4) + " OF KEY WORDS READ", { fill: DIM, size: 9.5, spacing: "0.08em" }));

    var rows = [
      { label: "All " + s.meta.key_words + " words", v: s.gate.fst_gate.all },
      { label: "Independent " + s.meta.independent_words, v: s.gate.fst_gate.independent },
      { label: "Unseen " + s.meta.unseen_words, v: s.gate.fst_gate.unseen }
    ];
    var gx0 = 210, gx1 = W - 120, gy = 150, rh = 42;
    var gx = function (v) { return px(v, 0, 1, gx0, gx1); };
    [0, 0.25, 0.5, 0.75, 1].forEach(function (v) {
      svg.appendChild(el("line", { x1: gx(v), x2: gx(v), y1: gy - 22, y2: gy + rh * rows.length, stroke: GRID }));
      svg.appendChild(txt(gx(v), gy + rh * rows.length + 16, fx(v, 2), { anchor: "middle", fill: DIM }));
    });
    var gateX = gx(s.gate.threshold);
    svg.appendChild(el("line", { x1: gateX, x2: gateX, y1: gy - 26, y2: gy + rh * rows.length, stroke: ACCENT, "stroke-dasharray": "5 4", "stroke-width": 1.4 }));
    svg.appendChild(txt(gateX, gy - 32, "GATE " + fx(s.gate.threshold, 2), { anchor: "middle", fill: ACCENT, size: 9.5, spacing: "0.12em" }));
    rows.forEach(function (r, i) {
      var cy = gy + rh * i + rh / 2;
      svg.appendChild(txt(gx0 - 12, cy + 4, r.label, { anchor: "end", fill: INK, size: 11 }));
      svg.appendChild(el("rect", { x: gx(0), y: cy - 8, width: Math.max(1, gx(r.v) - gx(0)), height: 16, fill: r.v >= s.gate.threshold ? GREEN : "rgba(222,216,201,0.8)" }));
      svg.appendChild(txt(gx(r.v) + 10, cy + 4, fx(r.v, 4), { fill: INK, size: 10.5 }));
    });
    svg.appendChild(txt(gx0, H - 6, "F1 WITH UNREAD WORDS COUNTED AS MISSES (0 TO 1)", { fill: MUTED, size: 9.5, spacing: "0.08em" }));

    return {
      body: wrapScroll(svg),
      table: {
        head: ["Measure", "Value"],
        rows: [
          ["Key words", String(total)],
          ["Read by the analyser", String(fst.analysed)],
          ["Not read", String(fst.unanalysed)],
          ["Coverage", fx(fst.coverage, 4)],
          ["F1, all words, misses counted", fx(s.gate.fst_gate.all, 4)],
          ["F1, independent words, misses counted", fx(s.gate.fst_gate.independent, 4)],
          ["F1, unseen words, misses counted", fx(s.gate.fst_gate.unseen, 4)],
          ["Gate", fx(s.gate.threshold, 2)],
          ["Gate passes", s.gate.gate_passes ? "yes" : "no"]
        ]
      }
    };
  }

  /* R5 strip */
  function countStrip(s) {
    var rows = s.count.filter(function (r) { return isNum(r.delta); });
    var W = 900, rowH = 36, m = { t: 48, r: 40, b: 58, l: 268 };
    var H = rows.length * rowH + m.t + m.b;
    var alt = "Dot plot of the count model's differences from its baseline, all inside a shaded minimum-effect band of plus or minus 0.02 bits per character.";
    var svg = svgFrame(W, H, alt, 900);
    var xMin = -0.03, xMax = 0.045;
    var x = function (v) { return px(v, xMin, xMax, m.l, W - m.r); };
    var ih = rows.length * rowH;
    var b0 = x(-s.meta.floor_bits), b1 = x(s.meta.floor_bits);
    svg.appendChild(el("rect", { x: b0, y: m.t - 10, width: b1 - b0, height: ih + 10, fill: BAND }));
    svg.appendChild(txt((b0 + b1) / 2, m.t - 18, "MINIMUM EFFECT", { anchor: "middle", fill: ACCENT, size: 10, spacing: "0.12em" }));
    [-0.02, 0, 0.02, 0.04].forEach(function (v) {
      svg.appendChild(el("line", { x1: x(v), x2: x(v), y1: m.t - 10, y2: m.t + ih, stroke: v === 0 ? RULE : GRID }));
      svg.appendChild(txt(x(v), m.t + ih + 18, fx(v, 2), { anchor: "middle", fill: DIM }));
    });
    svg.appendChild(txt(m.l, H - 8, "DIFFERENCE IN BITS PER CHARACTER (POSITIVE IS WORSE)", { fill: MUTED, size: 9.5, spacing: "0.08em" }));
    rows.forEach(function (r, i) {
      var cy = m.t + rowH * i + rowH / 2;
      var base = NAMES[r.base] || r.base;
      svg.appendChild(txt(m.l - 12, cy + 4, (NAMES[r.arm] || r.arm) + " vs " + base, { anchor: "end", fill: INK, size: 11 }));
      svg.appendChild(el("circle", { cx: x(r.delta), cy: cy, r: 5, fill: r.delta >= 0 ? RED : GREEN }));
      svg.appendChild(txt(x(r.delta) + (r.delta >= 0 ? 10 : -10), cy + 4, (r.delta >= 0 ? "+" : "") + fx(r.delta, 4),
        { anchor: r.delta >= 0 ? "start" : "end", fill: INK, size: 10.5 }));
    });
    return {
      body: wrapScroll(svg),
      table: {
        head: ["Comparison", "Difference", "Interval", "Corrected p", "Verdict"],
        rows: rows.map(function (r) {
          return [(NAMES[r.arm] || r.arm) + " vs " + (NAMES[r.base] || r.base),
            (r.delta >= 0 ? "+" : "") + fx(r.delta, 4),
            r.ci ? fx(r.ci[0], 4) + " to " + fx(r.ci[1], 4) : "no interval",
            fp(r.p_corrected), verdictOf(r, r.base === "bpe" ? "BPE" : "SAMDS", "lower")];
        })
      }
    };
  }

  /* R6 forest */
  function forest(s) {
    var rows = s.followup.filter(function (r) { return r.id !== "P10"; });
    var W = 900, rowH = 44, m = { t: 54, r: 120, b: 62, l: 250 };
    var H = rows.length * rowH + m.t + m.b;
    var drawn = rows.filter(function (r) { return isNum(r.delta) && !/INVALID/i.test(String(r.status)); });
    var xs = [];
    drawn.forEach(function (r) { xs.push(r.delta); if (r.ci) { xs.push(r.ci[0]); xs.push(r.ci[1]); } });
    var xMin = Math.min.apply(null, xs.concat([-s.e32.floor - 0.02])) - 0.02;
    var xMax = Math.max.apply(null, xs.concat([s.e32.floor + 0.02])) + 0.02;
    var alt = "Forest plot of the follow-up. Each row is a comparison with BPE, its difference and interval, against a zero line and the 0.09 minimum effect. Two rows sit below zero inside the minimum.";
    var svg = svgFrame(W, H, alt, 900);
    var x = function (v) { return px(v, xMin, xMax, m.l, W - m.r); };
    var ih = rows.length * rowH;
    var b0 = x(-s.e32.floor), b1 = x(s.e32.floor);
    svg.appendChild(el("rect", { x: b0, y: m.t - 12, width: b1 - b0, height: ih + 12, fill: BAND }));
    svg.appendChild(txt(b0 - 2, m.t - 20, "MINIMUM EFFECT " + fx(s.e32.floor, 2), { fill: ACCENT, size: 10, spacing: "0.1em" }));
    svg.appendChild(el("line", { x1: x(0), x2: x(0), y1: m.t - 12, y2: m.t + ih, stroke: RULE }));
    svg.appendChild(txt(x(0), m.t + ih + 20, "SAME AS BPE", { anchor: "middle", fill: MUTED, size: 10, spacing: "0.1em" }));
    [xMin, (xMin + xMax) / 2, xMax].forEach(function (v) {
      svg.appendChild(txt(x(v), m.t + ih + 38, fx(v, 2), { anchor: "middle", fill: DIM }));
    });
    svg.appendChild(txt(m.l, H - 6, "DIFFERENCE FROM BPE IN BITS PER CHARACTER (NEGATIVE IS BETTER)", { fill: MUTED, size: 9.5, spacing: "0.08em" }));

    rows.forEach(function (r, i) {
      var cy = m.t + rowH * i + rowH / 2;
      var name = r.label || E32NAMES[r.arm] || (r.arm || "Sweep winner");
      var invalid = /INVALID/i.test(String(r.status));
      svg.appendChild(txt(m.l - 12, cy + 4, name, { anchor: "end", fill: invalid ? DIM : INK, size: 11 }));
      if (invalid) {
        svg.appendChild(el("circle", { cx: x(0), cy: cy, r: 6, fill: "none", stroke: DIM, "stroke-width": 1.4 }));
        svg.appendChild(txt(x(0) + 12, cy + 4, "invalid, no verdict", { fill: DIM, size: 10 }));
        return;
      }
      if (!isNum(r.delta)) {
        svg.appendChild(txt(x(0) + 12, cy + 4, "not run", { fill: DIM, size: 10 }));
        return;
      }
      if (r.ci) {
        svg.appendChild(el("line", { x1: x(r.ci[0]), x2: x(r.ci[1]), y1: cy, y2: cy, stroke: INK, "stroke-width": 1.4 }));
        svg.appendChild(el("line", { x1: x(r.ci[0]), x2: x(r.ci[0]), y1: cy - 5, y2: cy + 5, stroke: INK, "stroke-width": 1.4 }));
        svg.appendChild(el("line", { x1: x(r.ci[1]), x2: x(r.ci[1]), y1: cy - 5, y2: cy + 5, stroke: INK, "stroke-width": 1.4 }));
      }
      var passes = /pass/.test(String(r.status));
      var marker = passes
        ? el("circle", { cx: x(r.delta), cy: cy, r: 5, fill: ACCENT })
        : el("rect", { x: x(r.delta) - 4.5, y: cy - 4.5, width: 9, height: 9, fill: "none", stroke: INK, "stroke-width": 1.4 });
      svg.appendChild(marker);
      svg.appendChild(txt(W - m.r + 10, cy + 4, (r.delta >= 0 ? "+" : "") + fx(r.delta, 4), { fill: INK, size: 10.5 }));
    });

    return {
      body: wrapScroll(svg),
      table: {
        head: ["Comparison", "Difference, seeds", "Difference, documents", "Interval", "Corrected p", "Verdict"],
        rows: rows.map(function (r) {
          var name = r.label || E32NAMES[r.arm] || (r.arm || "Sweep winner");
          return [name, isNum(r.delta) ? (r.delta >= 0 ? "+" : "") + fx(r.delta, 4) : "not run",
            isNum(r.bootstrap_delta) ? (r.bootstrap_delta >= 0 ? "+" : "") + fx(r.bootstrap_delta, 4) : "not run",
            r.ci ? fx(r.ci[0], 4) + " to " + fx(r.ci[1], 4) : (isNum(r.delta) ? "no interval" : "not run"),
            fp(r.p_corrected), verdictOf(r, "BPE", "lower")];
        })
      }
    };
  }

  /* R7 runs */
  function runsBars(s) {
    var rows = s.runs;
    var W = 900, H = 330, m = { t: 34, r: 16, b: 92, l: 46 };
    var max = Math.max.apply(null, rows.map(function (r) { return r.value; }));
    var alt = "Bar chart of completed runs by block. The follow-up and the main block are the largest, at 120 and 210 runs in three streams.";
    var svg = svgFrame(W, H, alt, 900);
    var iw = (W - m.l - m.r) / rows.length;
    var y = function (v) { return m.t + (H - m.t - m.b) - (v / max) * (H - m.t - m.b); };
    [0, 40, 80, 120].forEach(function (v) {
      if (v > max) return;
      svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: GRID }));
      svg.appendChild(txt(m.l - 8, y(v) + 3.5, String(v), { anchor: "end", fill: DIM }));
    });
    rows.forEach(function (r, i) {
      var cx = m.l + iw * i + iw / 2;
      var bw = Math.min(64, iw * 0.62);
      svg.appendChild(el("rect", { x: cx - bw / 2, y: y(r.value), width: bw, height: (H - m.t - m.b) - (y(r.value) - m.t), fill: r.group === "main" ? ACCENT : (r.group === "follow" ? BASE : CREAM), opacity: 0.9 }));
      svg.appendChild(txt(cx, y(r.value) - 8, String(r.value), { anchor: "middle", fill: INK, size: 11 }));
      var words = r.label.split(", ");
      svg.appendChild(txt(cx, H - m.b + 20, words[0], { anchor: "middle", fill: MUTED, size: 9.5 }));
      if (words[1]) svg.appendChild(txt(cx, H - m.b + 33, words[1], { anchor: "middle", fill: DIM, size: 9 }));
    });
    svg.appendChild(txt(m.l, H - 6, "COMPLETED RUNS (WORK FINISHED, NOT FINDINGS)", { fill: MUTED, size: 9.5, spacing: "0.08em" }));
    return {
      body: wrapScroll(svg),
      table: {
        head: ["Block", "Completed runs"],
        rows: rows.map(function (r) { return [r.label, String(r.value)]; })
      }
    };
  }

  /* Tables */
  function headlineTable(s) {
    var rows = [];
    s.systems.forEach(function (x) {
      if (x.id === "fst") {
        rows.push([x.name + ", words it reads", fx(x.f1, 4), fx(x.f1_independent, 4), fx(x.f1_unseen, 4), "not run", fx(x.coverage, 4)]);
        rows.push([x.name + ", unread words as misses", fx(x.f1_penalised, 4), fx(x.f1_independent_penalised, 4), fx(x.f1_unseen_penalised, 4), "not run", "1.0000"]);
        return;
      }
      rows.push([
        x.name,
        fx(x.f1, 4),
        fx(x.f1_independent, 4),
        fx(x.f1_unseen, 4),
        isNum(x.bpc) ? fx(x.bpc, 4) : "not run",
        isNum(x.coverage) ? fx(x.coverage, 4) : "n/a"
      ]);
    });
    rows.push(["StateMorph", "not run", "not run", "not run", "not run", "not run"]);
    rows.push(["FlatCat", "not run", "not run", "not run", "not run", "not run"]);
    return {
      head: ["System", "Key F1, all " + s.meta.key_words, "Key F1, independent " + s.meta.independent_words,
        "Key F1, unseen " + s.meta.unseen_words, "Bits per character", "Key coverage"],
      rows: rows,
      note: "Bits per character are the repaired block's (" + s.meta.neural_runs + " runs), ten seeds each. Systems without a language-model number were never trained as an arm in that block, and the two ablation systems were scored only with the count model."
    };
  }

  function neuralTable(s) { return neuralBars(s).table; }
  function countTable(s) { return countStrip(s).table; }
  function keyTable(s) { return keyBars(s).table; }

  function keycmpTable(s) {
    return {
      head: ["Comparison", "Difference in F1", "p", "Corrected p", "Minimum effect", "Verdict"],
      rows: s.keycmp.map(function (r) {
        return [(NAMES[r.arm] || r.arm) + " vs " + (NAMES[r.base] || r.base),
          (r.delta >= 0 ? "+" : "") + fx(r.delta, 4), fp(r.p), fp(r.p_corrected), fx(r.floor, 2),
          verdictOf(r, NAMES[r.base] || r.base, "higher")];
      })
    };
  }

  function followTable(s) { return forest(s).table; }

  /* Mount */
  var FIGURES = {
    F1: pipeline, F2: splitDemo, F3: dataSplit,
    F5: setup, F6: validation,
    R1: scatter, R2: neuralBars, R3: keyBars, R4: gateFig,
    R5: countStrip, R6: forest, R7: runsBars
  };
  var TABLES = {
    headline: headlineTable, neural: neuralTable, count: countTable,
    key: keyTable, keycmp: keycmpTable, followup: followTable
  };

  function fillTable(node, spec) {
    node.innerHTML = "";
    node.appendChild(tableHTML(spec));
  }

  function mount(study) {
    injectCSS();
    Array.prototype.forEach.call(document.querySelectorAll("[data-fig]"), function (node) {
      var build = FIGURES[node.dataset.fig];
      if (!build) return;
      var out = build(study);
      var holder = node.querySelector(".fig-body");
      var title = node.getAttribute("data-title") || "";
      var head = node.querySelector(".figure-head");
      if (head) head.parentNode.removeChild(head);
      var noteEl = node.querySelector(".fig-note") || node.querySelector("figcaption");
      var note = noteEl ? noteEl.textContent.trim() : "";
      if (noteEl) noteEl.parentNode.removeChild(noteEl);
      if (holder) {
        holder.innerHTML = "";
        if (out.alt) {
          holder.setAttribute("role", "group");
          holder.setAttribute("aria-label", out.alt);
        }
        if (title) {
          /* The same card the experiments page uses: a title row, then the plot. */
          node.className = "figure is-plain";
          var card = figureCard(title, null, out.body);
          if (note) card.appendChild(hnode("p", "card-note", note));
          holder.appendChild(card);
        } else {
          holder.appendChild(out.body);
        }
      }
      var details = node.querySelector(".figdata");
      if (details && title) {
        /* The card carries the numbers in its note now. */
        details.parentNode.removeChild(details);
        details = null;
      }
      if (details) {
        if (!out.table) {
          details.parentNode.removeChild(details);
        } else {
          var old = details.querySelector(".scroll");
          if (old) old.parentNode.removeChild(old);
          details.appendChild(tableHTML(out.table));
        }
      }
    });
    Array.prototype.forEach.call(document.querySelectorAll("[data-table]"), function (node) {
      var build = TABLES[node.dataset.table];
      if (!build) return;
      var spec = build(study);
      fillTable(node, spec);
      var card = node.closest(".table-card") || node.parentNode;
      var scope = card.parentNode || card;
      var note = scope.querySelector(".table-note");
      if (note && spec.note) note.textContent = spec.note;
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    if (!document.querySelector("[data-fig],[data-table]")) return;
    fetch("assets/data/figures.json?v=20261210e")
      .then(function (r) { return r.json(); })
      .then(function (f) { mount(f.study); })
      .catch(function () {
        Array.prototype.forEach.call(document.querySelectorAll("[data-fig],[data-table]"), function (n) {
          n.textContent = "The data for this figure could not be loaded.";
        });
      });
  });
})();
