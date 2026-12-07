/* Interactive word splitting, inventory and composition demos.
   Every split shown is a released artefact: the human key, the FST benchmark,
   the E28 export, or the E29 run. Nothing is reconstructed on this page. */
(function () {
  "use strict";

  var DATA = null;      /* demos.json: benchmark, key, inventory, merges, matrix, scoreboard */
  var SPLITS = null;    /* splits.json: 463 key words, one segmentation per system */
  var invIndex = null;

  var STATIC_MODELS = {
    attested: {
      label: "Key and benchmark",
      about: "Reads the published human key and the FST-validated benchmark. If the word is in neither, the page says so rather than inventing a split."
    },
    bpe: {
      label: "BPE, released merges",
      about: "The released 1,024-merge list applied to raw characters in the browser. It works on any word. It is not the E28 arm above, which was trained and scored separately, so the two can cut the same word differently."
    },
    inventory: {
      label: "Inventory, greedy",
      about: "Longest match against the 1,600 most frequent units of the gold training split. A reading aid for this page, never a reported method."
    }
  };

  /* Three modes read live artefacts. Every other system comes from
     splits.json, which carries its own label, group, note and coverage. */
  var STATIC_ORDER = ["attested"];
  var STATIC_TAIL = ["bpe", "inventory"];
  var STATIC_GROUP = { attested: "Attested", bpe: "Any word", inventory: "Any word" };

  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
    });
  }

  function q(id) { return document.getElementById(id); }

  function piecesHTML(pieces) {
    return pieces
      .map(function (p, i) {
        return (
          '<span class="piece">' + esc(p) +
          '<span class="idx">' + (i + 1) + "</span></span>"
        );
      })
      .join("");
  }

  function metaHTML(pairs) {
    return '<div class="lab-meta">' + pairs.map(function (pair) {
      return "<span>" + esc(pair[0]) + " <b>" + esc(pair[1]) + "</b></span>";
    }).join("") + "</div>";
  }

  function findBenchmark(word) {
    var w = word.trim();
    if (!w) return null;
    for (var i = 0; i < DATA.benchmark.length; i++) {
      if (DATA.benchmark[i].w === w) return DATA.benchmark[i];
    }
    return null;
  }

  function findKey(word) {
    var w = word.trim();
    var out = [];
    for (var i = 0; i < DATA.key.length; i++) {
      if (DATA.key[i].w === w) out.push(DATA.key[i]);
    }
    return out;
  }

  function applyBPE(word) {
    var syms = Array.from(word);
    DATA.merges.forEach(function (pair) {
      var i = 0;
      while (i < syms.length - 1) {
        if (syms[i] === pair[0] && syms[i + 1] === pair[1]) {
          syms.splice(i, 2, pair[0] + pair[1]);
          if (i > 0) i -= 1;
        } else {
          i += 1;
        }
      }
    });
    return syms;
  }

  function greedyInventory(word) {
    var out = [];
    var i = 0;
    var chars = Array.from(word);
    while (i < chars.length) {
      var best = null;
      for (var len = Math.min(12, chars.length - i); len >= 1; len--) {
        var cand = chars.slice(i, i + len).join("");
        if (invIndex[cand]) { best = cand; break; }
      }
      if (!best) best = chars[i];
      out.push(best);
      i += best.length;
    }
    return out;
  }

  function modelMeta(id) {
    if (STATIC_MODELS[id]) return STATIC_MODELS[id];
    if (!SPLITS) return null;
    for (var i = 0; i < SPLITS.models.length; i++) {
      if (SPLITS.models[i].id === id) return SPLITS.models[i];
    }
    return null;
  }

  function aboutText(id) {
    var m = modelMeta(id);
    if (!m) return "";
    if (STATIC_MODELS[id]) return m.about;
    var total = SPLITS.meta.words;
    return m.label + ". " + m.note + " It was run on " + m.coverage +
      " of the " + total + " key words and cuts " + m.cuts + " of them.";
  }

  function setChrome(id) {
    var m = modelMeta(id);
    var unit = q("lab-unit");
    var about = q("lab-about");
    if (unit) unit.textContent = m ? m.label : "";
    if (about) about.textContent = aboutText(id);
  }

  function emptyNote(message) {
    return '<p class="lab-note">' + message + "</p>";
  }

  function renderSplit() {
    var input = q("lab-word");
    var out = q("lab-out");
    var select = q("lab-model");
    if (!input || !out || !select) return;

    var word = (input.value || "").trim();
    var id = select.value || "attested";
    setChrome(id);

    if (!word) {
      out.innerHTML = emptyNote("Type a Plains Cree word to see how the project splits it.");
      return;
    }

    if (id === "bpe") {
      var parts = applyBPE(word);
      out.innerHTML =
        '<div class="split-line">' + piecesHTML(parts) + "</div>" +
        metaHTML([["System", "BPE, released merges"], ["Pieces", parts.length], ["Covers", "any word"]]);
      return;
    }

    if (id === "inventory") {
      var gp = greedyInventory(word);
      out.innerHTML =
        '<div class="split-line">' + piecesHTML(gp) + "</div>" +
        metaHTML([["System", "Greedy inventory"], ["Pieces", gp.length], ["Status", "reading aid"]]);
      return;
    }

    if (id === "attested") {
      var bench = findBenchmark(word);
      var keyRows = findKey(word);
      if (!bench && !keyRows.length) {
        out.innerHTML = emptyNote(
          "No attested split for <strong>" + esc(word) + "</strong> in the released artefacts. " +
          "The key covers the printed rows and the benchmark 1,578 forms, so most words are outside it. " +
          "Switch to BPE to see a machine split, or pick one of the examples below."
        );
        return;
      }
      var html = "";
      if (bench) {
        var bp = bench.s.split("|");
        html +=
          '<div class="split-line">' + piecesHTML(bp) + "</div>" +
          metaHTML([["Instrument", "FST benchmark"], ["Pieces", bp.length], ["Class", bench.p || "n/a"]]) +
          (bench.a ? '<p class="lab-note"><strong>Analysis.</strong> ' + esc(bench.a) + "</p>" : "");
      }
      if (keyRows.length) {
        keyRows.slice(0, 3).forEach(function (row) {
          var kp = row.s.split("|");
          html +=
            '<div class="split-line split-line-second">' + piecesHTML(kp) + "</div>" +
            (row.g ? '<p class="lab-note"><strong>Gloss.</strong> ' + esc(row.g) + "</p>" : "");
        });
      }
      if (bench && !keyRows.length) {
        html += emptyNote("This form is in the benchmark but not in the human key, so there is no second, independently written split to compare against.");
      }
      out.innerHTML = html;
      return;
    }

    /* A released system, shown word for word. */
    var entry = SPLITS && SPLITS.words[word];
    var pieces = entry && entry.systems ? entry.systems[id] : null;
    if (!pieces && id === "fst") {
      /* The analyser's own segmentation of a benchmark form is still its output. */
      var bench = findBenchmark(word);
      if (bench) {
        var bp = bench.s.split("|");
        out.innerHTML =
          '<div class="split-line">' + piecesHTML(bp) + "</div>" +
          metaHTML([["Instrument", "FST benchmark"], ["Pieces", bp.length], ["Class", bench.p || "n/a"]]) +
          (bench.a ? '<p class="lab-note"><strong>Analysis.</strong> ' + esc(bench.a) + "</p>" : "") +
          emptyNote("This form is in the benchmark rather than in the key words. The split is the analyser's own segmentation as released.");
        return;
      }
    }

    if (!pieces) {
      var m = modelMeta(id);
      var name = m ? esc(m.label) : "This system";
      if (!entry) {
        out.innerHTML = emptyNote(
          name + " was run on the words of the human key, and <strong>" + esc(word) +
          "</strong> is not one of them. Try an example below, or switch to Attested or BPE, which work on any word."
        );
      } else if (id === "fst") {
        out.innerHTML = emptyNote(
          "The key contains <strong>" + esc(word) + "</strong>, but the analyser returns no analysis for it: the word falls outside its dictionary, so there is no split to show. This is what declining a word looks like, and it is counted as unread rather than as a wrong cut."
        );
      } else {
        out.innerHTML = emptyNote(
          name + " has no segment recorded for <strong>" + esc(word) +
          "</strong> in the released export, even though the word is in the key. Nothing is reconstructed here."
        );
      }
      return;
    }

    var keyRow = findKey(word)[0];
    var body =
      '<div class="split-line">' + piecesHTML(pieces) + "</div>" +
      metaHTML([
        ["System", (modelMeta(id) || {}).label || id],
        ["Pieces", pieces.length],
        ["Ran on", (modelMeta(id) || {}).coverage + " of " + SPLITS.meta.words + " words"]
      ]);

    if (pieces.length === 1) {
      body += emptyNote("This system proposes no cut here: it returns the whole word as one piece.");
    }

    if (keyRow) {
      body +=
        '<div class="split-line split-line-second">' + piecesHTML(keyRow.s.split("|")) + "</div>" +
        metaHTML([["For comparison", "human key"], ["Pieces", keyRow.s.split("|").length]]) +
        (keyRow.g ? '<p class="lab-note"><strong>Gloss.</strong> ' + esc(keyRow.g) + "</p>" : "");
    }

    out.innerHTML = body;
  }

  function setSelectValue(id, notify) {
    var select = q("lab-model");
    var value = q("lab-select-value");
    var menu = q("lab-select-menu");
    if (!select || !value) return;
    var m = modelMeta(id);
    select.value = id;
    value.textContent = m ? m.label : id;
    if (menu) {
      Array.prototype.forEach.call(menu.querySelectorAll(".lab-select-option"), function (option) {
        option.setAttribute("aria-selected", option.getAttribute("data-id") === id ? "true" : "false");
      });
    }
    if (notify) select.dispatchEvent(new Event("change", { bubbles: true }));
  }

  function buildSelect() {
    var select = q("lab-model");
    var trigger = q("lab-select-trigger");
    var menu = q("lab-select-menu");
    var value = q("lab-select-value");
    var wrap = q("lab-select-wrap");
    if (!select || !trigger || !menu || !value || !wrap) return;

    var ids = STATIC_ORDER.slice();
    (SPLITS ? SPLITS.models : []).forEach(function (m) { ids.push(m.id); });
    ids = ids.concat(STATIC_TAIL);

    var order = [];
    var groups = {};
    ids.forEach(function (id) {
      var m = modelMeta(id);
      if (!m) return;
      var name = m.group || STATIC_GROUP[id] || "Other";
      if (!groups[name]) { groups[name] = []; order.push(name); }
      groups[name].push({ id: id, label: m.label });
    });

    var optionId = 0;
    menu.innerHTML = order.map(function (name, groupIndex) {
      var groupId = "lab-group-" + groupIndex;
      return '<div class="lab-select-group-wrap" role="group" aria-labelledby="' + groupId + '">' +
        '<div class="lab-select-group" id="' + groupId + '">' + esc(name) + "</div>" +
        groups[name].map(function (item) {
          var id = "lab-opt-" + optionId++;
          return '<button type="button" class="lab-select-option" id="' + id +
            '" role="option" tabindex="-1" data-id="' + esc(item.id) +
            '" aria-selected="false">' + esc(item.label) + "</button>";
        }).join("") + "</div>";
    }).join("");

    var active = -1;
    function options() {
      return Array.prototype.slice.call(menu.querySelectorAll(".lab-select-option"));
    }
    function setActive(index) {
      var opts = options();
      if (!opts.length) return;
      active = (index + opts.length) % opts.length;
      opts.forEach(function (option, i) {
        option.classList.toggle("is-active", i === active);
      });
      menu.setAttribute("aria-activedescendant", opts[active].id);
      var option = opts[active];
      if (option.offsetTop < menu.scrollTop) menu.scrollTop = option.offsetTop;
      else if (option.offsetTop + option.offsetHeight > menu.scrollTop + menu.clientHeight) {
        menu.scrollTop = option.offsetTop + option.offsetHeight - menu.clientHeight;
      }
    }
    function openMenu() {
      if (trigger.disabled || !menu.hidden) return;
      menu.hidden = false;
      trigger.setAttribute("aria-expanded", "true");
      var rect = trigger.getBoundingClientRect();
      var menuHeight = menu.offsetHeight;
      var up = rect.bottom + 8 + menuHeight > innerHeight - 12 &&
        rect.top - menuHeight - 8 > 12;
      menu.classList.toggle("is-up", up);
      menu.style.maxHeight = Math.min(480, Math.max(180,
        (up ? rect.top : innerHeight - rect.bottom) - 16)) + "px";
      var selected = -1;
      options().forEach(function (option, i) {
        if (option.getAttribute("aria-selected") === "true") selected = i;
      });
      setActive(selected >= 0 ? selected : 0);
      menu.focus({ preventScroll: true });
    }
    function closeMenu() {
      menu.hidden = true;
      trigger.setAttribute("aria-expanded", "false");
      menu.classList.remove("is-up");
      menu.style.maxHeight = "";
      menu.removeAttribute("aria-activedescendant");
      active = -1;
      typed = "";
      clearTimeout(typedTimer);
      options().forEach(function (option) { option.classList.remove("is-active"); });
    }
    function choose(option) {
      if (!option) return;
      setSelectValue(option.getAttribute("data-id"), true);
      closeMenu();
      trigger.focus();
    }

    trigger.addEventListener("click", function (event) {
      event.stopPropagation();
      if (menu.hidden) openMenu(); else closeMenu();
    });
    trigger.addEventListener("keydown", function (event) {
      if (event.key === "ArrowDown" || event.key === "ArrowUp" ||
          event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        openMenu();
      }
    });
    menu.addEventListener("click", function (event) {
      choose(event.target.closest(".lab-select-option"));
    });
    var typed = "";
    var typedTimer = 0;
    menu.addEventListener("keydown", function (event) {
      var opts = options();
      if (event.key === "ArrowDown") { event.preventDefault(); setActive(active + 1); }
      else if (event.key === "ArrowUp") { event.preventDefault(); setActive(active - 1); }
      else if (event.key === "Home") { event.preventDefault(); setActive(0); }
      else if (event.key === "End") { event.preventDefault(); setActive(opts.length - 1); }
      else if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        if (active >= 0) choose(opts[active]);
      } else if (event.key === "Escape") {
        event.preventDefault();
        closeMenu();
        trigger.focus();
      } else if (event.key === "Tab") {
        closeMenu();
      } else if (event.key.length === 1 && !event.ctrlKey && !event.metaKey && !event.altKey) {
        clearTimeout(typedTimer);
        typed += event.key.toLowerCase();
        typedTimer = setTimeout(function () { typed = ""; }, 700);
        var match = -1;
        opts.some(function (option, i) {
          if (option.textContent.trim().toLowerCase().indexOf(typed) !== 0) return false;
          match = i;
          return true;
        });
        if (match >= 0) setActive(match);
      }
    });
    document.addEventListener("click", function (event) {
      if (!wrap.contains(event.target)) closeMenu();
    });

    trigger.disabled = false;
    setSelectValue("attested", false);
  }

  function initLab() {
    var input = q("lab-word");
    var select = q("lab-model");
    if (!input || !select) return;

    select.addEventListener("change", renderSplit);
    input.addEventListener("input", renderSplit);

    Array.prototype.forEach.call(document.querySelectorAll("[data-word]"), function (chip) {
      chip.addEventListener("click", function () {
        input.value = chip.dataset.word;
        renderSplit();
        input.focus();
      });
    });

    var start = "kimaskisiniwâwa";
    if (!findBenchmark(start) && !findKey(start).length) start = DATA.benchmark[0].w;
    input.value = start;
    renderSplit();
  }

  function initInventory() {
    var list = q("inv-list");
    var search = q("inv-search");
    var count = q("inv-count");
    if (!list) return;

    function draw(term) {
      var t = (term || "").trim().toLowerCase();
      var shown = 0;
      var html = "";
      for (var i = 0; i < DATA.inventory.length && shown < 300; i++) {
        var row = DATA.inventory[i];
        if (t && String(row[0]).toLowerCase().indexOf(t) === -1 &&
            String(row[3].join(" ")).toLowerCase().indexOf(t) === -1) continue;
        shown += 1;
        html +=
          '<div class="inv-row"><span class="m">' + esc(row[0]) + "</span>" +
          '<span class="n">' + Number(row[1]).toLocaleString("en-US") + "</span>" +
          '<span class="s">' + esc(row[2]) + "</span>" +
          '<span class="e">' + esc(row[3].join(", ")) + "</span></div>";
      }
      if (!shown) html = '<div class="inv-row inv-empty"><span class="e">No unit matches that search.</span></div>';
      list.innerHTML = html;
      if (count) {
        count.textContent = t ? shown + (shown === 1 ? " matching unit" : " matching units") : "1,600 units by frequency";
      }
    }

    search.addEventListener("input", function () { draw(search.value); });
    draw("");
  }

  function initMatrix() {
    var host = q("matrix");
    var note = q("matrix-note");
    if (!host || !DATA.compose) return;

    var compose = DATA.compose;
    var stems = compose.stems.slice(0, 14);
    var endings = compose.endings.slice(0, 12);
    var max = 1;
    compose.counts.forEach(function (line) {
      line.forEach(function (v) { if (v > max) max = v; });
    });

    var html = '<table class="matrix"><thead><tr><th class="rowhead">stem \\ ending</th>';
    endings.forEach(function (e) { html += "<th>" + esc(e[0]) + "</th>"; });
    html += "</tr></thead><tbody>";

    stems.forEach(function (s, si) {
      html += '<tr><th class="rowhead">' + esc(s[0]) + "</th>";
      endings.forEach(function (e, ei) {
        var n = compose.counts[si][ei];
        var a = n ? 0.12 + 0.72 * (n / max) : 0;
        var style = n
          ? "background:rgba(217,165,82," + a.toFixed(3) + ");color:" + (a > 0.55 ? "#16120a" : "#f3f1ec")
          : "";
        html +=
          '<td data-n="' + (n ? 1 : 0) + '" style="' + style + '" title="' +
          esc(s[0] + e[0]) + " · " + n + ' attestations in training">' + (n || "") + "</td>";
      });
      html += "</tr>";
    });
    html += "</tbody></table>";
    host.innerHTML = html;

    if (note) {
      note.textContent =
        "Rows are the 14 most frequent stems in the human key; columns are the 12 most frequent endings. " +
        "A filled cell means the exact surface form occurs in the 1,048,555-token training corpus. " +
        "Empty cells are not impossible words, only unattested ones in this corpus.";
    }
  }

  function initScoreboard() {
    var host = q("scoreboard");
    var filter = q("score-filter");
    if (!host) return;

    function draw(pos) {
      var html = "";
      DATA.scoreboard.forEach(function (row) {
        if (pos && pos !== "all" && row.p !== pos) return;
        html +=
          '<div class="score-row"><span class="w">' + esc(row.w) + "</span>" +
          '<span class="s">' + esc(row.s.replace(/\|/g, " · ")) + "</span>" +
          '<span class="p">' + esc(row.p || "unlabelled") + "</span></div>";
      });
      host.innerHTML = html || '<div class="score-row"><span class="e">No rows for that class.</span></div>';
    }

    if (filter) {
      Array.prototype.forEach.call(filter.querySelectorAll("button"), function (btn) {
        btn.addEventListener("click", function () {
          Array.prototype.forEach.call(filter.querySelectorAll("button"), function (b) {
            b.setAttribute("aria-pressed", b === btn ? "true" : "false");
          });
          draw(btn.dataset.pos);
        });
      });
    }
    draw("all");
  }

  function start(data) {
    DATA = data;
    invIndex = {};
    data.inventory.forEach(function (row) { invIndex[row[0]] = row; });
    buildSelect();
    initLab();
    initInventory();
    initMatrix();
    initScoreboard();
  }

  document.addEventListener("DOMContentLoaded", function () {
    if (!document.querySelector("[data-demos]")) return;
    var demosP = fetch("assets/data/demos.json")
      .then(function (r) {
        if (!r.ok) throw new Error("demos.json " + r.status);
        return r.json();
      });
    var splitsP = fetch("assets/data/splits.json?v=20261218a")
      .then(function (r) { return r.ok ? r.json() : null; })
      .catch(function () { return null; });

    Promise.all([demosP, splitsP])
      .then(function (both) {
        SPLITS = both[1];
        start(both[0]);
      })
      .catch(function () {
        var out = q("lab-out");
        if (out) out.innerHTML = '<p class="lab-note">The demo data could not be loaded. Serve the site from the website folder so assets/data/demos.json resolves.</p>';
      });
  });
})();
