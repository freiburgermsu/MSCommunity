(function () {
  'use strict';
  var MUTED = 'var(--cds-chart-muted)';
  function C(i) { var c = dash.colors || []; return c.length ? c[i % c.length] : MUTED; }

  function fmt(spec, v) {
    if (v === null || v === undefined || v === '' || !isFinite(+v)) return '—';
    return d3.format(spec)(+v);
  }
  function pct(v) { return fmt(+v < 10 ? '.1f' : '.0f', v) + '%'; }
  function parseWhere(w) {
    var out = {};
    String(w || '').split('&').forEach(function (kv) {
      var i = kv.indexOf('=');
      if (i > 0) out[decodeURIComponent(kv.slice(0, i))] = decodeURIComponent(kv.slice(i + 1));
    });
    return out;
  }
  function findRow(rows, where) {
    var w = parseWhere(where), keys = Object.keys(w);
    if (!keys.length) return null;
    return rows.find(function (r) { return keys.every(function (k) { return String(r[k]) === w[k]; }); }) || null;
  }
  function byId(rows) { var m = new Map(); rows.forEach(function (r) { m.set(String(r.id), r); }); return m; }

  // Legend swatches take the series colors.
  dash.draw('sw', function (el) {
    var c = el.dataset.color;
    el.style.setProperty('--sw', c === 'muted' ? MUTED : C(+c));
  });

  // One number from one row: data-source, data-field, data-where and data-fmt say which and how.
  dash.draw('num', function (el) {
    var g = dash.data(el.dataset.source);
    el.classList.toggle('dash-skeleton', g.status === 'loading');
    if (g.status !== 'ok') { el.textContent = '—'; return; }
    var row = findRow(g.data, el.dataset.where);
    el.textContent = row ? fmt(el.dataset.fmt || ',', row[el.dataset.field]) : '—';
  });

  // One paired comparison from the effects table: its estimate over its 95% interval.
  dash.draw('delta', function (el) {
    var g = dash.data(el.dataset.source || 'effects');
    el.classList.toggle('dash-skeleton', g.status === 'loading');
    var row = g.status === 'ok' ? findRow(g.data, el.dataset.where) : null;
    if (!row || row.estimate == null) { el.textContent = '—'; return; }
    var f = el.dataset.fmt || '+.3f';
    var est = document.createElement('span'), ci = document.createElement('span');
    est.className = 'evu-dlt';
    est.textContent = fmt(f, row.estimate);
    ci.className = 'evu-dci';
    ci.textContent = '[' + fmt(f, row.lo) + ', ' + fmt(f, row.hi) + ']';
    el.replaceChildren(est, ci);
  });

  function ready(el, g) {
    el.classList.toggle('dash-skeleton', g.status === 'loading');
    if (g.status === 'ok' && g.data.length) return true;
    el.replaceChildren();
    if (g.status !== 'loading') {
      var p = document.createElement('p');
      p.className = 'evu-fail';
      p.textContent = g.status === 'ok' ? 'No rows to draw.' : 'This chart’s data didn’t load.';
      el.append(p);
    }
    return false;
  }

  function makeTip(el) {
    var t = document.createElement('div');
    t.className = 'evu-tip';
    t.hidden = true;
    el.append(t);
    return {
      show: function (ev, lines) {
        t.replaceChildren.apply(t, lines.map(function (s, i) {
          var d = document.createElement('div');
          if (i === 0) d.className = 'evu-tip-head';
          d.textContent = s;
          return d;
        }));
        t.hidden = false;
        var r = el.getBoundingClientRect();
        var x = ev.clientX - r.left + 14, y = ev.clientY - r.top + 14;
        if (x + t.offsetWidth > el.clientWidth) x = Math.max(0, ev.clientX - r.left - t.offsetWidth - 14);
        if (y + t.offsetHeight > el.clientHeight) y = Math.max(0, ev.clientY - r.top - t.offsetHeight - 14);
        t.style.left = x + 'px';
        t.style.top = y + 'px';
      },
      hide: function () { t.hidden = true; }
    };
  }
  function bindTip(sel, tip, linesFn) {
    sel.on('pointerenter pointermove', function (ev, d) { tip.show(ev, linesFn(d)); })
      .on('pointerleave', function () { tip.hide(); });
  }
  function measurer(svg) {
    var t = svg.append('text').attr('x', -9999).attr('y', -9999).attr('aria-hidden', 'true');
    var f = function (s, cls) {
      t.attr('class', cls || null).text(s);
      var w = t.node().getComputedTextLength();
      return w > 0 ? w : String(s).length * 6.5;
    };
    f.done = function () { t.remove(); };
    return f;
  }
  function newSvg(el, aria) {
    el.replaceChildren();
    return d3.select(el).append('svg').attr('role', 'img').attr('aria-label', aria).attr('preserveAspectRatio', 'xMinYMin meet');
  }
  function size(svg, W, H) { svg.attr('viewBox', '0 0 ' + W + ' ' + H).attr('height', H); }

  // Paired differences with 95% intervals (forest plot).
  var FOREST = [
    ['jaccard_s1_all', 'brier01_s1_all', 'brierrecal_s1_all', 'error_s1_all', 'mcc_s1_all'],
    ['jaccard_s2_all', 'brier01_s2_all', 'brierrecal_s2_all', 'error_s2_all', 'mcc_s2_all']
  ];
  dash.draw('forest', function (el) {
    var g = dash.data('effects');
    if (!ready(el, g)) return;
    var m = byId(g.data);
    var groups = FOREST.map(function (ids) {
      return ids.map(function (id) { return m.get(id); }).filter(Boolean);
    }).filter(function (a) { return a.length; });
    var W = Math.max(260, el.clientWidth);
    var svg = newSvg(el, 'Paired differences between the ensemble and the union model, with 95% intervals; positive favours the ensemble.');
    var measure = measurer(svg);
    var f3 = d3.format('+.3f');
    var items = [], y = 0;
    groups.forEach(function (rows) {
      items.push({ head: rows[0].stage + ', n = ' + rows[0].units, y: y });
      y += 26;
      rows.forEach(function (r) {
        var label = r.measure + ': ' + r.contrast;
        var val = f3(r.estimate) + ' [' + f3(r.lo) + ', ' + f3(r.hi) + ']';
        var same = measure(label, 'evu-label') + measure(val) + 16 <= W;
        items.push({ r: r, label: label, val: val, same: same, y: y });
        y += same ? 40 : 56;
      });
      y += 6;
    });
    measure.done();
    var axisY = y + 2, H = axisY + 24;
    var all = groups.flat();
    var x = d3.scaleLinear()
      .domain([Math.min(0, d3.min(all, function (r) { return +r.lo; })), Math.max(0, d3.max(all, function (r) { return +r.hi; }))])
      .nice().range([8, W - 8]);
    size(svg, W, H);
    svg.append('line').attr('x1', x(0)).attr('x2', x(0)).attr('y1', 0).attr('y2', axisY)
      .style('stroke', 'var(--cds-chart-reference)').attr('stroke-dasharray', '3 3');
    var ax = svg.append('g').attr('transform', 'translate(0,' + axisY + ')')
      .call(d3.axisBottom(x).ticks(W < 480 ? 4 : 7)
        .tickFormat(function (v) { return v === 0 ? '0' : d3.format('+.2~f')(v); }));
    ax.select('.domain').remove();
    var tip = makeTip(el);
    var col = C(0);
    items.forEach(function (it) {
      if (it.head) {
        svg.append('text').attr('class', 'evu-label').attr('x', 0).attr('y', it.y + 16)
          .style('font-weight', 'var(--cds-font-weight-medium)').text(it.head);
        return;
      }
      var r = it.r, gq = svg.append('g').datum(r);
      gq.append('text').attr('class', 'evu-label').attr('x', 0).attr('y', it.y + 12).text(it.label);
      gq.append('text').attr('x', it.same ? W : 0).attr('text-anchor', it.same ? 'end' : 'start')
        .attr('y', it.same ? it.y + 12 : it.y + 28).text(it.val);
      var ly = it.same ? it.y + 28 : it.y + 44;
      gq.append('line').attr('x1', x(+r.lo)).attr('x2', x(+r.hi)).attr('y1', ly).attr('y2', ly)
        .style('stroke', col).attr('stroke-width', 2);
      gq.append('circle').attr('cx', x(+r.estimate)).attr('cy', ly).attr('r', 5)
        .style('fill', r.kind === 'declared' ? col : 'var(--color-panel)').style('stroke', col).attr('stroke-width', 2);
      gq.append('rect').attr('x', 0).attr('y', it.y).attr('width', W).attr('height', ly - it.y + 8)
        .style('fill', 'transparent');
      bindTip(gq, tip, function (d) {
        return [d.measure, d.contrast + ' (' + d.kind + ')',
          f3(d.estimate) + ' [' + f3(d.lo) + ', ' + f3(d.hi) + ']',
          'n = ' + d.units + (d.p != null ? ', Wilcoxon p = ' + d3.format('.2g')(d.p) : '')];
      });
    });
  });

  // Labelled horizontal bars, in groups.
  function hbars(el, groups, opts) {
    var W = Math.max(260, el.clientWidth);
    var svg = newSvg(el, opts.aria);
    var measure = measurer(svg);
    var textW = d3.max(groups, function (gr) { return d3.max(gr.bars, function (b) { return measure(b.text); }); }) || 40;
    measure.done();
    var x = d3.scaleLinear().domain([0, opts.max]).range([0, Math.max(60, W - textW - 10)]);
    var y = 0, items = [];
    groups.forEach(function (gr) {
      items.push({ head: gr.label, y: y });
      y += 22;
      gr.bars.forEach(function (b) {
        var it = { b: b, top: y };
        if (b.label) { it.ly = y + 12; y += 16; }
        it.by = y;
        y += 22;
        items.push(it);
      });
      y += 8;
    });
    size(svg, W, y);
    var tip = makeTip(el);
    items.forEach(function (it) {
      if (it.head != null) {
        svg.append('text').attr('class', 'evu-label').attr('x', 0).attr('y', it.y + 15)
          .style('font-weight', 'var(--cds-font-weight-medium)').text(it.head);
        return;
      }
      var b = it.b, gq = svg.append('g');
      if (b.label) gq.append('text').attr('class', 'evu-label').attr('x', 0).attr('y', it.ly).text(b.label);
      gq.append('rect').attr('x', 0).attr('y', it.by).attr('height', 16).attr('rx', 2)
        .attr('width', Math.max(1, x(b.value))).style('fill', b.color)
        .style('opacity', b.opacity == null ? 1 : b.opacity);
      gq.append('text').attr('x', x(b.value) + 6).attr('y', it.by + 12).text(b.text);
      gq.append('rect').attr('x', 0).attr('y', it.top).attr('width', W).attr('height', it.by + 18 - it.top)
        .style('fill', 'transparent');
      if (b.tip) bindTip(gq, tip, function () { return b.tip; });
    });
  }

  dash.draw('disagree', function (el) {
    var g = dash.data('disagreement');
    if (!ready(el, g)) return;
    var c = d3.format(',');
    hbars(el, g.data.map(function (r) {
      return {
        label: r.stage,
        bars: [
          { value: +r.disagree_pct, text: pct(r.disagree_pct), color: MUTED,
            tip: [r.stage, c(r.disagree_cells) + ' of ' + c(r.cells) + ' cells have 0 < P < 1'] },
          { value: +r.union_errors_in_disagree_pct, text: pct(r.union_errors_in_disagree_pct), color: C(1),
            tip: [r.stage, c(r.union_errors_in_disagree) + ' of the union’s ' + c(r.union_errors) + ' wrong calls fall there',
              'union wrong in ' + pct(r.union_error_rate_disagree_pct) + ' of those cells, ' + pct(r.union_error_rate_agree_pct) + ' elsewhere'] }
        ]
      };
    }), { max: 100, aria: 'Bar chart: for organisms and pairs, the share of cells where the relatives disagree and the share of the union model’s wrong calls that fall in them.' });
  });

  dash.draw('brier', function (el) {
    var g = dash.data('brier');
    if (!ready(el, g)) return;
    var rows = g.data.filter(function (r) { return r.subset === 'all'; });
    var stages = Array.from(new Set(rows.map(function (r) { return r.stage; })));
    var style = function (r) {
      var k = String(r.id).split('_').slice(2).join('_');
      if (k === 'ens') return [C(0), 1];
      if (k === 'union_recal') return [C(1), 0.55];
      if (k === 'union01') return [C(1), 1];
      return [MUTED, 1];
    };
    var max = (d3.max(rows, function (r) { return +r.brier; }) || 0.1) * 1.05;
    hbars(el, stages.map(function (s) {
      return {
        label: s,
        bars: rows.filter(function (r) { return r.stage === s; }).map(function (r) {
          var st = style(r);
          return { label: r.prediction, value: +r.brier, text: fmt('.3f', r.brier), color: st[0], opacity: st[1],
            tip: [s + ': ' + r.prediction, 'Brier score ' + fmt('.4f', r.brier)] };
        })
      };
    }), { max: max, aria: 'Bar chart of Brier scores, lower is better, for the ensemble vote, the recalibrated union, a constant and the union’s 0/1 calls, for organisms and pairs.' });
  });

  dash.draw('fp', function (el) {
    var g = dash.data('union_fp');
    if (!ready(el, g)) return;
    var cols = { p0: C(1), pmid: C(2), p1: MUTED };
    var groups = ['s1_n2plus_', 's2_all_'].map(function (pre) {
      var rs = g.data.filter(function (r) { return String(r.id).indexOf(pre) === 0; });
      if (!rs.length) return null;
      return {
        label: rs[0].stage + ', ' + rs[0].subset,
        bars: rs.map(function (r) {
          var k = String(r.id).slice(pre.length);
          return { label: r.where, value: +r.pct, color: cols[k] || MUTED,
            text: fmt(',', r.false_positives) + ' (' + fmt('.0f', r.pct) + '%)',
            tip: [r.stage + ', ' + r.subset, r.where, fmt(',', r.false_positives) + ' false positives, ' + fmt('.1f', r.pct) + '%'] };
        })
      };
    }).filter(Boolean);
    hbars(el, groups, { max: 100, aria: 'Bar chart: the union model’s false positives, split by whether no relative, some relatives or every relative grows on that medium, for organisms whose union has 2 to 8 genomes and for pairs.' });
  });

  // Calibration: share of cells where truth grows, by bin of P.
  dash.draw('calib', function (el) {
    var g = dash.data('calibration');
    if (!ready(el, g)) return;
    var rows = g.data.slice().sort(function (a, b) { return a.order - b.order; });
    var stages = Array.from(new Set(rows.map(function (r) { return r.stage; })));
    var orders = Array.from(new Set(rows.map(function (r) { return +r.order; }))).sort(d3.ascending);
    var W = Math.max(260, el.clientWidth);
    var svg = newSvg(el, 'Dot chart: within each bin of the ensemble vote P, the share of cells where truth grows, for organisms and pairs, against the range a calibrated vote would give.');
    var measure = measurer(svg);
    var ml = d3.max(stages.map(function (s) { return measure(s, 'evu-label') + 14; }).concat([measure('100%')])) + 8;
    measure.done();
    var mt = 8, plotH = Math.min(260, Math.max(170, W * 0.42)), mb = 26 + 18 * stages.length;
    var H = mt + plotH + mb;
    var x = d3.scaleBand().domain(orders).range([ml, W]).paddingInner(0.18).paddingOuter(0.05);
    var y = d3.scaleLinear().domain([0, 100]).range([mt + plotH, mt]);
    size(svg, W, H);
    var ax = svg.append('g').attr('transform', 'translate(' + ml + ',0)')
      .call(d3.axisLeft(y).tickValues([0, 25, 50, 75, 100]).tickSize(-(W - ml)).tickFormat(function (v) { return v + '%'; }));
    ax.select('.domain').remove();
    ax.selectAll('.tick line').style('stroke', 'var(--cds-chart-grid)');
    var bw = x.bandwidth();
    var short = function (v) { return String(+v).replace(/^0\./, '.'); };
    orders.forEach(function (o) {
      var b = rows.find(function (r) { return +r.order === o; });
      var x0 = x(o), lo = +b.p_lo * 100, hi = +b.p_hi * 100;
      svg.append('rect').attr('x', x0).attr('width', bw)
        .attr('y', lo === hi ? y(lo) - 2 : y(hi)).attr('height', lo === hi ? 4 : y(lo) - y(hi))
        .style('fill', MUTED).style('opacity', 0.45);
      svg.append('text').attr('x', x0 + bw / 2).attr('y', mt + plotH + 16).attr('text-anchor', 'middle')
        .text(lo === hi ? short(b.p_lo) : short(b.p_lo) + '–' + short(b.p_hi));
    });
    var tip = makeTip(el);
    stages.forEach(function (s, i) {
      var colr = C(i === 0 ? 0 : 2);
      var off = (i - (stages.length - 1) / 2) * Math.min(14, bw / 4);
      var rs = rows.filter(function (r) { return r.stage === s; });
      svg.append('g').selectAll('circle').data(rs).join('circle')
        .attr('cx', function (r) { return x(+r.order) + bw / 2 + off; })
        .attr('cy', function (r) { return y(+r.truth_grows_pct); })
        .attr('r', 5).style('fill', colr).style('stroke', 'var(--color-panel)').attr('stroke-width', 1.5)
        .call(function (sel) {
          bindTip(sel, tip, function (r) {
            return [r.stage + ', ' + r.bin, 'truth grows in ' + fmt('.1f', r.truth_grows_pct) + '% of ' + fmt(',', r.cells) + ' cells'];
          });
        });
      var ry = mt + plotH + 24 + 14 + i * 18;
      svg.append('circle').attr('cx', 5).attr('cy', ry - 4).attr('r', 4).style('fill', colr);
      svg.append('text').attr('class', 'evu-label').attr('x', 14).attr('y', ry).text(s);
      svg.append('g').selectAll('text').data(rs).join('text')
        .attr('class', 'evu-label')
        .attr('x', function (r) { return x(+r.order) + bw / 2; }).attr('y', ry).attr('text-anchor', 'middle')
        .text(function (r) { return pct(r.truth_grows_pct); });
    });
  });

  // Per-organism Jaccard: union model against the consensus.
  dash.draw('scatter', function (el) {
    var g = dash.data('organisms');
    if (!ready(el, g)) return;
    var rows = g.data.filter(function (r) { return r.jaccard_union != null && r.jaccard_consensus != null; });
    var W = Math.max(240, el.clientWidth);
    var svg = newSvg(el, 'Scatter plot of each organism’s Jaccard with truth for the union model (across) and the consensus (up), with the diagonal where they are equal.');
    var measure = measurer(svg);
    var ml = measure('1.0') + 12;
    measure.done();
    var mt = 8, mb = 26, mr = 10;
    var side = Math.max(160, Math.min(W - ml - mr, 380));
    var H = mt + side + mb;
    var x = d3.scaleLinear().domain([-0.04, 1.04]).range([ml, ml + side]);
    var y = d3.scaleLinear().domain([-0.04, 1.04]).range([mt + side, mt]);
    var TICKS = [0, 0.2, 0.4, 0.6, 0.8, 1];
    size(svg, W, H);
    var gx = svg.append('g').attr('transform', 'translate(0,' + (mt + side) + ')')
      .call(d3.axisBottom(x).tickValues(TICKS).tickSize(-side).tickFormat(d3.format('.1f')));
    var gy = svg.append('g').attr('transform', 'translate(' + ml + ',0)')
      .call(d3.axisLeft(y).tickValues(TICKS).tickSize(-side).tickFormat(d3.format('.1f')));
    [gx, gy].forEach(function (a) { a.select('.domain').remove(); a.selectAll('.tick line').style('stroke', 'var(--cds-chart-grid)'); });
    svg.append('line').attr('x1', x(0)).attr('y1', y(0)).attr('x2', x(1)).attr('y2', y(1))
      .style('stroke', 'var(--cds-chart-reference)').attr('stroke-dasharray', '4 3');
    var colr = function (r) { var n = +r.union_genomes; return C(n <= 1 ? 0 : n === 2 ? 2 : 3); };
    var f2 = d3.format('.2f');
    var tip = makeTip(el);
    svg.append('g').selectAll('circle').data(rows).join('circle')
      .attr('cx', function (r) { return x(+r.jaccard_union); })
      .attr('cy', function (r) { return y(+r.jaccard_consensus); })
      .attr('r', 5.5).style('fill', colr).style('opacity', 0.85)
      .style('stroke', 'var(--color-panel)').attr('stroke-width', 1.5)
      .call(function (sel) {
        bindTip(sel, tip, function (r) {
          return [r.species, 'genome ' + r.genome_id + ', union of ' + r.union_genomes + (+r.union_genomes === 1 ? ' genome' : ' genomes'),
            'Jaccard with truth: union ' + f2(r.jaccard_union) + ', ensemble consensus ' + f2(r.jaccard_consensus),
            'grows on: truth ' + r.truth_growth + ', union ' + r.union_growth + ', ensemble consensus ' + r.consensus_growth + ' media'];
        });
      });
  });

  // Tables.
  function fillTable(tb, g, rows, cols, keyOf) {
    tb.replaceChildren();
    if (g.status !== 'ok') {
      var tr0 = document.createElement('tr'), td0 = document.createElement('td');
      td0.colSpan = cols.length;
      td0.className = 'evu-left';
      td0.textContent = g.status === 'loading' ? '' : 'This table’s data didn’t load.';
      tr0.append(td0);
      tb.append(tr0);
      return;
    }
    rows.forEach(function (r) {
      var tr = document.createElement('tr');
      tr.setAttribute('data-key', encodeURIComponent(keyOf(r)));
      cols.forEach(function (c) {
        var td = document.createElement('td');
        if (c.left) td.className = 'evu-left';
        var v = r[c.f];
        td.textContent = c.fmt ? fmt(c.fmt, v) : (v == null || v === '' ? '—' : String(v));
        tr.append(td);
      });
      tb.append(tr);
    });
  }
  // row order within a stage, by the id's model suffix (the labels are free text)
  var ORDER = ['union', 'consensus', 'never', 'truth'];
  function modelKey(r) { return String(r.id).split('_').pop(); }
  dash.draw('hardtable', function (tb) {
    var g = dash.data('hard_calls');
    var rows = g.status === 'ok' ? g.data.filter(function (r) { return r.subset === 'all'; }).sort(function (a, b) {
      return d3.ascending(String(a.id).slice(0, 2), String(b.id).slice(0, 2)) || ORDER.indexOf(modelKey(a)) - ORDER.indexOf(modelKey(b));
    }) : [];
    fillTable(tb, g, rows, [{ f: 'stage', left: 1 }, { f: 'model', left: 1 }, { f: 'sensitivity', fmt: '.2f' },
      { f: 'specificity', fmt: '.3f' }, { f: 'mcc_pooled', fmt: '.2f' }, { f: 'error_rate', fmt: '.3f' },
      { f: 'growth_set_median', fmt: '.1~f' }], function (r) { return r.id; });
  });
  dash.draw('itable', function (tb) {
    var g = dash.data('interactions');
    fillTable(tb, g, g.status === 'ok' ? g.data : [], [{ f: 'kind', left: 1 }, { f: 'meaning', left: 1 },
      { f: 'truth', fmt: ',' }, { f: 'union', fmt: ',' }, { f: 'ensemble', fmt: ',' },
      { f: 'union_correct', fmt: ',' }, { f: 'ensemble_correct', fmt: ',' }], function (r) { return r.id; });
  });
  dash.draw('orgtable', function (tb) {
    var g = dash.data('organisms');
    var rows = g.status === 'ok' ? g.data.slice().sort(function (a, b) {
      return d3.ascending(+a.union_genomes, +b.union_genomes) || d3.ascending(String(a.genome_id), String(b.genome_id));
    }) : [];
    fillTable(tb, g, rows, [{ f: 'genome_id', left: 1 }, { f: 'species', left: 1 }, { f: 'phylum', left: 1 },
      { f: 'union_genomes', fmt: 'd' }, { f: 'relatives_used', fmt: 'd' }, { f: 'truth_growth', fmt: 'd' },
      { f: 'union_growth', fmt: 'd' }, { f: 'consensus_growth', fmt: 'd' }, { f: 'jaccard_union', fmt: '.2f' },
      { f: 'jaccard_consensus', fmt: '.2f' }, { f: 'error_union', fmt: '.3f' }, { f: 'error_consensus', fmt: '.3f' }],
    function (r) { return r.genome_id; });
  });
  dash.draw('pairtable', function (tb) {
    var g = dash.data('pairs');
    fillTable(tb, g, g.status === 'ok' ? g.data : [], [{ f: 'pair', left: 1 }, { f: 'organism_a', left: 1 },
      { f: 'organism_b', left: 1 }, { f: 'truth_cogrowth', fmt: 'd' }, { f: 'union_cogrowth', fmt: 'd' },
      { f: 'consensus_cogrowth', fmt: 'd' }, { f: 'jaccard_union', fmt: '.2f' }, { f: 'jaccard_consensus', fmt: '.2f' },
      { f: 'glucose_truth', fmt: '.3f' }, { f: 'glucose_union', fmt: '.3f' }, { f: 'glucose_ensemble', fmt: '.3f' }],
    function (r) { return r.pair; });
  });
  dash.draw('corrtable', function (tb) {
    var g = dash.data('correction');
    fillTable(tb, g, g.status === 'ok' ? g.data : [], [{ f: 'metric', left: 1 }, { f: 'reading', left: 1 },
      { f: 'frozen_scorer', fmt: '.3f' }, { f: 'corrected', fmt: '.3f' }], function (r) { return r.id; });
  });

  // Print every closed section open, and close them again afterwards.
  var opened = new Set();
  window.addEventListener('beforeprint', function () {
    document.querySelectorAll('.evu details').forEach(function (d) {
      if (!d.open) { opened.add(d); d.open = true; }
    });
  });
  window.addEventListener('afterprint', function () {
    opened.forEach(function (d) { d.open = false; });
    opened.clear();
  });
})();
