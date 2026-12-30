"use strict";
const api = acquireVsCodeApi();
const main = document.querySelector("main");
const nav = document.querySelector("nav");
const tabs = ["Overview", "Network", "Inspector", "Diagnostics"];
let data;
let tab = "Overview";
let layerIndex = 0;
let epochMode = false;
let logarithmic = true;
let inspectionStep = 0;
let pressed = false;
let deferred = false;
let hovered = null;
const guides = {
    Overview: "Loss measures prediction error. Lower is better. Accuracy is the share of correct predictions. Choose Steps for smoothed batch results or Epochs to compare full passes over the training set. Validation uses separate examples. A widening gap over several epochs can signal overfitting.",
    Network: "Choose a layer to see its most recent sample. The first shape dimension is the batch size. RMS measures typical magnitude. Compare gradients across layers and over time. A small value alone does not imply a problem. Update ratio compares the size of the weight change with the previous weights.",
    Inspector: "This is a recorded update. The prediction and sample loss describe the first example. The gradient uses the whole batch. The optimizer combines that gradient with its own state to change one weight. Choose another recorded step to inspect a different batch.",
    Diagnostics: "Findings are grouped by issue and location. The count covers the whole run. The observed value and threshold refer to the latest occurrence. Check whether the issue repeats and whether validation performance worsens before changing the model."
};
const guide = document.createElement("details");
guide.className = "guide";
main.before(guide);
const opened = new Set();
const expanded = new Set();
main.addEventListener("toggle", event => {
    const key = event.target.dataset.detail;
    if (!key || !main.contains(event.target)) return;
    if (event.target.open) expanded.add(key);
    else expanded.delete(key);
}, true);
function disclosure(key, label, body) {
    return '<details data-detail="' + key + '"' + (expanded.has(key) ? " open" : "") +
        '><summary>' + label + '</summary>' + body + '</details>';
}
guide.ontoggle = () => {
    if (guide.open) opened.add(tab);
    else opened.delete(tab);
};
const banner = document.querySelector("aside");

function escapeText(value) {
    return String(value ?? "—").replaceAll("&", "&amp;").replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;").replaceAll('"', "&quot;");
}

const number = x => Number.isFinite(x) ? String(Number(x.toPrecision(5))) : "—";
const percent = x => Number.isFinite(x) ? (100 * x).toFixed(2) + "%" : "—";
const metric = (key, value) => key === "accuracy" ? percent(value) : number(value);
const card = (title, value, hint = "") => '<div class="card"><small>' + escapeText(title) +
    '</small><b>' + escapeText(value) + '</b><small>' + escapeText(hint) + '</small></div>';

function bar(title, ratio, value) {
    const width = Number.isFinite(ratio) ? Math.min(100, Math.max(0, 100 * ratio)) : 0;
    return '<div class="bar"><span>' + escapeText(title) + '</span><div class="track"><i style="width:' +
        width + '%"></i></div><span>' + escapeText(value) + '</span></div>';
}

function toggle(action, label, pressed) {
    return '<button data-action="' + action + '" aria-pressed="' + pressed + '">' + escapeText(label) + '</button>';
}

function table(rows) {
    const keys = [...new Set(rows.flatMap(([, row]) => Object.keys(row)))];
    return '<div class="scroll"><table><tr><th>Split</th>' + keys.map(k => '<th>' + escapeText(k) + '</th>').join("") +
        '</tr>' + rows.map(([label, values]) => '<tr><td>' + escapeText(label) + '</td>' +
        keys.map(k => '<td>' + escapeText(values[k]) + '</td>').join("") + '</tr>').join("") + '</table></div>';
}

function network() {
    const total = data.network.reduce((sum, l) => sum + l.count, 0);
    const cells = data.network.map((layer, i) => {
        const shape = data.layers[i]?.output_shape?.slice(1).join(" × ") || layer.shape[1] || "";
        return '<button data-layer="' + i + '" aria-pressed="' + (tab === "Network" && layerIndex === i) +
            '">' + escapeText(layer.name) + '<small>' + escapeText(shape) + '</small></button>';
    });
    const input = data.network[0]?.shape[0];
    if (input) cells.unshift('<span>Input ' + number(input) + '</span>');
    return '<section><div class="line"><h3>Network</h3><small>' + total.toLocaleString() +
        ' parameters · ' + escapeText(data.optimizer) + '</small></div><div class="network">' +
        cells.join('<small>→</small>') + '</div></section>';
}

function plot(key) {
    const series = [data.training, data.validation].map((source, i) => {
        const points = epochMode ? data.epochs.map(e => [e[0], e[i + 1][key]]) : source[key] || [];
        return points.filter(([x,y]) => Number.isFinite(x) && Number.isFinite(y));
    });
    const points = series.flat();
    if (!points.length) return "";
    const log = key === "loss" && logarithmic && points.every(([,y]) => y > 0);
    const scale = y => log ? Math.log(y) : y;
    const end = points.reduce((max, p) => Math.max(max, p[0]), 1);
    const start = epochMode ? data.epochs[0][0] : 1;
    let low = Infinity, high = -Infinity;
    for (const [, y] of points) {
        low = Math.min(low, scale(y));
        high = Math.max(high, scale(y));
    }
    if (high === low) { low -= 0.01; high += 0.01; }
    const x = step => 60 + 312 * (step - start) / Math.max(1, end - start);
    const y = value => 150 - 134 * (scale(value) - low) / (high - low);
    let svg = '<svg viewBox="0 0 384 180" role="img" aria-label="' + escapeText(key) + '">';
    for (let i = 0; i <= 3; i++) {
        const tick = low + (high - low) * i / 3;
        const value = log ? Math.exp(tick) : tick;
        const row = 150 - 134 * i / 3;
        svg += '<path d="M60 ' + row + 'h312" stroke="var(--rule)"/><text x="54" y="' +
            (row + 4) + '" text-anchor="end">' + metric(key, value) + '</text>';
    }
    for (const step of new Set([start, Math.round((start + end)/2), end])) {
        svg += '<text text-anchor="middle" x="' + x(step) + '" y="171">' + step + '</text>';
    }
    series.forEach((values, i) => {
        const color = i ? "var(--val)" : "var(--train)";
        const path = values.map(([s,v]) => x(s).toFixed(2) + "," + y(v).toFixed(2)).join(" ");
        svg += '<polyline fill="none" stroke="' + color + '" stroke-width="2" stroke-linejoin="round" points="' + path + '"/>';
        if (values.length < 60) for (const [s,v] of values) {
            svg += '<circle cx="' + x(s) + '" cy="' + y(v) + '" r="3" fill="' + color + '"/>';
        }
    });
    svg += '<path class="cursor" stroke="currentColor" opacity=".45"/></svg>';
    const best = data.best[key];
    const bestText = best ? 'Best validation ' + metric(key,best[1]) + ' · epoch ' + best[0] : "";
    const section = document.createElement("section");
    section.className = "plot";
    section.innerHTML = '<div class="line"><h3>' + escapeText(key[0].toUpperCase()+key.slice(1)) +
        '</h3><small>' + escapeText(bestText) + '</small></div>' + svg + '<output></output>';
    const graph = section.querySelector("svg");
    const show = step => {
        const readings = series.map((values, i) => {
            if (!values.length) return "";
            const [s,v] = values.reduce((a,b) => Math.abs(a[0]-step) <= Math.abs(b[0]-step) ? a : b);
            return '<span class="' + (i ? "val" : "train") + '">' + (i ? "Validation " : "Train ") +
                metric(key,v) + (epochMode ? ' · epoch ' : ' · step ') + s + '</span>';
        });
        section.querySelector("output").innerHTML = readings.join(" &nbsp; ");
        graph.querySelector(".cursor").setAttribute("d", "M" + x(step) + " 16V150");
    };
    graph.onpointermove = event => {
        const rect = graph.getBoundingClientRect();
        const fraction = ((event.clientX - rect.left) * 384 / rect.width - 60) / 312;
        hovered = {key, step: Math.max(start, Math.min(end, Math.round(start + fraction * (end - start))))};
        show(hovered.step);
    };
    graph.onpointerleave = () => {
        hovered = null;
        show(end);
    };
    show(hovered?.key === key ? Math.max(start, Math.min(end, hovered.step)) : end);
    return section;
}

function overview() {
    const last = data.epochs.at(-1);
    const train = last?.[1], validation = last?.[2];
    const test = data.rows.find(([label]) => label === "Held-out test")?.[1];
    let cards = test?.Accuracy != null ? card("Test accuracy", test.Accuracy, "Held-out data") :
        card("Step", data.step + " / " + (data.total || "—"), "Epoch " + data.epoch);
    if (validation?.loss != null) cards += card("Validation loss", number(validation.loss), "Epoch " + last[0]);
    if (train?.accuracy != null && validation?.accuracy != null) {
        cards += card("Accuracy gap", ((train.accuracy-validation.accuracy)*100).toFixed(2)+" pp", "Training − validation");
    }
    const lossValues = epochMode ? data.epochs.flatMap(e => [e[1].loss, e[2].loss]) :
        [...(data.training.loss || []), ...(data.validation.loss || [])].map(point => point[1]);
    const positive = lossValues.some(Number.isFinite) && lossValues.every(v => v == null || v > 0);
    const measured = data.epochs.filter(e => Number.isFinite(e[2].loss));
    const previous = measured.at(-2), recent = measured.at(-1);
    let insight = "";
    if (previous) {
        const change = recent[2].loss - previous[2].loss;
        const direction = change === 0 ? "was unchanged" : change < 0 ? "fell" : "rose";
        insight = "Validation loss " + direction + " from " + number(previous[2].loss) + " at epoch " +
            previous[0] + " to " + number(recent[2].loss) + " at epoch " + recent[0] + ".";
        if (recent[2].accuracy != null && recent[1].accuracy != null) {
            const gap = (recent[1].accuracy - recent[2].accuracy) * 100;
            insight += Math.abs(gap) < 0.005 ? " Training and validation accuracy match to two decimals." :
                " Training accuracy was " + Math.abs(gap).toFixed(2) + " percentage points " +
                (gap > 0 ? "higher" : "lower") + " than validation accuracy.";
        }
    }
    main.innerHTML = '<div class="cards">' + cards + '</div>' +
        (data.timing && !data.focused ? '<p class="hint">' + escapeText(data.timing) + '</p>' : "") +
        (insight ? '<p class="insight">' + escapeText(insight) + '</p>' : "") +
        (data.total && !data.duration ? bar("Progress", data.step/data.total, percent(data.step/data.total)) : "") +
        '<div class="line"><div class="tools"><span class="train">' +
        (data.smoothed && !epochMode ? "Training · smoothed over 20 batches" : "Training") +
        '</span>' + (measured.length ? '<span class="val">Validation</span>' : '') + '</div><div class="tools">' +
        toggle("steps","Steps",!epochMode) + toggle("epochs","Epochs",epochMode) +
        (positive ? toggle("log","Log loss",logarithmic) : "") + '</div></div><div class="plots"></div>' +
        table(data.rows) + (data.focused ? "" : network());
    const latest = data.inspections.at(-1);
    if (latest?.weight) {
        const w = latest.weight;
        main.insertAdjacentHTML("beforeend", '<div class="line"><span>Step ' + number(latest.step) +
            ' · Layer ' + number(w.layer) + ' · W[' + escapeText(w.coord.join(", ")) + '] ' +
            number(w.before) + ' → ' + number(w.after) + '</span>' + toggle("latest","Inspect update",false) + '</div>');
    }
    if (data.focused && data.activationNote) {
        main.insertAdjacentHTML("beforeend", '<p class="hint">' + escapeText(data.activationNote) +
            ' ReLU maps nonpositive inputs to zero.</p>');
    }
    const charts = main.querySelector(".plots");
    for (const key of Object.keys(data.training)) {
        if (data.focused && key !== "loss") continue;
        const chart = plot(key);
        if (chart) charts.append(chart);
    }
    if (!charts.childElementCount) charts.textContent = epochMode ? "Waiting for the first completed epoch." : "Waiting for measurements";
}

function networkView() {
    main.innerHTML = network();
    const layer = data.layers[layerIndex];
    if (!layer) {
        main.insertAdjacentHTML("beforeend", "<p>Layer statistics require sampled observations. Use the learning profile.</p>");
        return;
    }
    const weight = layer.parameters.find(p => p.name === "weights");
    const activation = layer.activation;
    let content = '<section><div class="line"><h3>' + escapeText(layer.layer_name) + '</h3><small>Step ' +
        number(layer.observation_step) + '</small></div><div class="cards">' +
        card("Input", layer.input_shape?.join(" × ")) + card("Output", layer.output_shape?.join(" × ")) +
        card("Parameters", data.network[layerIndex].count.toLocaleString()) +
        card("Activation RMS", number(activation?.rms)) + card("Input gradient RMS", number(layer.activation_gradient?.rms));
    if (weight) content += card("Weight gradient RMS", number(weight.gradient?.rms)) +
        card("Weight change (L2)", number(weight.update?.l2_norm)) + card("Update / weight norm", percent(weight.update_to_parameter_ratio));
    content += '</div>';
    const inactive = layer.activation_specific?.inactive_fraction;
    if (Number.isFinite(inactive)) {
        content += bar("Zero outputs", inactive, percent(inactive)) +
            disclosure("relu", "Why are some outputs zero?",
                "<p>ReLU maps nonpositive inputs to zero. This fraction counts values across the batch. One batch cannot establish persistent inactivity.</p>");
    }
    if (activation?.histogram) {
        const [edges, counts] = activation.histogram;
        const peak = Math.max(1, ...counts);
        content += '<h3>Activation distribution</h3><div class="hist">' + counts.map((count,i) =>
            '<i title="' + number(edges[i]) + ' to ' + number(edges[i+1]) + ' · ' + number(count) +
            ' values" style="height:' + 100*count/peak + '%"></i>').join("") +
            '</div><div class="line"><small>' + number(edges[0]) + '</small><small>' + number(edges.at(-1)) + '</small></div>';
    }
    const peak = Math.max(0,...data.layers.map(l => l.activation_gradient?.rms || 0));
    content += '</section><section><h3>Backward pass · input gradient RMS</h3>';
    for (const l of [...data.layers].reverse()) {
        const v = l.activation_gradient?.rms;
        content += bar(l.layer_name, v/peak, number(v));
    }
    main.insertAdjacentHTML("beforeend", content + '</section>');
}

function inspector() {
    const entries = data.inspections;
    const item = entries.find(r => r.step === inspectionStep) || entries.at(-1);
    if (!item) { main.textContent = "Waiting for a selected update"; return; }
    const sample = item.prediction;
    let content = '<div class="line"><h3>Recorded update</h3><select aria-label="Step">' +
        entries.map(r => '<option value="' + number(r.step) + '"' + (r === item ? ' selected' : '') + '>Step ' +
            number(r.step) + '</option>').join("") + '</select></div>';
    if (sample) {
        content += '<section><div class="line">' + (item.image ? '<canvas aria-label="First input"></canvas>' : '') +
            '<div><h3>First example · predicted ' + number(sample.predicted) + ' · target ' + number(sample.target) +
            '</h3><small>Target probability ' + percent(sample.target_probability) + '</small></div></div>';
        const ranked = item.probabilities?.map((v,i) => [i,v]).sort((a,b) => b[1]-a[1]) || sample.ranked;
        for (const [label,v] of ranked) content += bar("Class " + label + (label === sample.target ? " · target" : ""), v, percent(v));
        content += '</section>';
    } else {
        content += card("First output",number(item.output_value),
            item.target_value == null ? "" : "Target " + number(item.target_value));
        if (item.squared_error != null) content += card("Sample squared error",number(item.squared_error));
    }
    content += '<div class="cards">' + (sample ? card("Sample loss", number(sample.sample_loss),
        "−ln(" + number(sample.target_probability) + ") · clipped") : "") + card("Batch loss",number(item.loss)) + '</div>';
    let gradients = '<p>RMS measures the typical size of the gradient passed to the previous layer.</p>';
    const peak = Math.max(0,...item.layers.map(l => l.gradient_rms));
    for (const l of [...item.layers].reverse()) gradients += bar(l.index + " " + l.name, l.gradient_rms/peak, number(l.gradient_rms));
    content += '<section>' + disclosure("gradients", "Backward pass · input gradient RMS", gradients);
    const w = item.weight;
    if (w) {
        content += '</section><section><h3>' + escapeText(item.optimizer) + ' · layer ' + number(w.layer) +
            ' · weights[' + escapeText(w.coord.join(", ")) + ']</h3><p>Batch gradient ' + number(w.gradient) +
            ' · largest magnitude in ' + (w.target_column != null ? "target column " + number(w.target_column) : "this matrix") +
            '</p><div class="cards">' + card("Before", number(w.before)) + card("Change",number(w.after-w.before)) +
            card("After",number(w.after)) + '</div>';
        let calculation = item.gradientTrace ? '<p>' + escapeText(item.gradientTrace) + '</p>' : "";
        if (w.moments) {
            const [m,v,eps] = w.moments.map(number);
            calculation += '<p>Bias-corrected moments · mean gradient ' + m + ' · mean squared gradient ' + v +
                '</p><code>' + number(w.before) + ' − ' + number(w.lr) + ' × (' + m + ') / (√' + v + ' + ' + eps + ') ≈ ' + number(w.after) + '</code>';
        } else if (w.lr != null) {
            const velocity = w.momentum ? " + " + number(w.momentum[0]) + " × (" + number(w.momentum[1]) + ")" : "";
            calculation += '<code>' + number(w.before) + velocity + ' − ' + number(w.lr) + ' × (' + number(w.gradient) + ') ≈ ' + number(w.after) + '</code>';
        }
        if (calculation) content += disclosure("math", "How this weight changed", calculation);
    }
    main.innerHTML = content + '</section>';
    main.querySelector("select").onchange = event => { inspectionStep = Number(event.target.value); draw(); };
    if (item.image && sample) {
        const canvas = main.querySelector("canvas");
        canvas.width = item.image[0].length;
        canvas.height = item.image.length;
        const ctx = canvas.getContext("2d");
        item.image.forEach((row,y) => row.forEach((value,x) => {
            const shade = Math.round(255*Math.max(0,Math.min(value,1)));
            ctx.fillStyle = "rgb(" + [shade,shade,shade].join(",") + ")";
            ctx.fillRect(x,y,1,1);
        }));
    }
}

function diagnostics() {
    const findings = data.findings.map(f => {
        const excess = f.code === "loss_spike" && f.threshold > 0 ? percent(f.observed_value / f.threshold - 1) + " above threshold" : "";
        return '<article><div class="line"><h3>' + escapeText(f.code.replaceAll("_"," ")) +
            '</h3><small>Latest step ' + number(f.step) + ' · occurrences ' + number(f.occurrences) +
            '</small></div><p>' + escapeText(f.explanation) + '</p><div class="cards">' +
            card("Observed",number(f.observed_value),excess) + card("Threshold",number(f.threshold)) +
            '</div><b>Suggested investigation</b><p>' + escapeText(f.action) + '</p></article>';
    }).join("") || "No findings recorded.";
    main.innerHTML = (data.timing ? '<p class="hint">' + escapeText(data.timing) + '</p>' : "") + findings;
}

function draw() {
    deferred = false;
    if (guide.dataset.tab !== tab) {
        guide.dataset.tab = tab;
        guide.innerHTML = "<summary>How to read " + tab + "</summary><p>" + guides[tab] + "</p>";
        guide.open = opened.has(tab);
    }
    const active = document.activeElement;
    const focus = main.contains(active) ? [active.dataset.action, active.dataset.layer, active.tagName] : null;
    for (const button of nav.children) {
        button.setAttribute("aria-pressed", button.dataset.action === tab);
    }
    ({Overview:overview, Network:networkView, Inspector:inspector, Diagnostics:diagnostics})[tab]();
    if (focus) {
        const equivalent = [...main.querySelectorAll("button,select")].find(el =>
            el.dataset.action === focus[0] && el.dataset.layer === focus[1] && el.tagName === focus[2]);
        equivalent?.focus({preventScroll:true});
    }
}

function receive(frame) {
    const newRun = frame.run !== data?.run;
    const newPause = frame.paused && (!data?.paused || frame.step !== data.step || newRun);
    if (newRun) {
        expanded.clear();
        layerIndex = 0;
        inspectionStep = 0;
        hovered = null;
    }
    if (newPause) inspectionStep = frame.step;
    const sameRecord = !newRun && !newPause && data.inspections.length === frame.inspections.length &&
        data.inspections.at(-1)?.step === frame.inspections.at(-1)?.step;
    data = frame;
    if (!nav.children.length) nav.innerHTML = tabs.map(name => toggle(name,name,name === tab)).join("");
    const diagnosticsButton = nav.querySelector('[data-action="Diagnostics"]');
    diagnosticsButton.textContent = data.findings.length ? "Diagnostics (" + data.findings.length + ")" : "Diagnostics";
    banner.hidden = !data.paused;
    if (newPause) {
        banner.innerHTML = 'Paused at step ' + number(data.step) + ' · Press ' + (data.resumeKey === "Enter" ? "Enter" : "Space") + ' in the terminal to resume. ' +
            toggle("paused","Inspect this update",false);
    }
    document.querySelector("#status").textContent = data.duration ? data.title.replace(/^VanillaNets +/, "") + " · " + data.duration :
        (data.paused ? "Paused · step " : "Step ") + data.step + " / " + data.total +
        (data.eta == null || data.paused ? "" : " · ETA " + Math.ceil(data.eta) + "s");
    if (tab === "Inspector" && sameRecord) return;
    if (pressed) deferred = true;
    else draw();
}

main.addEventListener("pointerdown", () => { pressed = true; });
function release() {
    pressed = false;
    if (deferred) setTimeout(() => { if (deferred && !pressed) draw(); }, 0);
}
window.addEventListener("pointerup", release);
window.addEventListener("pointercancel", release);
window.addEventListener("blur", release);
document.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    const action = button.dataset.action;
    hovered = null;
    if (action === "paused") { tab = "Inspector"; inspectionStep = data.step; }
    if (action === "latest") { tab = "Inspector"; inspectionStep = data.inspections.at(-1)?.step; }
    if (tabs.includes(action)) tab = action;
    if (button.dataset.layer != null) { layerIndex = Number(button.dataset.layer); tab = "Network"; }
    if (action === "log") logarithmic = !logarithmic;
    if (action === "epochs" || action === "steps") epochMode = action === "epochs";
    draw();
});

window.addEventListener("message", event => receive(event.data));
api.postMessage("ready");
