#!/usr/bin/env node
/*
 * Draugr eğitim çiftleri: her yıldız kartı için şablon anlatımı (Türkçe ve İngilizce) ve
 * dil modelinin girdisi olacak düz "olgular" (kartın ölçülmüş alanları + Draugr'un türettiği değerler).
 *
 *   node data/narrate_batch.js out/cards.jsonl [bright_stars.json] > out/pairs.jsonl
 *
 * Girdi: collect_gaia.py'nin cards.jsonl'i ve isteğe bağlı olarak LichSpec'in web/data/bright_stars.json'u
 * (Hipparcos + Gaia DR3, adlı yıldızlar). src/draugr.js'in kendisi kullanılır; hiçbir cümle burada yazılmaz.
 */
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const code = fs.readFileSync(path.join(__dirname, "..", "src", "draugr.js"), "utf8");
function load(lang) {
  const EN = lang === "en";
  const window = { LichI18n: { lang, EN, L: (tr, en) => (EN ? en : tr), locale: EN ? "en-US" : "tr-TR" } };
  vm.runInNewContext(code, { window });
  return window.Draugr;
}
const D = { tr: load("tr"), en: load("en") };
const plain = (h) => h.replace(/<[^>]+>/g, "").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">");
const r = (x, n) => (x == null || !isFinite(x) ? undefined : +Number(x).toPrecision(n));

/** Modelin girdisi: yalnızca var olan değerler, kaynaklarıyla. Uydurma alan yok. */
function facts(s, d) {
  const f = {};
  const keep = ["name", "desig", "con", "hip", "gaia", "v", "bv", "g", "bprp", "plx", "eplx", "sp", "teff", "logg", "mh",
    "rad", "teff_s", "logg_s", "mh_s", "fem", "alpha", "ca", "mg", "si", "ti", "rv", "ruwe", "lumf", "mass", "age", "var"];
  for (const k of keep) if (s[k] != null && s[k] !== "") f[k] = s[k];
  f.origin = s._origin === "gaia" ? "gaia_dr3" : "hipparcos";
  if (s._spec_skip) f.spec_dropped = s._spec_skip.why;   // GSP-Spec atıldı: "fixed" ya da "edge"
  const dv = {
    dist_pc: r(d.dist_pc, 4), dist_ly: r(d.dist_ly, 4), dist_err_pct: r(d.dist_err_pct, 3), dist_uncertain: d.dist_uncertain || undefined,
    absmag: r(d.absmag, 4), lum_v_sun: r(d.lum_sun, 4), teff: r(d.teff, 5), teff_from_colour: (d.teff_est && !d.teff_sp) || undefined, teff_from_sp: d.teff_sp || undefined,
    cls: d.cls || undefined, cls_from_teff: d.cls_est || undefined, lum_class: d.lum ? d.lum.code : undefined,
    lum_class_from_logg: d.lum && d.lum.logg ? true : undefined, mh: r(d.mh, 3), X: r(d.X, 3), Y: r(d.Y, 3), Z: r(d.Z, 3),
  };
  f.derived = Object.fromEntries(Object.entries(dv).filter(([, v]) => v !== undefined));
  return f;
}

function pair(id, stratum, card, extra) {
  const out = { id, stratum };
  for (const lang of ["tr", "en"]) {
    const s = D[lang].cleanSpec({ ...card });
    const d = D[lang].derive(s);
    if (lang === "en") out.facts = facts(s, d);
    out["narration_" + lang] = D[lang].narrate(s, d).map(plain).join("\n");
  }
  if (extra) out.extra = extra;
  return out;
}

const [cardsPath, brightPath] = process.argv.slice(2);
let n = 0;
const w = (o) => { process.stdout.write(JSON.stringify(o) + "\n"); n++; };
if (cardsPath === "--facts") {
  // Yeniden anlatım: önceki çıktının satırları ({id, stratum, facts}), örneğin lm/zengin.py takımyıldız ekledikten sonra.
  for (const line of fs.readFileSync(brightPath, "utf8").split("\n")) {
    if (!line.trim()) continue;
    const c = JSON.parse(line);
    const s = { ...c.facts };
    for (const k of ["derived", "origin", "spec_dropped"]) delete s[k];
    if (c.facts.origin === "gaia_dr3") s._origin = "gaia";
    const o = pair(c.id, c.stratum, s, c.extra);
    if (c.facts.spec_dropped) o.facts.spec_dropped = c.facts.spec_dropped;
    w(o);
  }
} else if (cardsPath) {
  for (const line of fs.readFileSync(cardsPath, "utf8").split("\n")) {
    if (!line.trim()) continue;
    const c = JSON.parse(line);
    w(pair(c.id, c.stratum, c.card, c.extra));
  }
}
if (brightPath && cardsPath !== "--facts") {
  const B = JSON.parse(fs.readFileSync(brightPath, "utf8"));
  const rows = (cols, arr, origin) => arr.map((a) => {
    const s = {};
    cols.forEach((k, i) => { if (a[i] != null && k !== "alias" && k !== "tr") s[k] = a[i]; });
    if (origin) s._origin = origin;
    return s;
  });
  for (const s of rows(B.meta.cols, B.stars)) w(pair(s.hip ? `hip:${s.hip}` : `name:${s.name}`, "hipparcos_parlak", s));
  for (const s of rows(B.meta.extra_cols, B.extra, "gaia")) w(pair(`gaia:${s.gaia}`, "unlu_gaia", s));
}
process.stderr.write(`${n} çift yazıldı\n`);
