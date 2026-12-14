#!/usr/bin/env node
/*
 * Draugr eğitim kartları: derin gök cisimleri (galaksi, bulutsu, küme, süpernova kalıntısı) ve kompakt cisimler
 * (pulsar, magnetar, kara delik). Her cisim için sitedeki şablon anlatımı (Türkçe ve İngilizce) ve modelin
 * girdisi olacak düz "olgular": cismin katalog alanları + LichSpec'in türettiği değerler.
 *
 *   node data/narrate_deep.js <LichSpec>/web/js/deepsky.js <LichSpec>/web/data > out/deep_cards.jsonl
 *
 * LichSpec'in kendi deepsky.js'i ve src/draugr.js'in narrateDeep / narrateCompact işlevleri kullanılır;
 * hiçbir cümle burada yazılmaz. Sayılar sitede gördüğü biçimde yazılır ("2,51 milyon ışık yılı").
 */
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const [deepJs, dataDir] = process.argv.slice(2);
if (!deepJs || !dataDir) {
  process.stderr.write("kullanım: node data/narrate_deep.js <deepsky.js> <web/data klasörü>\n");
  process.exit(1);
}
const draugrCode = fs.readFileSync(path.join(__dirname, "..", "src", "draugr.js"), "utf8");
const deepCode = fs.readFileSync(deepJs, "utf8");
const json = (f) => JSON.parse(fs.readFileSync(path.join(dataDir, f), "utf8"));
const files = { "data/deep_sky.json": json("deep_sky.json"), "data/compact.json": json("compact.json") };

async function load(lang) {
  const EN = lang === "en";
  const window = { LichI18n: { lang, EN, L: (tr, en) => (EN ? en : tr), locale: EN ? "en-US" : "tr-TR" } };
  const ctx = { window, fetch: async (u) => ({ json: async () => files[u] }), Promise, console };
  vm.runInNewContext(deepCode, ctx);
  vm.runInNewContext(draugrCode, ctx);
  await window.LichDeep.load();
  // Anlatımın andığı kaynakları topla (modelin girdisine "kaynak" olarak girer: her değer kaynağını söyler)
  const DS = window.LichDeep, src0 = DS.source, cite0 = DS.cite;
  window.kaynaklar = [];
  DS.source = (k) => { const x = src0(k); if (x && x.short) window.kaynaklar.push(x.short); return x; };
  DS.cite = (x) => { const t = cite0(x); if (t) window.kaynaklar.push(t); return t; };
  return window;
}

const plain = (h) => h.replace(/<[^>]+>/g, "").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">")
  .replace(/&quot;/g, '"').replace(/&#39;/g, "'");
const r = (x, n) => (x == null || !isFinite(x) ? undefined : +Number(x).toPrecision(n));
// Modelin girdisine girmeyen iç ve çizim alanları
const SKIP = new Set(["kind", "dec", "ra", "de", "pa", "note", "note_en", "alias", "tr_alias", "en", "ids", "as", "ty", "comp", "comp_en"]);

/** Modelin girdisi: yalnızca var olan değerler. Adlar ve notlar ayrı alanlarda (cevap onları aynen kullanır). */
function facts(o, card, cardEn, kaynak) {
  const f = { kind: o.kind === "dso" ? "derin_gok" : "kompakt" };
  for (const [k, v] of Object.entries(o)) {
    if (k.startsWith("_") || SKIP.has(k) || v == null || v === "") continue;
    f[k] = typeof v === "number" ? r(v, 6) : v;
  }
  f.name = card.title;
  if (cardEn.title !== card.title) f.name_en = cardEn.title;
  if (card.ids.length) f.ids = card.ids.slice(0, 4);
  if (card.d.comp) f.yoldas = card.d.comp;
  const d = card.d;
  const dv = { ly: r(d.ly, 4), ly_e: r(d.ly_e, 3), size_ly: r(d.size_ly, 3), z: r(d.z, 3), rs_km: r(d.rs_km, 3),
    rs_au: r(d.rs_au, 3), rate: r(d.rate, 4), edot_sun: r(d.edot_sun, 2), b_earth: r(d.b_earth, 1),
    a_deg: o.a >= 60 ? r(o.a / 60, 3) : undefined,
    moon_x: o.a ? r(o.a / 31, 3) : undefined, feh_x: o.feh != null ? r(10 ** o.feh, 3) : undefined,
    mass_lm: o.lm != null ? r(10 ** o.lm, 3) : undefined, mass_lhi: o.lhi != null ? r(10 ** o.lhi, 3) : undefined,
    age_yr: o.kind === "dso" && o.age != null ? r(o.age * 1e6, 4) : undefined, pb_h: o.pb ? r(o.pb * 24, 4) : undefined };
  f.derived = Object.fromEntries(Object.entries(dv).filter(([, v]) => v !== undefined));
  if (d.assoc && d.assoc.length) f.iliskili = d.assoc.map((x) => x.text);
  if (d.src && d.src.short) kaynak.unshift(d.src.short);
  const k = [...new Set(kaynak)];
  if (k.length) f.kaynak = k;
  if (o.note || o.note_en) f.note = { tr: o.note, en: o.note_en };
  return f;
}

(async () => {
  const W = { tr: await load("tr"), en: await load("en") };
  const all = (w) => {
    const out = [];
    // load() sonrası nesnelere byId ile ulaşılır; listeyi veri dosyasının sırasından kur
    for (const row of files["data/deep_sky.json"].objects) out.push(w.LichDeep.byId(row[0]));
    for (const x of files["data/compact.json"].objects) out.push(w.LichDeep.byId(x.id));
    return out;
  };
  const tr = all(W.tr), en = all(W.en);
  let n = 0, bos = 0;
  const seen = new Set();
  for (let i = 0; i < tr.length; i++) {
    const a = tr[i], b = en[i];
    if (!a || !b || seen.has(a)) continue;
    seen.add(a);
    const ca = W.tr.LichDeep.card(a), cb = W.en.LichDeep.card(b);
    const fn = a.kind === "dso" ? "narrateDeep" : "narrateCompact";
    W.tr.kaynaklar.length = 0;
    const ntr = W.tr.Draugr[fn](a, ca).map(plain), nen = W.en.Draugr[fn](b, cb).map(plain);
    if (ntr.length < 2) { bos++; continue; }          // yalnızca başlık satırı olan cisimler (ör. adsız karanlık bulutsu) atlanır
    const out = { id: `${a.kind === "dso" ? "dso" : "cmp"}:${a.id}`, stratum: a.kind === "dso" ? `dso_${a._g}` : `cmp_${a.k}`,
      facts: facts(a, ca, cb, [...W.tr.kaynaklar]), narration_tr: ntr.join("\n"), narration_en: nen.join("\n") };
    process.stdout.write(JSON.stringify(out) + "\n");
    n++;
  }
  process.stderr.write(`${n} kart yazıldı, ${bos} cisim tek satırlık olduğu için atlandı\n`);
})();
