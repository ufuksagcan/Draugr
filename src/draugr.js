/*
 * Draugr (şablon sürüm) — yalnızca ölçülmüş/katalog verilerinden Türkçe ya da İngilizce anlatım üretir
 * (LichI18n'in seçtiği dilde; her cümle iki dilli yazılır: L("Türkçe", "English")).
 * Bir alan yoksa o cümle hiç yazılmaz; hiçbir değer uydurulmaz.
 * Türetilmiş (hesaplanmış) değerler "≈" ile ve kaynağı belirtilerek gösterilir.
 *
 * Poltergeist ön tahmini: tayf sınıfından beklenen tipik soğurma çizgileri.
 * Bu bir ölçüm değildir; gerçek Poltergeist modeli tayf üzerinden çalışacak.
 */
(function (global) {
  "use strict";

  const { L, EN, locale } = global.LichI18n;
  const LY_PER_PC = 3.26156;
  const Z_SUN = 0.0134; // Asplund+2009 güneş metal kütle oranı

  // noun: adı zaten bir ad öbeği ("karbon yıldızı"), arkasına "yıldız" eklenmez. phrase: cümledeki hazır söyleyiş.
  const CLASS_INFO = {
    O: { name: L("O tipi", "O-type"), color: "#9bb0ff", desc: L("çok sıcak, mavi-mor", "very hot, blue-violet"), t: [30000, 50000] },
    B: { name: L("B tipi", "B-type"), color: "#aabfff", desc: L("sıcak, mavi-beyaz", "hot, blue-white"), t: [10000, 30000] },
    A: { name: L("A tipi", "A-type"), color: "#cad7ff", desc: L("beyaz", "white"), t: [7500, 10000] },
    F: { name: L("F tipi", "F-type"), color: "#f8f7ff", desc: L("sarımsı beyaz", "yellowish white"), t: [6000, 7500] },
    G: { name: L("G tipi", "G-type"), color: "#fff4ea", desc: L("sarı (Güneş gibi)", "yellow, Sun-like"), t: [5200, 6000] },
    K: { name: L("K tipi", "K-type"), color: "#ffd2a1", desc: L("turuncu", "orange"), t: [3700, 5200] },
    M: { name: L("M tipi", "M-type"), color: "#ffad60", desc: L("kırmızı, soğuk", "cool, red"), t: [2400, 3700] },
    C: { name: L("karbon yıldızı", "carbon star"), color: "#ff8a4c", desc: L("karbonca zengin, kırmızı", "carbon-rich, red"), noun: true, t: [2500, 3500] },
    S: { name: L("S tipi", "S-type"), color: "#ff9a5a", desc: L("zirkonyumca zengin, kırmızı", "zirconium-rich, red"), t: [2500, 3500] },
    W: { name: "Wolf-Rayet", color: "#9bb0ff", desc: L("çok sıcak, güçlü rüzgârlı", "very hot, windy"), t: [30000, 200000] },
    D: { name: L("beyaz cüce", "white dwarf"), color: "#e5ecff", desc: L("çökmüş yıldız çekirdeği", "collapsed stellar core"), noun: true,
      phrase: L("bir beyaz cüce, yani çökmüş bir yıldız çekirdeği", "a white dwarf, the collapsed core of a star"), t: [5000, 80000] },
  };
  /** İngilizcede belirsiz tanımlık: "an orange K-type star", "a white A-type star", "an F-type star", "an HII region". */
  const art = (w) => (/^(?:[aeiou]|[AEFHILMNORSX](?:-|\b)|HII)/i.test(w) && !/^(?:u[nst]i|eu|one)/i.test(w) ? "an" : "a");
  /** İngilizcede cins adla biten cisim adlarının önüne "the": "the Andromeda Galaxy", "the Crab Pulsar", "the Pleiades".
   *  "M31", "Cygnus X-1", "Omega Centauri", "Bode's Galaxy" ve parantez içi (W50 (Manatee Nebula)) artikelsiz. */
  const THE_HEAD = /^(?:galax(?:y|ies)|nebula|cluster|cloud|loop|ring|merger|remnant|pulsar|star|pleiades|hyades|beehive|pinwheel|spiral|sword|twins|coathanger|eyes|guitar|triplet)$/i;
  function the(t) {
    if (!EN || !t) return "";
    const words = t.replace(/\s*\(.*\)\s*$/, "").split(/\s+/);
    if (/^\p{Lu}[\p{L}-]*'s$/u.test(words[0]) && words[0] !== "Cat's") return "";   // Bode's Galaxy, Barnard's Loop
    return THE_HEAD.test(words[words.length - 1]) ? "the " : "";
  }
  /** İngilizce: "an A-type star", "a carbon star", "a white dwarf" (kartın çizgi listesi başlığı için). */
  const starKind = (i) => (i ? `${art(i.name)} ${i.name}${i.noun ? "" : " star"}` : L("bir yıldız", "a star"));
  /** "beyaz bir A tipi yıldız" / "a white A-type star". */
  function classPhrase(i) {
    if (i.phrase) return i.phrase;
    return L(`${i.desc} bir ${i.name}${i.noun ? "" : " yıldız"}`, `${art(i.desc)} ${i.desc} ${i.name}${i.noun ? "" : " star"}`);
  }

  // Spektral sınıfa göre beklenen baskın çizgiler (standart MK sınıflandırma ölçütleri).
  const LINES = {
    O: [["He II", L("4686 Å — iyonlaşmış helyum, yalnızca en sıcak yıldızlarda", "4686 Å — ionised helium, only in the hottest stars")], ["He I", L("4471 Å — nötr helyum", "4471 Å — neutral helium")], ["N III, C III", L("yüksek iyonlaşmış azot/karbon", "highly ionised nitrogen/carbon")], ["H (Balmer)", L("zayıf; hidrojen büyük ölçüde iyonlaşmış", "weak; hydrogen is mostly ionised")]],
    B: [["He I", L("4026, 4471 Å — B2 civarında en güçlü", "4026, 4471 Å — strongest around B2")], ["H (Balmer)", L("Hβ, Hγ, Hδ — geç B'ye doğru güçlenir", "Hβ, Hγ, Hδ — grow stronger towards late B")], ["Si II / Si III", L("silisyum iyonları", "silicon ions")], ["Mg II", L("4481 Å — magnezyum", "4481 Å — magnesium")]],
    A: [["H (Balmer)", L("Hα 6563, Hβ 4861 Å — A0'da en güçlü hidrojen çizgileri", "Hα 6563, Hβ 4861 Å — the strongest hydrogen lines, at A0")], ["Ca II K", L("3934 Å — zayıf, geç A'ya doğru belirginleşir", "3934 Å — weak, stands out towards late A")], ["Mg II", "4481 Å"], ["Fe II, Si II", L("iyonlaşmış metaller", "ionised metals")]],
    F: [["Ca II H & K", L("3968 / 3934 Å — belirgin biçimde güçlü", "3968 / 3934 Å — markedly strong")], ["H (Balmer)", L("A tipine göre zayıflamış", "weaker than in A-type stars")], ["Fe I, Fe II, Cr", L("metal çizgileri artıyor", "metal lines increase")], [L("CH G-bandı", "CH G band"), L("4300 Å — görünmeye başlar", "4300 Å — starts to show")]],
    G: [["Ca II H & K", L("en güçlü çizgiler", "the strongest lines")], [L("Fe I ve nötr metaller", "Fe I and neutral metals"), L("yüzlerce ince çizgi", "hundreds of narrow lines")], [L("CH G-bandı", "CH G band"), L("4300 Å — karbon-hidrojen molekülü", "4300 Å — carbon-hydrogen molecule")], ["Mg b, Na I D", L("5175 Å üçlüsü, 5890/5896 Å sodyum", "5175 Å triplet, 5890/5896 Å sodium")]],
    K: [["Ca I", L("4227 Å — nötr kalsiyum güçlü", "4227 Å — strong neutral calcium")], ["Fe I, Ti I", L("nötr metaller baskın", "neutral metals dominate")], ["Na I D, Mg b", L("sodyum ve magnezyum", "sodium and magnesium")], ["TiO", L("geç K'da titanyum oksit bantları başlar", "titanium oxide bands begin in late K")]],
    M: [[L("TiO bantları", "TiO bands"), L("titanyum oksit — tayfı belirleyen moleküler bantlar", "titanium oxide — the molecular bands that define the spectrum")], ["VO, CaH", L("vanadyum oksit, kalsiyum hidrür", "vanadium oxide, calcium hydride")], ["Ca I, Na I, K I", L("nötr alkali/toprak alkali metaller", "neutral alkali and alkaline-earth metals")], ["H (Balmer)", L("çok zayıf", "very weak")]],
    C: [[L("C₂ Swan bantları", "C₂ Swan bands"), L("karbon molekülü", "carbon molecule")], ["CN, CH", L("siyanojen ve metilidin", "cyanogen and methylidyne")], ["Na I D", L("sodyum", "sodium")]],
    S: [[L("ZrO bantları", "ZrO bands"), L("zirkonyum oksit", "zirconium oxide")], ["LaO, YO", L("s-süreci elementleri", "s-process elements")], ["TiO", L("zayıf", "weak")]],
    W: [[L("He II, N III–V veya C III–IV", "He II, N III–V or C III–IV"), L("geniş salma çizgileri", "broad emission lines")]],
    D: [[L("H (Balmer) veya He I", "H (Balmer) or He I"), L("basınçla genişlemiş çizgiler (DA/DB)", "pressure-broadened lines (DA/DB)")]],
  };

  const LUM_CLASS = [
    ["0", L("hiperdev", "hypergiant")], ["Ia", L("parlak süperdev", "luminous supergiant")], ["Iab", L("süperdev", "supergiant")], ["Ib", L("süperdev", "supergiant")],
    ["III", L("dev", "giant")], ["II", L("parlak dev", "bright giant")], ["IV", L("altdev", "subgiant")], ["VI", L("altcüce", "subdwarf")], ["V", L("anakol (cüce)", "main sequence (dwarf)")], ["I", L("süperdev", "supergiant")],
  ];

  function fmt(x, nd = 1) {
    if (x === null || x === undefined || !isFinite(x)) return "—";
    if (Math.abs(x) < 0.5 * Math.pow(10, -nd)) x = 0;
    return Number(x).toLocaleString(locale, { minimumFractionDigits: nd, maximumFractionDigits: nd });
  }
  function fmtInt(x) {
    return x == null || !isFinite(x) ? "—" : Math.round(x).toLocaleString(locale);
  }
  /** Uzaklık: yakın yıldızlarda bir ondalık (Proxima 4,2 ışık yılı), uzaktakilerde tam sayı. */
  function fmtDist(x) {
    return x != null && x < 10 ? fmt(x, 1) : fmtInt(x);
  }

  /** B-V → Teff (Ballesteros 2012, siyah cisim yaklaşımı). */
  function teffFromBV(bv) {
    if (bv == null || !isFinite(bv) || bv < -0.4 || bv > 2.2) return null;
    return 4600 * (1 / (0.92 * bv + 1.7) + 1 / (0.92 * bv + 0.62));
  }
  /** O ve B tipi yıldızlarda tayf alt türünden yüzey sıcaklığı (Pecaut & Mamajek 2013, anakol tablosu).
   *  Renk (B−V, BP−RP) ~15.000 K üstünde doyar; Gaia'nın RVS ve fotometri modelleri de bu yıldızlarda sıcaklığı
   *  çok düşük verir (Spica'ya 14.500 K gibi). Bu yüzden sıcak yıldızlarda tayf türü esas alınır. */
  const SP_TEFF = { O: [[3, 44900], [4, 42900], [5, 41400], [6, 39500], [7, 37100], [8, 35100], [9, 33300], [9.5, 31900]],
    B: [[0, 31400], [0.5, 29000], [1, 26000], [1.5, 24500], [2, 20600], [2.5, 18500], [3, 17000], [4, 16400], [5, 15700],
      [6, 14500], [7, 14000], [8, 12300], [9, 10700], [9.5, 10400]] };
  function teffFromSpType(sp) {
    const m = (sp || "").trim().match(/^([OB])(\d(?:\.\d)?)?/);
    if (!m) return null;
    const t = SP_TEFF[m[1]], x = m[2] != null ? +m[2] : (m[1] === "O" ? 7 : 5);
    let best = t[0];
    for (const r of t) if (Math.abs(r[0] - x) < Math.abs(best[0] - x)) best = r;
    return best[1];
  }
  function classFromTeff(t) {
    if (!t) return null;
    if (t >= 30000) return "O";
    if (t >= 10000) return "B";
    if (t >= 7500) return "A";
    if (t >= 6000) return "F";
    if (t >= 5200) return "G";
    if (t >= 3700) return "K";
    return "M";
  }

  function parseSp(sp) {
    if (!sp) return { cls: null, lum: null };
    const s = sp.trim();
    let cls = null;
    // "DA2", "WC8", "C5,4", "kA2hA5mA7V"…
    const m = s.match(/^(?:sd|d|g|k[A-Z]\d?\S*?h)?([OBAFGKMCSWD])/);
    if (m) cls = m[1];
    let lum = null;
    // tayf alt tipinden (ör. "M1-2") sonraki ilk Roma rakamı grubu
    const rest = s.replace(/^[^OBAFGKMCSWD]*[OBAFGKMCSWD][\d.\-\/]*/, "");
    const lm = rest.match(/^\s*(?:\/)?(Iab|Ia0|Ia|Ib|III|II|IV|VI|V|I|0)/);
    if (lm) {
      const code = lm[1] === "Ia0" ? "0" : lm[1];
      const hit = LUM_CLASS.find(([c]) => c === code);
      if (hit) lum = { code: hit[0], name: hit[1] };
    }
    return { cls, lum };
  }

  /**
   * Gaia DR3 GSP-Spec (RVS tayfı) atmosfer değerlerini güvenilmez oldukları iki durumda yok say; kart o zaman
   * Gaia fotometrisine (GSP-Phot) ya da renge döner. İkisi de Gaia'nın kendi kalite bayraklarının tanımından
   * (Recio-Blanco ve ark. 2023, A&A 674, A29, Tablo C.5 ve C.8):
   *  - Tam olarak Teff = 4250 K ve log g = 1,5: KMgiantPar bayrağı (soğuk K/M devleri) konmuş yıldızların ortak
   *    değeri, ölçüm değil. Bu katalogda 300'ü aşkın yıldızda aynı; Barnard Yıldızı gibi kırmızı cüceler de içinde.
   *  - Teff ≤ 3500 K: model ızgarasının kenarı (extrapol bayrağı). Kırmızı cücelerde log g 3,5–4 ve [M/H] çok
   *    düşük çıkıyor (gerçekte log g ≈ 5).
   */
  const SPEC_KEYS = ["teff_s", "logg_s", "mh_s", "fem", "alpha", "ca", "mg", "si", "ti"];
  function cleanSpec(s) {
    if (s.teff_s == null || s.teff_s === "") return s;
    const teff = +s.teff_s, logg = s.logg_s == null || s.logg_s === "" ? null : +s.logg_s;
    const why = teff === 4250 && logg === 1.5 ? "fixed" : teff <= 3500 ? "edge" : null;
    if (!why) return s;
    s._spec_skip = { why, teff, logg };
    for (const k of SPEC_KEYS) delete s[k];
    return s;
  }

  const RVS = L("Gaia DR3 RVS tayfı", "Gaia DR3 RVS spectrum");
  /** Tüm türetilmiş büyüklükleri tek yerde hesapla. Kaynaklar `src` alanında. */
  function derive(s) {
    const d = { src: {} };
    const sp = parseSp(s.sp);
    d.cls = sp.cls;
    d.lum = sp.lum;

    // Uzaklık: Hipparcos paralaksı (yalnızca anlamlıysa)
    if (s.plx && s.plx > 0 && (!s.eplx || s.plx / s.eplx > 3)) {
      if (s.eplx && s.plx / s.eplx < 8) d.dist_err_pct = (100 * s.eplx) / s.plx;
      d.dist_pc = 1000 / s.plx;
      d.dist_ly = d.dist_pc * LY_PER_PC;
      d.src.dist = s._origin === "gaia" ? L("Gaia DR3 paralaksı", "Gaia DR3 parallax") : L("Hipparcos paralaksı", "Hipparcos parallax");
      if (s.v != null) {
        d.absmag = s.v - 5 * Math.log10(d.dist_pc / 10);
        d.lum_sun = Math.pow(10, -0.4 * (d.absmag - 4.83)); // görsel ışınım gücü, sönümleme ihmal
      }
    } else if (s.plx && s.plx > 0) {
      d.dist_uncertain = true;
    }

    // Sıcaklık: önce Gaia RVS tayfı (GSP-Spec), sonra Gaia GSP-Phot, sonra B-V
    if (s.teff_s) { d.teff = s.teff_s; d.src.teff = RVS; }
    else if (s.teff) { d.teff = s.teff; d.src.teff = L("Gaia DR3 fotometri", "Gaia DR3 photometry"); }
    else if (s.bv != null) { d.teff = teffFromBV(s.bv); d.teff_est = true; d.src.teff = L("B−V renginden tahmin", "estimated from the B−V colour"); }
    else if (s.bprp != null && s.bprp > 0.39 && s.bprp < 1.5 && !s.dusty) {   // dusty: rengi kendi tozundan
      const C = s.bprp;
      d.teff = 5040 / (0.4929 + 0.5092 * C - 0.0353 * C * C); d.teff_est = true;
      d.src.teff = L("BP−RP renginden tahmin, toz ihmal", "estimated from the BP−RP colour, dust ignored");
    }
    const spTeff = teffFromSpType(s.sp);
    if (spTeff && (!d.teff || d.teff < 0.8 * spTeff)) {
      d.teff = spTeff; d.teff_est = true; d.teff_sp = true;
      d.src.teff = L("tayf türünden tahmin; renk ve Gaia modelleri bu kadar sıcak yıldızlarda güvenilmez",
        "estimated from the spectral type; colour and Gaia's models are unreliable for stars this hot");
    } else if (sp.cls === "W" && d.teff_est) { d.teff = null; d.teff_est = false; delete d.src.teff; }

    // Işınım sınıfı tayf türünde yoksa ölçülen yüzey çekiminden (log g) kaba sınıf
    const logg = s.logg_s ?? s.logg;
    if (!d.lum && logg != null) {
      // base: anlatımdaki ad ("ölçülen yüzey çekimine göre dev"); name: kartta "(log g'den)" ekiyle
      const byLogg = (code, tr, en) => ({ code, base: L(tr, en), name: L(`${tr} (log g'den)`, `${en} (from log g)`), logg: true });
      if (logg < 2.0) d.lum = byLogg("III/I", "dev ya da süperdev", "giant or supergiant");
      else if (logg < 3.6) d.lum = byLogg("III", "dev", "giant");
      else if (logg >= 4.0) d.lum = byLogg("V", "anakol", "main-sequence star");
    }
    if (!d.cls) { d.cls = classFromTeff(d.teff); d.cls_est = !!d.cls; }
    d.info = CLASS_INFO[d.cls] || null;
    d.color = d.info ? d.info.color : "#ffffff";
    if (s.bv != null && !["C", "S", "W", "D"].includes(d.cls)) d.color = bvColor(s.bv);

    // Metal bolluğu: GSP-Spec > GSP-Phot
    if (s.mh_s != null) { d.mh = s.mh_s; d.src.mh = RVS; }
    else if (s.mh != null) { d.mh = s.mh; d.src.mh = L("Gaia DR3 fotometri, kaba", "Gaia DR3 photometry, rough"); }
    if (d.mh != null) {
      d.Z = Math.min(0.08, Z_SUN * Math.pow(10, d.mh));
      d.Y = 0.2485 + 1.4 * d.Z; // helyum zenginleşme ilişkisi (dY/dZ ≈ 1.4)
      d.X = 1 - d.Y - d.Z;
    }
    return d;
  }

  /** B-V → görüntü rengi (Mitchell Charity tablosuna yakın basit enterpolasyon). */
  function bvColor(bv) {
    const stops = [[-0.4, [155, 176, 255]], [0.0, [202, 215, 255]], [0.4, [248, 247, 255]], [0.65, [255, 244, 234]], [1.0, [255, 210, 161]], [1.5, [255, 173, 96]], [2.0, [255, 140, 60]]];
    bv = Math.max(-0.4, Math.min(2.0, bv));
    for (let i = 1; i < stops.length; i++) {
      if (bv <= stops[i][0]) {
        const [b0, c0] = stops[i - 1], [b1, c1] = stops[i];
        const t = (bv - b0) / (b1 - b0);
        const c = c0.map((v, k) => Math.round(v + (c1[k] - v) * t));
        return `rgb(${c[0]},${c[1]},${c[2]})`;
      }
    }
    return "rgb(255,140,60)";
  }

  function title(s) {
    return s.name || s.desig || (s.hip ? `HIP ${s.hip}` : s.gaia ? `Gaia DR3 ${s.gaia}` : L("Yıldız", "Star"));
  }

  const CON_TR = {
    And: "Andromeda", Ant: "Hava Tulumbası", Aps: "Cennet Kuşu", Aqr: "Kova", Aql: "Kartal", Ara: "Sunak", Ari: "Koç", Aur: "Arabacı", Boo: "Çoban", Cae: "Çelik Kalem", Cam: "Zürafa", Cnc: "Yengeç", CVn: "Av Köpekleri", CMa: "Büyük Köpek", CMi: "Küçük Köpek", Cap: "Oğlak", Car: "Karina", Cas: "Kraliçe", Cen: "Erboğa", Cep: "Kral", Cet: "Balina", Cha: "Bukalemun", Cir: "Pergel", Col: "Güvercin", Com: "Berenis'in Saçı", CrA: "Güney Tacı", CrB: "Kuzey Tacı", Crv: "Karga", Crt: "Kupa", Cru: "Güney Haçı", Cyg: "Kuğu", Del: "Yunus", Dor: "Kılıçbalığı", Dra: "Ejderha", Equ: "Tay", Eri: "Irmak", For: "Ocak", Gem: "İkizler", Gru: "Turna", Her: "Herkül", Hor: "Saat", Hya: "Suyılanı", Hyi: "Küçük Suyılanı", Ind: "Hintli", Lac: "Kertenkele", Leo: "Aslan", LMi: "Küçük Aslan", Lep: "Tavşan", Lib: "Terazi", Lup: "Kurt", Lyn: "Vaşak", Lyr: "Çalgı", Men: "Masa", Mic: "Mikroskop", Mon: "Tekboynuz", Mus: "Sinek", Nor: "Gönye", Oct: "Sekizlik", Oph: "Yılancı", Ori: "Avcı", Pav: "Tavus", Peg: "Kanatlı At", Per: "Kahraman", Phe: "Anka", Pic: "Ressam", Psc: "Balıklar", PsA: "Güney Balığı", Pup: "Pupa", Pyx: "Pusula", Ret: "Ağcık", Sge: "Ok", Sgr: "Yay", Sco: "Akrep", Scl: "Heykeltıraş", Sct: "Kalkan", Ser: "Yılan", Sex: "Sekstant", Tau: "Boğa", Tel: "Teleskop", Tri: "Üçgen", TrA: "Güney Üçgeni", Tuc: "Tukan", UMa: "Büyükayı", UMi: "Küçükayı", Vel: "Yelken", Vir: "Başak", Vol: "Uçan Balık", Vul: "Tilki",
  };
  /** IAU'nun Latince takımyıldız adları (İngilizcede de bunlar kullanılır). */
  const CON_EN = {
    And: "Andromeda", Ant: "Antlia", Aps: "Apus", Aqr: "Aquarius", Aql: "Aquila", Ara: "Ara", Ari: "Aries", Aur: "Auriga", Boo: "Boötes", Cae: "Caelum", Cam: "Camelopardalis", Cnc: "Cancer", CVn: "Canes Venatici", CMa: "Canis Major", CMi: "Canis Minor", Cap: "Capricornus", Car: "Carina", Cas: "Cassiopeia", Cen: "Centaurus", Cep: "Cepheus", Cet: "Cetus", Cha: "Chamaeleon", Cir: "Circinus", Col: "Columba", Com: "Coma Berenices", CrA: "Corona Australis", CrB: "Corona Borealis", Crv: "Corvus", Crt: "Crater", Cru: "Crux", Cyg: "Cygnus", Del: "Delphinus", Dor: "Dorado", Dra: "Draco", Equ: "Equuleus", Eri: "Eridanus", For: "Fornax", Gem: "Gemini", Gru: "Grus", Her: "Hercules", Hor: "Horologium", Hya: "Hydra", Hyi: "Hydrus", Ind: "Indus", Lac: "Lacerta", Leo: "Leo", LMi: "Leo Minor", Lep: "Lepus", Lib: "Libra", Lup: "Lupus", Lyn: "Lynx", Lyr: "Lyra", Men: "Mensa", Mic: "Microscopium", Mon: "Monoceros", Mus: "Musca", Nor: "Norma", Oct: "Octans", Oph: "Ophiuchus", Ori: "Orion", Pav: "Pavo", Peg: "Pegasus", Per: "Perseus", Phe: "Phoenix", Pic: "Pictor", Psc: "Pisces", PsA: "Piscis Austrinus", Pup: "Puppis", Pyx: "Pyxis", Ret: "Reticulum", Sge: "Sagitta", Sgr: "Sagittarius", Sco: "Scorpius", Scl: "Sculptor", Sct: "Scutum", Ser: "Serpens", Sex: "Sextans", Tau: "Taurus", Tel: "Telescopium", Tri: "Triangulum", TrA: "Triangulum Australe", Tuc: "Tucana", UMa: "Ursa Major", UMi: "Ursa Minor", Vel: "Vela", Vir: "Virgo", Vol: "Volans", Vul: "Vulpecula",
  };
  /** Ekranda gösterilen takımyıldız adı (seçili dilde). Arama her iki dili de anlar. */
  const CON_NAME = EN ? CON_EN : CON_TR;

  /** "a, b ve c" / "a, b and c". */
  function joinList(f) {
    if (f.length < 2) return f.join("");
    return `${f.slice(0, -1).join(", ")}${L(" ve ", " and ")}${f[f.length - 1]}`;
  }

  /** Draugr anlatımı: yalnızca mevcut alanlardan paragraf listesi. */
  function narrate(s, d) {
    const p = [];
    const t = title(s);
    const cn = s.con && CON_NAME[s.con];

    let first = L(`Şu an baktığın yıldız: <b>${t}</b>`, `You are looking at <b>${t}</b>`);
    if (s.name && s.desig) first += ` (${s.desig})`;
    first += ".";
    if (cn) first += L(` ${cn} (${s.con}) takımyıldızında yer alıyor.`, ` It lies in the constellation ${cn} (${s.con}).`);
    p.push(first);

    if (s.v != null) {
      const vis = s.v < 1 ? L("gökyüzünün en parlak yıldızlarından biri", "one of the brightest stars in the sky")
        : s.v < 4.5 ? L("şehirden bile çıplak gözle görülebilir", "visible to the naked eye even from a city")
          : s.v < 6.5 ? L("karanlık bir gökyüzünde çıplak gözle görülebilir", "visible to the naked eye under a dark sky")
            : L("dürbünle rahatça görülür", "easy to see with binoculars");
      p.push(L(`Görünür parlaklığı V = ${fmt(s.v, 2)} kadir: ${vis}.`, `Its apparent brightness is V = ${fmt(s.v, 2)} mag: ${vis}.`));
    } else if (s.g != null) {
      p.push(L(`Gaia G bandındaki parlaklığı ${fmt(s.g, 2)} kadir.`, `Its brightness in the Gaia G band is ${fmt(s.g, 2)} mag.`));
    }
    if (d.dist_ly) {
      const ly = fmtDist(d.dist_ly), pc = fmtDist(d.dist_pc);
      const unc = d.dist_err_pct ? L(` (ölçüm belirsizliği yüksek, ±%${fmtInt(d.dist_err_pct)})`, ` (the measurement is quite uncertain, ±${fmtInt(d.dist_err_pct)}%)`) : "";
      p.push(L(`Yaklaşık ${ly} ışık yılı (${pc} parsek) uzakta${unc}. Yani şu an gördüğün ışık yıldızdan yaklaşık ${ly} yıl önce yola çıktı.`,
        `It is about ${ly} light years (${pc} parsecs) away${unc}. So the light you see now left the star about ${ly} years ago.`));
    } else if (d.dist_uncertain) {
      p.push(L("Paralaks ölçümünün hata payı çok büyük olduğu için uzaklığı güvenilir biçimde bilinmiyor.",
        "The error of its parallax measurement is too large, so its distance is not reliably known."));
    }

    if (d.cls && d.info) {
      let sTxt = L(`Tayf türü <b>${s.sp || d.info.name}</b>`, `Its spectral type is <b>${s.sp || d.info.name}</b>`);
      sTxt += s.sp ? `: ${classPhrase(d.info)}`
        : ` (${d.cls_est ? (d.teff_est ? L("renginden tahmin", "estimated from its colour") : L("sıcaklığından tahmin", "estimated from its temperature")) : ""})`;
      if (d.lum) {
        sTxt += d.lum.logg ? L(`; ölçülen yüzey çekimine (log g) göre ${d.lum.base}`, `; by its measured surface gravity (log g), ${art(d.lum.base)} ${d.lum.base}`)
          : L(`, ışınım sınıfı ${d.lum.code} → ${d.lum.name}`, `, luminosity class ${d.lum.code} → ${d.lum.name}`);
      }
      sTxt += ".";
      if (d.teff) sTxt += L(` Yüzey sıcaklığı ${d.teff_est ? "yaklaşık " : ""}${fmtInt(d.teff)} K (${d.src.teff}).`, ` Its surface temperature is ${d.teff_est ? "about " : ""}${fmtInt(d.teff)} K (${d.src.teff}).`);
      p.push(sTxt);
    }
    if (d.lum_sun && d.absmag != null) {
      const Lv = d.lum_sun;
      // kırmızı cücelerde yüzde sıfıra yuvarlanmasın: iki anlamlı basamakla "0,000057 katı"
      const tiny = () => fmt(Lv, Math.min(8, 1 - Math.floor(Math.log10(Lv))));
      const Ltxt = Lv >= 10 ? L(`Güneş'in görsel ışığının yaklaşık ${fmtInt(Lv)} katı`, `about ${fmtInt(Lv)} times the Sun's visible light`)
        : Lv >= 1 ? L(`Güneş'in görsel ışığının yaklaşık ${fmt(Lv, 1)} katı`, `about ${fmt(Lv, 1)} times the Sun's visible light`)
          : Lv >= 0.01 ? L(`Güneş'in görsel ışığının yalnızca ~%${fmt(Lv * 100, 0)}'i`, `only ~${fmt(Lv * 100, 0)}% of the Sun's visible light`)
            : L(`Güneş'in görsel ışığının yalnızca ${tiny()} katı`, `only ${tiny()} times the Sun's visible light`);
      p.push(L(`Uzaklığı ve parlaklığından mutlak kadiri ≈ ${fmt(d.absmag, 2)} çıkıyor: ${Ltxt} kadar ışık yayıyor (yıldızlararası toz ihmal edildi).`,
        `From its distance and brightness its absolute magnitude comes out at ≈ ${fmt(d.absmag, 2)}: it gives off ${Ltxt} (interstellar dust ignored).`));
    }
    if (s.rad) p.push(L(`Gaia DR3'e göre yarıçapı Güneş'in ≈ ${fmt(s.rad, 1)} katı.`, `According to Gaia DR3 its radius is ≈ ${fmt(s.rad, 1)} times the Sun's.`));
    if (s.mass != null || s.age != null || s.lumf != null) {
      const f = [];
      const lumf = s.lumf != null ? (s.lumf >= 10 ? fmtInt(s.lumf) : fmt(s.lumf, 2)) : null;
      if (lumf) f.push(L(`Güneş'in ${lumf} katı ışınım gücüne`, `a luminosity ${lumf} times the Sun's`));
      if (s.mass != null) f.push(L(`${fmt(s.mass, 2)} Güneş kütlesine`, `a mass of ${fmt(s.mass, 2)} solar masses`));
      if (s.age != null) f.push(L(`yaklaşık ${fmt(s.age, 1)} milyar yıllık bir yaşa`, `an age of about ${fmt(s.age, 1)} billion years`));
      p.push(L(`Gaia'nın evrim modeli (FLAME) bu yıldıza ${f.join(", ")} sahip diyor.`, `Gaia's evolution model (FLAME) gives this star ${joinList(f)}.`));
    }
    if (s.rv != null) {
      p.push(L(`Bize ${s.rv < 0 ? "yaklaşıyor" : "uzaklaşıyor"}: saniyede ${fmt(Math.abs(s.rv), 1)} km (Gaia RVS dikine hızı).`,
        `It is ${s.rv < 0 ? "approaching us" : "moving away from us"} at ${fmt(Math.abs(s.rv), 1)} km per second (Gaia RVS radial velocity).`));
    }
    if (s.ruwe != null && s.ruwe > 1.4) {
      p.push(L(`Gaia astrometrisinde sapma yüksek (RUWE = ${fmt(s.ruwe, 2)}); görünmeyen bir eşi olabilir.`,
        `Its Gaia astrometry shows a large scatter (RUWE = ${fmt(s.ruwe, 2)}); it may have an unseen companion.`));
    }

    if (d.mh != null) {
      const rel = d.mh > 0.15 ? L("Güneş'ten daha metal zengin", "richer in metals than the Sun")
        : d.mh < -0.5 ? L("Güneş'e göre belirgin biçimde metal fakir — muhtemelen eski bir yıldız kuşağından", "clearly poorer in metals than the Sun — probably from an older generation of stars")
          : d.mh < -0.15 ? L("Güneş'ten biraz metal fakir", "slightly poorer in metals than the Sun") : L("Güneş'e benzer metal bolluğunda", "about as rich in metals as the Sun");
      let m = L(`Kimyasal yapı: [M/H] = ${fmt(d.mh, 2)} (${d.src.mh}) → ${rel}.`, `Chemical make-up: [M/H] = ${fmt(d.mh, 2)} (${d.src.mh}) → ${rel}.`);
      if (s.ca != null || s.mg != null) {
        const ab = [];
        if (s.mg != null) ab.push(`[Mg/Fe] = ${fmt(s.mg, 2)}`);
        if (s.ca != null) ab.push(`[Ca/Fe] = ${fmt(s.ca, 2)}`);
        if (s.ti != null) ab.push(`[Ti/Fe] = ${fmt(s.ti, 2)}`);
        m += L(` Gaia RVS tayfında ölçülen element oranları: ${ab.join(", ")}.`, ` Element ratios measured in its Gaia RVS spectrum: ${ab.join(", ")}.`);
      }
      p.push(m);
    }
    if (s.var) {
      const who = s._origin === "gaia" ? "Gaia" : "Hipparcos";
      p.push(L(`${who} bu yıldızın parlaklığında değişim (değişen yıldız işareti) kaydetmiş.`, `${who} recorded changes in this star's brightness (it is flagged as a variable star).`));
    }
    return p;
  }

  function cap(x) { return x ? x.charAt(0).toLocaleUpperCase(locale) + x.slice(1) : x; }

  // ---------------------------------------------------------------- derin gök ve kompakt cisimler
  const escH = (x) => String(x ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  /** "Açık yıldız kümesi" → "açık yıldız kümesi"; "HII bölgesi" olduğu gibi. */
  const lc = (t) => (/^[A-ZÇĞİÖŞÜ]{2}/.test(t) ? t : t.charAt(0).toLocaleLowerCase(locale) + t.slice(1));
  /** Galaksi türünün açıklaması; anahtar LichDeep'in Hubble türü anahtarı (d.hubKey). */
  const GAL_KIND = {
    spiral: L("Sarmal kollarında genç, mavi yıldızlar ve gaz bulutları, ortasında yaşlı yıldızlardan bir şişkinlik var.",
      "Its spiral arms hold young blue stars and clouds of gas; in the middle there is a bulge of old stars."),
    barred: L("Ortasından geçen yıldızlardan bir çubuk var, sarmal kollar çubuğun uçlarından başlıyor (Samanyolu da böyle).",
      "A bar of stars runs through its middle and the spiral arms start at the ends of the bar (the Milky Way is like this too)."),
    weakbar: L("Ortasında belli belirsiz bir çubuk var; kolları genç yıldızlarla dolu.", "It has a faint bar in the middle; its arms are full of young stars."),
    elliptical: L("Yaşlı, kırmızımsı yıldızlardan oluşan, gazı az ve artık pek yıldız doğurmayan bir galaksi.",
      "A galaxy of old, reddish stars with little gas, which hardly forms new stars any more."),
    dwarf: L("Küçük, sönük ve gazı az bir cüce galaksi; çoğu daha büyük bir galaksinin uydusudur.", "A small, faint dwarf galaxy with little gas; most of these are satellites of a bigger galaxy."),
    lenticular: L("Diski var ama sarmal kolları yok: sarmal ile eliptik galaksiler arasında bir tür.", "It has a disc but no spiral arms: a type between spiral and elliptical galaxies."),
    irregular: L("Belirgin bir biçimi yok; çoğunlukla gaz bakımından zengin ve yeni yıldızlar doğuruyor.", "It has no clear shape; it is usually rich in gas and forms new stars."),
    magellanic: L("Tek kollu, düzensize yakın küçük bir sarmal: Büyük Macellan Bulutu bu türün örneği.",
      "A small, one-armed, almost irregular spiral: the Large Magellanic Cloud is an example of this type."),
  };
  const TYPE_TEXT = {
    ocl: L("Aynı gaz bulutundan birlikte doğmuş, birbirine gevşekçe bağlı yıldızlardan oluşan bir küme; zamanla dağılıp gider.",
      "A cluster of stars that were born together from the same gas cloud and are loosely bound to each other; over time it drifts apart."),
    gcl: L("Yüz binlerce yaşlı yıldızın küre biçiminde sıkıca toplandığı bir küme. Küresel kümeler Samanyolu'nun en yaşlı yapılarındandır (çoğu 10 milyar yıldan yaşlı).",
      "A cluster in which hundreds of thousands of old stars are packed tightly into a ball. Globular clusters are among the oldest structures in the Milky Way (most are older than 10 billion years)."),
    pn: L("Güneş benzeri bir yıldızın ömrünün sonunda dışarı attığı gaz kabuğu. Adı eski teleskoplarda gezegen diski gibi görünmesinden gelir; gezegenlerle ilgisi yok.",
      "The shell of gas that a Sun-like star throws off at the end of its life. The name comes from looking like a planet's disc in old telescopes; it has nothing to do with planets."),
    neb: L("Yakındaki genç ve sıcak yıldızların morötesi ışığıyla iyonlaşıp parlayan hidrojen bulutu: yeni yıldızların doğduğu bir bölge.",
      "A cloud of hydrogen that the ultraviolet light of nearby young, hot stars ionises and makes glow: a region where new stars are born."),
    rfn: L("Yakındaki yıldızların ışığını yansıtan bir toz bulutu; mavi ışık daha çok saçıldığı için genellikle mavi görünür.",
      "A cloud of dust that reflects the light of nearby stars; it usually looks blue, because blue light is scattered more."),
    drk: L("Arkasındaki yıldızların ve parlak bulutsuların ışığını kesen soğuk bir toz ve molekül bulutu. Yeni yıldızlar böyle bulutların içinde doğar.",
      "A cold cloud of dust and molecules that blocks the light of the stars and bright nebulae behind it. New stars are born inside clouds like this."),
    snr: L("Bir yıldızın süpernova patlamasından geriye kalan, saniyede binlerce kilometre hızla genişleyen gaz kabuğu.",
      "The shell of gas left over from a star's supernova explosion, expanding at thousands of kilometres per second."),
  };
  const SNR_TEXT = {
    S: L("Kabuk türü: patlamanın şok dalgası parlak bir halka çiziyor.", "Shell type: the shock wave of the explosion draws a bright ring."),
    F: L("Dolu türü: içi, ortadaki pulsarın saçtığı parçacık rüzgârıyla parlıyor.", "Filled type: its inside glows with the wind of particles blown out by the central pulsar."),
    C: L("Bileşik tür: hem genişleyen bir kabuk hem ortada pulsar rüzgârı var.", "Composite type: it has both an expanding shell and a pulsar wind in the middle."),
  };

  /** Derin gök cismi anlatımı. c: LichDeep.card(o). */
  function narrateDeep(o, c) {
    const DS = global.LichDeep, d = c.d, p = [];
    const cn = o.con && CON_NAME[o.con];
    const ids = c.ids.slice(0, 2).join(", ");
    const kind = lc(d.hub || d.type);
    const head = L(`Şu an baktığın cisim: <b>${escH(c.title)}</b>`, `You are looking at ${the(c.title)}<b>${escH(c.title)}</b>`) + (ids ? ` (${escH(ids)})` : "");
    p.push(head + L(`. ${cn ? `${cn} (${o.con}) takımyıldızında bir` : "Bir"} ${escH(kind)}.`,
      `. ${cap(art(kind))} ${escH(kind)}${cn ? ` in the constellation ${cn} (${o.con})` : ""}.`));

    const mag = o.v ?? o.b;
    if (mag != null) {
      const vis = mag < 4 ? L("karanlık bir gökyüzünde çıplak gözle kolayca görülür", "easy to see with the naked eye under a dark sky")
        : mag < 6 ? L("karanlık bir gökyüzünde çıplak gözle soluk bir leke gibi seçilebilir", "under a dark sky the naked eye can pick it out as a faint smudge")
          : mag < 9 ? L("dürbünle görülebilir", "visible with binoculars") : mag < 12 ? L("küçük bir teleskopla görülebilir", "visible with a small telescope")
            : mag < 14.5 ? L("orta boy bir teleskop ister", "it needs a medium-sized telescope")
              : L("ancak büyük teleskoplarla ya da uzun pozlamalı fotoğraflarla görülür", "only visible with large telescopes or in long-exposure photos");
      const spread = o.a && o.a > 20 && mag < 9 ? L("; ışığı geniş bir alana yayıldığı için bu sayının düşündürdüğünden sönük durur",
        "; its light is spread over a large area, so it looks fainter than this number suggests") : "";
      p.push(L(`Toplam parlaklığı ${fmt(mag, 1)} kadir: ${vis}${spread}.`, `Its total brightness is ${fmt(mag, 1)} mag: ${vis}${spread}.`));
    }
    if (o.a && o.a >= 15) {
      const k = o.a / 31, n = fmt(k, k >= 10 ? 0 : 1);
      const moon = k >= 1.5 ? L(`dolunayın yaklaşık ${n} katı`, `about ${n} times the full Moon`)
        : k >= 0.7 ? L("aşağı yukarı dolunay kadar", "about as big as the full Moon") : L("dolunayın yaklaşık yarısı kadar", "about half the full Moon");
      p.push(L(`Gökyüzünde ${DS.fmtAngle(o.a)} boyunda: ${moon}.`, `On the sky it is ${DS.fmtAngle(o.a)} across: ${moon}.`));
    }
    if (d.ly) {
      const est = o.ds === "hubble", src = escH(d.src ? d.src.short : "");
      p.push(L(`${est ? "Kırmızıya kaymasından Hubble yasasıyla tahmin edilen uzaklığı" : "Uzaklığı"} ${DS.fmtLy(d.ly)} (${src}). Yani şu an gördüğün ışık oradan yaklaşık ${DS.fmtYears(d.ly)} önce yola çıktı.`,
        `${est ? "Its distance, estimated from its redshift with Hubble's law, is" : "Its distance is"} ${DS.fmtLy(d.ly)} (${src}). So the light you see now left it about ${DS.fmtYears(d.ly)} ago.`));
    }
    if (d.size_ly) {
      const mw = c.group === "gal" && d.size_ly > 3000 ? L(" (Samanyolu'nun diski ~100 bin ışık yılı)", " (the Milky Way's disc is ~100,000 light years)") : "";
      p.push(L(`Bu uzaklıkta görünen boyu yaklaşık ${DS.fmtLy(d.size_ly)} çapa karşılık geliyor${mw} (hesaplandı).`,
        `At this distance its apparent size means it is about ${DS.fmtLy(d.size_ly)} across${mw} (calculated).`));
    }
    if (c.group === "gal") {
      if (d.hubKey && GAL_KIND[d.hubKey]) p.push(GAL_KIND[d.hubKey]);
      if (o.rv != null && o.rv < 0) p.push(L(`Bize saniyede ${fmtInt(-o.rv)} km hızla yaklaşıyor.`, `It is approaching us at ${fmtInt(-o.rv)} km per second.`));
      else if (d.z) {
        p.push(L(`Evrenin genişlemesiyle saniyede ${fmtInt(o.rv)} km hızla bizden uzaklaşıyor (kırmızıya kayma z ≈ ${DS.fmtSig(d.z, 3)}).`,
          `With the expansion of the universe it is moving away from us at ${fmtInt(o.rv)} km per second (redshift z ≈ ${DS.fmtSig(d.z, 3)}).`));
      }
      if (o.lm != null) {
        const M = DS.fmtMass(10 ** o.lm), H = o.lhi != null ? DS.fmtMass(10 ** o.lhi) : null, src = escH(DS.source("ungc").short);
        p.push(L(`Toplam kütlesi Güneş'in yaklaşık ${M} katı${H ? `; bunun ${H} Güneş kütlesi kadarı nötr hidrojen gazı` : ""} (${src}).`,
          `Its total mass is about ${M} times the Sun's${H ? `; ${H} solar masses of it is neutral hydrogen gas` : ""} (${src}).`));
      }
      if (o.bh) {
        const M = DS.fmtMass(o.bh[0]), src = escH(DS.cite(o.bh[1]));
        p.push(L(`Merkezinde Güneş'in yaklaşık ${M} katı kütlede süper kütleli bir kara delik var (${src}).`,
          `At its centre there is a supermassive black hole of about ${M} times the Sun's mass (${src}).`));
      }
    } else if (TYPE_TEXT[c.group]) {
      p.push(TYPE_TEXT[c.group] + (o.t === "Cl+N" ? L(" İçinde bu buluttan doğmuş bir yıldız kümesi var.", " Inside it there is a star cluster born from this cloud.") : ""));
    }
    if (o.lit) {
      p.push(L(`Bulutsuyu ${escH(o.lit)} kümesinin yıldızları aydınlatıyor; uzaklığı da o kümeden.`,
        `The stars of the cluster ${escH(o.lit)} light up the nebula; its distance also comes from that cluster.`));
    }
    if (c.group === "ocl" && (o.age != null || o.n)) {
      const young = o.age != null && o.age < 50 ? L(" Gökbilim ölçüsünde çok genç.", " That is very young by astronomical standards.")
        : o.age != null && o.age > 1000 ? L(" Açık kümeler için yaşlı sayılır.", " That counts as old for an open cluster.") : "";
      const age = o.age != null ? DS.fmtYears(o.age * 1e6) : null, src = escH(DS.source(o.ags || o.ds || "hr23").short);
      p.push(L(`Gaia DR3 verisine göre${age ? ` yaklaşık ${age} yaşında` : ""}${age && o.n ? ";" : ""}${o.n ? ` ${fmtInt(o.n)} üye yıldızı belirlenmiş` : ""} (${src}).${young}`,
        `According to Gaia DR3 data,${age ? ` it is about ${age} old` : ""}${age && o.n ? " and" : ""}${o.n ? ` ${fmtInt(o.n)} member stars have been identified` : ""} (${src}).${young}`));
    }
    if (c.group === "gcl" && (o.mass || o.feh != null)) {
      const f = [];
      if (o.mass) f.push(L(`kütlesi Güneş'in yaklaşık ${DS.fmtMass(o.mass)} katı`, `its mass is about ${DS.fmtMass(o.mass)} times the Sun's`));
      if (o.feh != null) {
        const x = DS.fmtSig(10 ** o.feh, 2);
        f.push(L(`metal bolluğu [Fe/H] = ${fmt(o.feh, 2)}, yani Güneş'in yaklaşık ${x} katı kadar ağır element içeriyor`,
          `its metallicity is [Fe/H] = ${fmt(o.feh, 2)}, so it holds about ${x} times the Sun's share of heavy elements`));
      }
      p.push(cap(f.join("; ")) + ".");
    }
    if (c.group === "pn" && o.cs) {
      const star = `${escH(o.cs)}${o.csv != null ? `, ${fmt(o.csv, 1)} ${L("kadir", "mag")}` : ""}`;
      p.push(L(`Ortadaki sıcak yıldız (${star}) morötesi ışığıyla gazı parlatıyor; zamanla soğuyup beyaz cüceye dönüşecek.`,
        `The hot star in the middle (${star}) makes the gas glow with its ultraviolet light; in time it will cool down into a white dwarf.`));
    }
    if (c.group === "snr") {
      if (SNR_TEXT[o.snr]) p.push(SNR_TEXT[o.snr]);
      if (o.s1 != null) {
        const src = escH(DS.source("green19").short);
        p.push(L(`1 GHz'te radyo akısı ${DS.fmtSig(o.s1, 3)} Jy (${src}).`, `Its radio flux at 1 GHz is ${DS.fmtSig(o.s1, 3)} Jy (${src}).`));
      }
    }
    if (o.host) {
      const h = escH(DS.hostName(o.host));
      p.push(L(`${h} içinde: Samanyolu'nun uydu galaksilerinden birinde.`, `It lies in the ${h}, one of the Milky Way's satellite galaxies.`));
    }
    return p;
  }

  /** Kara delik ve nötron yıldızı anlatımı. */
  function narrateCompact(o, c) {
    const DS = global.LichDeep, d = c.d, p = [];
    const cn = o.con && CON_NAME[o.con];
    const con = cn ? L(` ${cn} (${o.con}) takımyıldızı yönünde.`, ` It lies in the direction of the constellation ${cn} (${o.con}).`) : "";
    const kind = lc(d.type), id = c.title.includes(o.id) ? "" : ` (${escH(o.id)})`;
    p.push(L(`Şu an baktığın cisim: <b>${escH(c.title)}</b>${id}, bir ${escH(kind)}${o.cand ? " adayı" : ""}.${con}`,
      `You are looking at ${the(c.title)}<b>${escH(c.title)}</b>${id}, ${art(kind)} ${escH(kind)}${o.cand ? " candidate" : ""}.${con}`));
    const note = EN ? o.note_en : o.note;
    if (note) p.push(escH(note));
    const every = (days) => (days < 1 ? L(`${DS.fmtSig(days * 24, 3)} saatte`, `${DS.fmtSig(days * 24, 3)} hours`) : L(`${DS.fmtSig(days, 3)} günde`, `${DS.fmtSig(days, 3)} days`));
    const spin = (P) => (P < 1 ? L(`saniyede ${DS.fmtSig(d.rate, 3)} kez`, `${DS.fmtSig(d.rate, 3)} times a second`) : L(`${DS.fmtSig(P, 3)} saniyede bir`, `once every ${DS.fmtSig(P, 3)} seconds`));
    if (o.k === "bh" || o.k === "smbh") {
      if (o.m) {
        const ref = o.src ? DS.source(o.src).short : d.src ? d.src.short : "";
        const atLeast = o.m_lim && o.m_lim.startsWith(">"), M = DS.fmtMass(o.m), r = ref ? ` (${escH(ref)})` : "";
        p.push(L(`Kütlesi Güneş'in ${atLeast ? "en az " : "yaklaşık "}${M} katı${r}. Bu kütlenin olay ufku yarıçapı ${DS.fmtHorizon(d)} (hesaplandı): bu sınırı geçen hiçbir şey, ışık bile geri dönemez.`,
          `Its mass is ${atLeast ? "at least " : "about "}${M} times the Sun's${r}. For this mass the event horizon radius is ${DS.fmtHorizon(d)} (calculated): nothing that crosses this boundary can come back, not even light.`));
      } else if (o.cand) {
        p.push(L("Kara delik adayı: X-ışını patlamalarının davranışı kara deliğe benziyor ama kütlesi henüz yoldaş yıldızın hareketinden ölçülmedi.",
          "A black hole candidate: its X-ray outbursts behave like a black hole's, but its mass has not yet been measured from the motion of its companion star."));
      }
      if (o.pb && d.comp) {
        const gas = o.k === "bh" && !o.gaia;
        p.push(L(`Yoldaşı (${escH(d.comp)}) ile ${every(o.pb)} bir dolanıyor${gas ? "; yoldaştan çekilen gaz kara deliğin çevresinde ısınıp X-ışını saçıyor" : ""}.`,
          `It orbits with its companion (${escH(d.comp)}) once every ${every(o.pb)}${gas ? "; gas pulled from the companion heats up around the black hole and gives off X-rays" : ""}.`));
      }
    } else {
      if (o.k === "mag") {
        const B = o.bs ? L(` Dünya'nınkinin ~${DS.sci(d.b_earth, 1)} katı`, ` ~${DS.sci(d.b_earth, 1)} times the Earth's`) : L(" evrende bilinen en güçlü alanlardan", " one of the strongest known in the universe");
        p.push(L(`Bir magnetar: manyetik alanı${B}. Alanın kendini yeniden düzenlemesi zaman zaman güçlü X ve gama ışını patlamalarına yol açıyor.`,
          `A magnetar: its magnetic field is${B}. As the field rearranges itself it now and then sets off powerful bursts of X-rays and gamma rays.`));
      } else if (o.k === "ns") {
        p.push(L(`Güneş'ten ağır ama yalnızca ~20 km çapında bir nötron yıldızı: büyük kütleli bir yıldızın süpernova patlamasında çöken, atom çekirdeği yoğunluğundaki çekirdeği.${o.P ? ` ${cap(spin(o.P))} dönüyor.` : ""}`,
          `A neutron star heavier than the Sun but only ~20 km across: the core of a massive star that collapsed in a supernova explosion, as dense as an atomic nucleus.${o.P ? ` It spins ${spin(o.P)}.` : ""}`));
      } else if (o.P && o.P < 0.03) {
        p.push(L(`Bir milisaniye pulsarı: saniyede ${DS.fmtSig(d.rate, 3)} kez dönüyor. Bir yoldaştan madde çekerek bu hıza çıkarılmış ("geri dönüştürülmüş") yaşlı bir nötron yıldızı.`,
          `A millisecond pulsar: it spins ${DS.fmtSig(d.rate, 3)} times a second. An old neutron star that was spun up to this speed by pulling matter from a companion ("recycled").`));
      } else if (o.P) {
        p.push(L(`Bir pulsar: Güneş'ten ağır ama yalnızca ~20 km çapında, ${spin(o.P)} dönen bir nötron yıldızı. Manyetik kutuplarından çıkan ışın demeti her dönüşte Dünya'yı süpürdüğü için atımlar hâlinde görünüyor.`,
          `A pulsar: a neutron star heavier than the Sun but only ~20 km across, spinning ${spin(o.P)}. The beam from its magnetic poles sweeps across the Earth with every turn, so we see it as pulses.`));
      }
      if (o.age && o.k !== "merger") {
        const E = o.edot ? DS.sci(d.edot_sun, 2) : null;
        p.push(L(`Dönmesinin yavaşlamasından hesaplanan karakteristik yaşı ~${DS.fmtYears(o.age)}${E ? `; her saniye kaybettiği dönme enerjisi Güneş'in toplam ışığının ~${E} katı` : ""} (hesaplandı).`,
          `Its characteristic age, calculated from how fast its spin is slowing down, is ~${DS.fmtYears(o.age)}${E ? `; the spin energy it loses every second is ~${E} times the Sun's total light` : ""} (calculated).`));
      }
      if (o.pb) {
        const comp = d.comp ? ` (${escH(d.comp)})` : "";
        p.push(L(`Bir yoldaşla${comp} ${every(o.pb)} bir dolanıyor.`, `It orbits with a companion${comp} once every ${every(o.pb)}.`));
      }
      const where = d.assoc.filter((a) => a.kind === "SNR" || a.kind === "GC" || a.kind === "EXGAL" || a.kind === "PWN" || a.kind === "OC");
      if (where.length) p.push(L(`İlişkili olduğu yer: ${where.map((a) => escH(a.text)).join("; ")}.`, `Associated with: ${where.map((a) => escH(a.text)).join("; ")}.`));
    }
    if (d.ly) {
      const how = o.dk === "dm" ? L("Radyo atımlarının yıldızlararası elektronlarda gecikmesinden (DM) kabaca tahmin edilen uzaklığı", "Its distance, roughly estimated from how interstellar electrons delay its radio pulses (DM), is")
        : o.dk === "px" ? L("Paralaksından ölçülen uzaklığı", "Its distance, measured from its parallax, is") : L("Uzaklığı", "Its distance is");
      p.push(`${how} ${DS.fmtLy(d.ly)}.`);
    }
    if (o.lb != null) {
      p.push(L(`Kırmızıya kayması z = ${DS.fmtSig(o.z, 3)}: ışığı bize yaklaşık ${DS.fmtSig(o.lb, 3)} milyar yılda ulaştı (hesaplandı).`,
        `Its redshift is z = ${DS.fmtSig(o.z, 3)}: its light took about ${DS.fmtSig(o.lb, 3)} billion years to reach us (calculated).`));
    }
    if (o.yr && o.ds === "atnf") p.push(L(`Keşif yayını: ${o.yr}.`, `Discovery paper: ${o.yr}.`));
    return p;
  }

  global.Draugr = { derive, cleanSpec, narrate, narrateDeep, narrateCompact, title, fmt, fmtInt, fmtDist, LINES, CLASS_INFO, bvColor, teffFromBV, teffFromSpType, CON_TR, CON_EN, CON_NAME, starKind, article: art };
})(window);
