<h1 align="center">Draugr</h1>

<p align="center">
  Explains in plain language what is known about a star or a deep-sky object, using only measured values and naming the source of each.<br>
  One of the three models of <b><a href="https://github.com/ufuksagcan/LichSpec">LichSpec</a></b>.
</p>

<p align="center">
  <a href="https://ufuksagcan.github.io/LichSpec/">See it in the sky explorer</a> ·
  <a href="LICENSE">MIT licence</a>
</p>

---

LichSpec takes its names from the pulsar **Lich (PSR B1257+12)**, the first star found to host planets.
**Draugr** is its innermost planet, PSR B1257+12 a (0.19 AU, 25 days). Its siblings are
[Phobetor](https://github.com/ufuksagcan/Phobetor) (finds and classifies objects in images) and
[Poltergeist](https://github.com/ufuksagcan/Poltergeist) (spectra → temperature, gravity, elements).
Draugr is the voice of the three: it turns their numbers, and the catalogues', into sentences.

![A LichSpec star card for Betelgeuse: Draugr's narration above the measured values and their sources](docs/star-card.jpg)

## The rules

This is the template version. It follows four rules, and the planned language-model version will keep them:

1. **Only measured values.** Every sentence is built from a catalogue field. If a field is missing, the sentence
   is not written; nothing is guessed to fill the gap.
2. **Every value names its source**: Hipparcos parallax, Gaia DR3 photometry, the Gaia RVS spectrum, Gaia's
   FLAME evolution model, the ATNF Pulsar Catalogue, and so on.
3. **Derived values are labelled.** Anything calculated rather than measured (absolute magnitude, luminosity,
   a temperature from a colour, a pulsar's characteristic age) is marked with "≈", "estimated" or "calculated",
   with what it was calculated from.
4. **Doubtful measurements are flagged or dropped.** A parallax with more than a third of error gives no distance;
   a large one gives the distance with its uncertainty. Gaia RVS fits stuck at the edge of their model grid are
   set aside, and the card says why.

Every sentence is written in both Turkish and English (`L("Türkçe", "English")`), so the narration follows the
site's language.

## What it narrates

- **Stars** (`narrate`): name and constellation, how bright it looks and what it takes to see it, distance and
  light-travel time, spectral type and luminosity class, temperature, luminosity, radius, mass and age, radial
  velocity, signs of an unseen companion, metallicity and element ratios, variability.
- **Deep-sky objects** (`narrateDeep`): galaxies, nebulae, open and globular clusters, supernova remnants, with their
  measured distance, size, age, member stars, mass and metallicity.
- **Compact objects** (`narrateCompact`): pulsars, magnetars and black holes, with spin period, magnetic field,
  characteristic age, orbit, redshift and discovery paper.

`derive` gathers the derived quantities (distance, absolute magnitude, temperature, luminosity class, the
hydrogen / helium / metal mass fractions from [M/H]) in one place, each with its source. `LINES` lists the absorption
lines expected for each spectral class (standard MK criteria); the site shows them as an expectation, not a
measurement, until Poltergeist reads them from the spectrum itself.

## Try it

Node.js only, no dependencies:

```
node examples/narrate.js en
node examples/narrate.js tr betelgeuse
```

```
== Proxima Centauri
You are looking at Proxima Centauri. It lies in the constellation Centaurus (Cen).
Its apparent brightness is V = 11.01 mag: easy to see with binoculars.
It is about 4.2 light years (1.3 parsecs) away. So the light you see now left the star about 4.2 years ago.
Its spectral type is M-type (estimated from its temperature); by its measured surface gravity (log g), a main-sequence star. Its surface temperature is 2,829 K (Gaia DR3 photometry).
From its distance and brightness its absolute magnitude comes out at ≈ 15.45: it gives off only 0.000057 times the Sun's visible light (interstellar dust ignored).
According to Gaia DR3 its radius is ≈ 0.2 times the Sun's.
Chemical make-up: [M/H] = -0.18 (Gaia DR3 photometry (rough)) → slightly poorer in metals than the Sun.
```

`examples/stars.json` holds eight stars from LichSpec's catalogue (Hipparcos + Gaia DR3). The star narration
needs only the small language stand-in in `examples/narrate.js`; the deep-sky and compact-object narrations also
use LichSpec's deep-sky module (`web/js/deepsky.js`) and run in the site.

## Files

```
src/draugr.js          the narration engine (the same file the LichSpec site runs)
examples/narrate.js    runs it in the terminal
examples/stars.json    sample stars
```

The history of `src/draugr.js` comes from LichSpec, where it was written as `web/js/draugr.js`.

## Next

A language-model version that writes freer, more varied explanations from the same measured values (plus
Poltergeist's element estimates and Phobetor's detections), checked against those values so that it cannot state
a number the data does not hold.
