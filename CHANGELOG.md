# Changelog

All notable changes to **Verascan** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

## [0.7.38] - 2027-01-02

### Fixed

- `check()`, `split()`, `gpu_audit()` and `verascan gpu` reject a Hugging
  Face split or config when the source it applies to is a local file or
  in-memory data (list, DataFrame, Dataset object). Before this the option
  was silently ignored, so a bound such as `split="train[:1]"` or
  `--train-split train[:1]` still scanned every row. This is the same check
  `check` (CLI) and `audit` already make.
  - `check()`: `train_split` / `split` / `train_config` need a dataset-name
    train, and `eval_split` / `eval_config` a dataset-name eval. A shared
    `config` is rejected only when it reaches neither side.
  - `split()`: `split` / `config` need a dataset-name `data`.
  - `gpu_audit()` / `verascan gpu`: `train_split` / `--train-split` and
    `config` / `--config` need a dataset-name train. The CLI reports this
    before it probes CUDA.
- Dataset names still receive both options unchanged.

## [0.7.37] - 2026-12-31

### Fixed

- The spacing acute `´` (the Latin-1 apostrophe in `don´t`) and the small
  tilde `˜` now read as `'` and `~`. NFKC turned each into a space and a
  combining mark, which split the word, so they are mapped before NFKC.
- More marks that NFKC leaves in place now fold to their ASCII mark: the
  mathematical rising and falling diagonals `⟋` (`/`) and `⟍` (`\`), the
  reversed tilde `∽` (`~`), and the vertical lines `∣` (divides) and `│`
  (box drawing, and halfwidth `￨`, which NFKC turns into `│`) (`|`).
- Before this, a row whose only change was one of these marks scanned Clean
  on the default methods. A copy now matches on exact, fuzzy and n-gram, and
  `split` keeps both spellings on one side.

## [0.7.36] - 2026-12-31

### Fixed

- More marks that NFKC leaves in place now fold to their ASCII mark, so a
  copy written with them matches on exact, fuzzy and n-gram, and `split`
  keeps both spellings on one side: mathematical double angle brackets `⟪`
  `⟫` (`<` `>`), the caret `‸` and caret insertion point `⁁` (`^`), the
  reversed question mark `⸮` (`?`), the tortoise shell brackets `❲` `❳`,
  `⟬` `⟭` and `⦗` `⦘` (`[` `]`), and the heavy low comma quotation
  ornaments `❟` (`'`) and `❠` (`"`). Each is the partner of a mark that
  already folded. Before this, a row whose only change was one of these
  marks scanned Clean on the default methods.

## [0.7.35] - 2026-12-31

### Fixed

- More marks that NFKC leaves in place now fold to their ASCII mark, so a
  copy written with them matches on exact, fuzzy and n-gram, and `split`
  keeps both spellings on one side: white curly brackets `⦃` `⦄` (`{` `}`),
  modifier letter arrowheads `˂` `˃` (`<` `>`), reverse solidus operator
  `⧵` and big reverse solidus `⧹` (`\`), modifier letter plus `˖` (`+`)
  and minus `˗` (`-`), and modifier letter raised colon `˸` and Hebrew sof
  pasuq `׃` (`:`). Each is the partner of a mark that already folded. Before
  this, a row whose only change was one of these marks scanned Clean on the
  default methods. A number written with `˗` keeps its sign.

## [0.7.34] - 2026-12-31

### Fixed

- More marks that NFKC leaves in place now fold to their ASCII mark, so a
  copy written with them matches on exact, fuzzy and n-gram, and `split`
  keeps both spellings on one side: Arabic question mark `؟` (`?`), Arabic
  decimal separator `٫` (`.`) and thousands separator `٬` (`,`), Arabic
  five pointed star `٭` (`*`), and modifier letter circumflex `ˆ` (cp1252
  0x88) and up arrowhead `˄` (`^`). Before this, a row whose only change was
  one of these marks scanned Clean on the default methods. An Arabic-Indic
  number such as `٣٫١٤` now matches `3.14`; the decimal and thousands
  separators stay distinct from each other.

## [0.7.33] - 2026-12-31

### Fixed

- More punctuation lookalikes that NFKC leaves in place now fold to their
  ASCII mark, so a copy written with them matches on exact, fuzzy and
  n-gram, and `split` keeps both spellings on one side: minus sign `−` and
  hyphen bullet `⁃` (`-`), Armenian full stop `։`, ratio `∶` and modifier
  letter colon `꞉` (`:`), asterisk operator `∗` and low asterisk `⁎`
  (`*`), tilde operator `∼`, wave dash `〜` and swung dash `⁓` (`~`),
  Hebrew geresh `׳` and Armenian apostrophe `՚` (`'`), Hebrew gershayim
  `״` (`"`), and set minus `∖` (`\`). Before this a row whose only change
  was one of these marks scanned Clean on every core method. A minus-sign
  number keeps its sign (`−25` reads as `-25`, not `25`).

## [0.7.32] - 2026-12-31

### Fixed

- `audit` (CLI and API) rejects a train config (`--config`, `config=`,
  `train_config=`) when the train source is a local file, the same way
  `check --config` and the audit train split already do. Before this the
  config was silently ignored and the local audit exited 0.
- A relative path with a trailing space or dot (`'train.jsonl '`,
  `'train.jsonl.'`) is classified as a local file and fails with
  `Not a data file`, instead of being handed to Hugging Face
  `load_dataset` as a dataset name.
- An empty output path (`--output ''`, `--output-cleaned ''`,
  `--output-train ''`, `--output-eval ''`, and the same in `split()`)
  is rejected before the scan. Before this it was treated as omitted, so
  the command exited 0 and wrote nothing.
- CLI help, the README and the `check()` docstring list `.json` among
  the accepted file inputs.

## [0.7.31] - 2026-12-30

### Fixed

- DataFrame and Hugging Face text cells that hold `bytes`, `bytearray`,
  `memoryview` or `numpy.bytes_` are scored as their UTF-8 text. Before
  this, the scan saw the Python repr (`b'18'`), so a decoded copy scanned
  Clean and reports showed `b'...'`. Invalid UTF-8 in the text column is
  now a `ValueError` that names the row. Non-text columns keep their
  existing export behaviour.
- Exact, fuzzy and n-gram matching fold more variants that NFKC leaves
  unchanged. Before this, a copied row that used one of them scanned Clean
  on the default scan, n-gram missed it too, and `split` could ship both
  spellings across the cut with a 0.0% residual. The new folds are:
  - decimal digits in every script, including Arabic-Indic (`١٨`), Eastern
    Arabic (`۱۸`) and Devanagari (`१८`), as ASCII digits;
  - Latin small capitals (`ᴀ ʙ ᴄ ᴅ ᴇ ꜰ ɢ ʜ ᴊ ᴋ ʟ ᴍ ɴ ᴘ ꞯ ʀ ꜱ ᴛ ᴜ ᴠ ᴡ ʏ ᴢ`);
  - Coptic letters that UTS #39 lists as Latin lookalikes
    (`ⲃ ⲅ ⲉ ⲍ ⲏ ⲓ ⲕ ⲙ ⲛ ⲟ ⲣ ⲥ ⲧ ⲩ ⲭ` and their capitals);
  - Lisu letters drawn with Latin capital shapes (`ꓮ ꓐ ꓚ ꓓ ꓰ ꓝ …`);
  - negative circled and negative squared Latin letters (`🅐 🅰`);
  - Arabic tatweel and harakat (U+0640, U+064B–U+0652, U+0670), which are
    dropped;
  - combining overlays, underlines and enclosures (U+0332–U+0337,
    U+20D2–U+20D3, U+20D8–U+20DA, U+20DD–U+20E0, U+20E2–U+20E6, U+20EA,
    U+20EB), which are dropped. U+0338 is kept because it composes into
    `≠` and similar signs. Latin accents and Arabic hamza still change a
    word.
- Source text is unchanged. Reports, match records and cleaned exports keep
  the original characters.

## [0.7.30] - 2026-12-30

### Fixed

- Exact, fuzzy and n-gram matching fold typographic and script-specific
  punctuation that NFKC leaves unchanged. Before this, a copied row that
  only swapped its ASCII punctuation scanned Clean on the default scan. The
  folded marks are:
  - curly, low-9 and CJK double quotes, guillemets and quote ornaments
    (`“ ” „ « » 〝 〞`) as `"`;
  - single guillemets, low-9 quotes, primes and modifier-letter apostrophes
    (`‹ › ‚ ′ ʼ ʻ`) as `'`;
  - figure, em and horizontal-bar dashes, the Hebrew maqaf and the Armenian
    hyphen (`‒ — ― ־ ֊`) as `-`;
  - Arabic, Armenian and ideographic commas (`، ՝ 、`) as `,`;
  - Arabic semicolons (`؛`) as `;`;
  - ideographic and Arabic full stops and the Devanagari danda (`。 ۔ ।`)
    as `.`;
  - fraction and division slashes (`⁄ ∕`) as `/`;
  - the Arabic percent sign (`٪`) as `%`;
  - lenticular, tortoise-shell and white square brackets (`【】 〔〕 ⟦⟧`) as
    `[` `]`;
  - ornate and flattened parentheses (`❨❩ ⟮⟯`) as `(` `)`;
  - ornate curly brackets (`❴❵`) as `{` `}`;
  - CJK and mathematical angle brackets (`〈〉 《》 ⟨⟩`) as `<` `>`.
- Source text is unchanged. Reports, match records and cleaned exports keep
  the original characters.

## [0.7.29] - 2026-12-28

### Fixed

- Decimal thresholds and scores keep the default `1E-300` exponent spelling
  when the caller sets `capitals=0`. This covers the summary, the split and
  audit summaries, the HTML badge and `data-score` attribute, the PDF, the
  JSON number, error messages, and the dashboard criteria and scope panel.
- `--fail-above` accepts finite literals above Decimal's exponent range
  (`1e1000000000000000000`) instead of reporting them as non-finite. A
  positive one never fails. A negative one always fails and prints its
  magnitude (`-1e+1000000000000000002%`).

## [0.7.28] - 2026-12-22

### Fixed

- Negative fail-gate percentages drop redundant coefficient zeros, so a
  literal equal to a locked threshold prints that spelling (`-1.0e-10` is
  `-1e-08%`, `-0.500` is `-50%`).
- Underflowing gate percentages keep the six-digit half-even coefficient
  when rounding produces trailing zeros (`9.999995` stays `1.00000`).
- A colliding fail-gate limit uses a two-digit exponent (`9.999995e-09%`).

## [0.7.27] - 2026-12-22

### Fixed

- Negative fail-gate percentages use the contamination-rate spelling, so
  one-digit exponents keep a leading zero (`-1e-08%`) and short coefficients
  stay in fixed point (`-50%`, `-1000%`).
- Decimal progress bars use that same locked rate spelling for their width.

## [0.7.26] - 2026-12-22

### Fixed

- Tiny contamination-rate labels use a two-digit exponent, so one match in
  10^10 rows displays as `1e-08%` on the report and dashboard.

## [0.7.25] - 2026-12-22

### Fixed

- Fail-gate percentages outside the unit interval round half-even, including
  when the caller has set another Decimal rounding mode.

## [0.7.24] - 2026-12-22

### Fixed

- CLI evaluation ratios that use a float's shortest spelling round the same
  exact binary product as `split(eval_size=...)`, including halfway row counts.

## [0.7.23] - 2026-12-21

### Fixed

- GPU audits rank identical semantic inputs at their perfect score before
  applying the ten-neighbor cap.
- Report and split summaries preserve NumPy similarity threshold precision,
  including HTML and PDF exports.

## [0.7.22] - 2026-12-20

### Fixed

- GPU audits give identical semantic inputs a perfect score before applying
  the similarity cutoff.
- Exported contamination rates retain extra precision when their rounded
  values would change the exact row-count percentage label.
- Audit reports recognize nullable pandas boolean benchmark metadata when
  counting genuine and synthetic rows and matching pairs.

## [0.7.21] - 2026-12-20

### Fixed

- Exact and n-gram report exports preserve mixed-score membership at recurring
  fractional cutoffs.
- Fuzzy scores round exact MinHash permutation ratios to four decimals.
- Dashboard metric rates format to the same percentages as exact row counts.
- Audit reports count genuine and synthetic evaluation rows and matching pairs
  under their individual benchmark labels.

## [0.7.20] - 2026-12-20

### Fixed

- Fraction cutoffs preserve Decimal and binary64 match membership across JSON
  export and reload.
- Typed Decimal match scores retain the sign of a JSON integer `-0`.
- N-gram overlap scores round exact window ratios to four decimal places.
- Split summaries and contamination percentages round exact row-count ratios.
- Audit exports include benchmark counts and pair filters inferred from
  evaluation records.

## [0.7.19] - 2026-12-20

### Fixed

- Semantic window identity compares both document orientations against the same
  cutoff, including float32 cosines immediately below it.
- N-gram split diagnostics use the configured MinHash permutation count for
  residual overlap on short rows.
- JSON reports preserve Decimal match scores and raw scores across export and
  reload, including equality at an exact Decimal threshold.
- Report export rejects out-of-range and underflowing match scores before
  replacing the destination.
- HTML benchmark filter badges count matching pairs, while contamination metrics
  count distinct evaluation rows.

## [0.7.18] - 2026-12-20

### Fixed

- Exact and n-gram reports preserve terminating fractional thresholds as exact
  JSON decimals, including cutoffs near binary64 limits.
- Report export validates fuzzy and semantic threshold ranges before writing,
  and report import validates explicitly declared fuzzy threshold methods.
- Typed Decimal thresholds preserve the sign of the JSON integer literal `-0`.
- Summaries, HTML and PDF reports display fractional similarity thresholds whose
  components exceed Python's integer string conversion limit.
- Report filtering compares imported Decimal match scores and raw scores against
  precise cutoffs without triggering Decimal traps, and JSON export preserves
  those scores as numbers.

## [0.7.17] - 2026-12-19

### Fixed

- Similarity thresholds backed by unsigned NumPy fractions are validated using
  Python integers, and signaling NaNs raise the usual threshold validation error.
- The dashboard renders and filters mixed Decimal and float scores without
  triggering caller Decimal traps or changing their flags.
- Explicitly typed semantic report thresholds obey the similarity range while
  legacy untyped semantic reports remain readable.
- Report JSON round-trips typed Decimal thresholds beyond Python's integer
  conversion limit and preserves signed zero exponents.
- Exact and n-gram scans require finite real numeric thresholds, and reports
  preserve large finite integer and fractional cutoffs beyond binary64 range.

## [0.7.16] - 2026-12-19

### Fixed

- Report JSON reloads explicitly typed finite Decimal thresholds beyond the
  binary64 range when permitted by the matching methods.
- Dashboard score bars round mixed Decimal and float scores without intermediate
  multiplication rounding.
- Match filtering compares NumPy cutoffs consistently with the matching engines
  under legacy and weak scalar promotion.
- Match filtering rejects NaN cutoffs consistently, including for empty reports
  and independently of Decimal traps.

## [0.7.15] - 2026-12-18

### Fixed

- Report JSON reloads negative Decimal thresholds below the binary64 range
  when permitted by the matching methods.
- Split validates n-gram options used by residual diagnostics for every
  method and partition size.
- Match filtering requires real numeric scalar cutoffs, including for empty
  reports, and supports cutoffs outside the similarity range.
- Dashboard score bars render precise Decimal scores consistently across
  caller Decimal precision settings and traps.

## [0.7.14] - 2026-12-18

### Fixed

- High-precision CLI thresholds respect exact decimal cutoffs even when a
  lower binary64 score has the same shortest decimal spelling.
- Fractions backed by NumPy integers preserve matching, filtering, and exported
  cutoffs without fixed-width arithmetic overflow.
- Split rounds evaluation ratios using the exact float value, avoiding false
  half-row ties from intermediate multiplication.
- Extreme CLI scientific thresholds and recurring contamination gate diagnostics
  work independently of the caller's Decimal exponent limits and traps.

## [0.7.13] - 2026-12-18

### Fixed

- Fuzzy match scores remain identical when fractional and high-precision
  thresholds are exported and replayed.
- Exact subnormal contamination rates retain Decimal precision even when their
  binary64 approximation is the smallest normal float.
- Report JSON preserves the sign of Decimal negative-zero thresholds.
- Fuzzy, semantic and GPU matching, CLI threshold parsing, and match filtering
  honor Decimal cutoffs with caller FloatOperation traps enabled.
- Split rejects boolean evaluation sizes, and GPU auditing accepts genuine
  NumPy integer counts while continuing to reject booleans and durations.

## [0.7.12] - 2026-12-18

### Fixed

- Report JSON preserves Decimal similarity cutoffs and their matching behavior.
  CLI high-precision thresholds preserve explicitly stricter cutoffs.
- Fuzzy and GPU matching require real scalar thresholds. GPU batches require a
  positive integer size before device initialization.
- JSON and JSONL exports preserve exact millisecond datetimes at timezone-adjusted
  year boundaries.
- Subnormal contamination rates retain precision under caller Decimal contexts.
  Dashboard filtering respects displayed numeric scores and preserves large row indices.
- PDF configuration and match-index tables paginate long individual rows.
- CLI gates accept finite Decimal limits beyond the binary64 range.

## [0.7.11] - 2026-12-18

### Fixed

- JSON and JSONL exports preserve exactly representable negative NumPy dates
  and durations at the millisecond range boundary.
- Reports round-trip extended-precision and fractional similarity cutoffs.
  Dashboard filters and score bars preserve imported scores below one.
- CLI thresholds and gates accept tiny nonzero scientific numbers beyond the
  Decimal exponent range, and gate diagnostics retain their magnitude.
- Contamination rates retain precision in the subnormal float range. PDF
  metrics paginate large evaluation counts.
- Fuzzy, n-gram and CPU semantic integer options reject durations and booleans.
  CPU semantic matching accepts in-range NumPy numeric cutoffs.

## [0.7.10] - 2026-12-16

### Fixed

- JSON and JSONL exports convert large Python durations exactly and reject
  sub-millisecond values.
- Fuzzy matching honors extended-precision NumPy thresholds and preserves them
  in report JSON. Fuzzy thresholds and n-gram integer options reject booleans.
- GPU audit reports preserve unrounded semantic scores for evidence filtering.
  The dashboard shows legacy negative scores with its default filters.
- Reports and the dashboard display positive contamination rates below float
  range. Decimal rates respect the 5% and 100% display boundaries.
- CLI gate failures show ordered percentages, including finite limits whose
  percentages exceed float range. Gate and similarity options accept zero
  significands with oversized scientific exponents.

## [0.7.9] - 2026-12-16

### Fixed

- JSON and JSONL exports preserve unsigned integers in nested sets and reject
  underflowing Decimal members before they replace a destination. Report JSON
  also accepts NumPy scalar thresholds used by the matching engines.
- The dashboard checks score and fuzzy threshold bounds before rounding JSON
  numbers and displays a nonzero rate when the contamination rate underflows.
- The CLI rounds split ratios and caps integer counts even at extreme exponent
  limits. Thresholds are checked before float conversion, and CI gates compare
  exact decimal limits with the fraction of flagged examples.
- Split enforces the MinHash permutation limit for every partition size.
  N-gram windows accept NumPy integer sizes and require integer collision counts.
  GPU audit rejects boolean thresholds before probing devices.

## [0.7.8] - 2026-12-15

### Fixed

- Public benchmark audits preserve integer answers in mixed benchmark data,
  including integers larger than the float range.
- JSON and JSONL dataset exports handle deeply nested records and reject nonzero
  Decimal values that underflow before writing any output.
- JSON Lines uses LF record boundaries, including when read through the `.json`
  compatibility path.
- Dashboard validation reports invalid numeric values and excessive nesting with
  the report path and identifies the affected numeric fields.
- The split CLI rounds decimal ratios exactly and caps equivalent integer counts
  consistently. Split validates selected engine options for every partition size.

## [0.7.7] - 2026-12-15

### Fixed

- CSV split exports preserve headers beyond the default CSV field limit.
- Cleaned, flagged, and split DataFrames preserve large JSON integers exactly,
  including when one partition is empty.
- JSON and JSONL exports and loaders share a record depth limit. Loads reject
  nonzero numbers that underflow to zero and name the affected file and record
  when an integer exceeds the conversion limit.
- JSON Lines rejects malformed whitespace on otherwise blank records, including
  when read through the `.json` compatibility path.
- The split CLI validates evaluation sizes before rounding. Split validates
  the selected engines' options even when a partition is empty.

## [0.7.6] - 2026-12-15

### Fixed

- Cleaned, flagged, and split DataFrames keep original column labels and
  preserve integer precision in mixed metadata. A full MultiIndex key can
  select the text column when other labels repeat.
- CSV keeps distinct labels that render as blank and writes a memoryview as
  the bytes in the view. JSON and JSONL reject invalid Unicode and inexact
  extended-precision floats before opening a destination.
- JSON and JSONL preserve numeric precision inside pandas indexes and
  structured NumPy arrays. Zero-dimensional string and bytes arrays serialize
  as scalars. Dates and durations use exact milliseconds across containers.
- Split rejects output paths that would require one destination to be both a
  file and the parent of another destination.

## [0.7.5] - 2026-12-14

### Fixed

- JSON and JSONL exports walk object arrays and nested Series, so a finite
  Decimal or float keeps full `float` precision on cleaned, flagged, and split
  files. Bytearrays use the same UTF-8 decoding as bytes. Zero-dimensional
  signed and unsigned integer arrays are written as exact JSON integers.
- Fractions serialize as JSON numbers when they round-trip exactly through a
  float. Complex values serialize as `imag` and `real`, with non-finite parts
  written as `null`. A fraction or finite complex component that would round
  or overflow raises `ValueError` before a destination is opened.
- Cleaned, flagged, and split exports accept a text column whose label is not
  a string. Rendering still finishes before any destination is opened.

## [0.7.4] - 2026-12-14

### Fixed

- Finite Decimal metadata is written as a full-precision JSON number on
  cleaned, flagged, and split JSON and JSONL exports. The number is
  `float(Decimal)`, the same precision already used for a Python float.
  A Decimal that is not a finite JSON number still raises ValueError before
  any destination is opened. CSV still writes the original decimal text.

## [0.7.3] - 2026-12-14

### Fixed

- JSON and JSONL exports reject column labels that become the same key after
  string conversion, such as `"1"` and `1`, before opening the destination.
  CSV export keeps those columns. The original string column keeps its header,
  so reloading it returns the text that was scored.
- A dataset value nested too deeply raises ValueError before a cleaned,
  flagged, or split export opens any destination.
- A Decimal that is not a finite JSON number raises ValueError before any
  split or cleaned export opens a destination. Non-finite Python and NumPy
  floats are still written as JSON null.

## [0.7.2] - 2026-12-14

### Fixed

- JSON and JSONL numbers that do not fit in a finite float are rejected,
  including when a later duplicate member would have replaced them. The check
  exits 2 and does not scan or write a report.
- Split rejects repeated column labels on every JSON or JSONL destination
  before opening any output, so a failed export leaves earlier files in place.
- A JSON document nested too deeply exits 2 with the file name instead of the
  interpreter's recursion message.

## [0.7.1] - 2026-12-14

### Fixed

- Fuzzy and n-gram matching can keep shared optional word boundaries while
  removing an in-word separator next to an edit.
- Exact, fuzzy and n-gram matching fold capital dotted I consistently when
  an optional separator interrupts a sequence of combining marks.
- N-grams and report diffs ignore sentence periods outside numeric quotes
  while preserving signs and decimal points inside.
- With slow semantic tokenizers, a word qualifies for the two-word passage
  minimum only if its lexical characters emit tokens.
- Cleaned, flagged and split DataFrames preserve values by column position
  when metadata labels repeat.
- HTML and PDF diffs keep shared words unmarked around edits separated by
  optional boundaries. PDF tab markers stay in their aligned gap and
  overlapping markers from both inputs appear once per tab.
- An empty `--output-json` argument fails suffix validation before a scan
  runs or a report is written.

## [0.7.0] - 2026-12-14

### Fixed

- Fuzzy and n-gram matching keep optional word boundaries next to edits in
  mixed-separator passages. Exact, fuzzy and n-gram matching fold accented
  mapped lookalikes to their Latin counterparts.
- N-gram matching and report diffs preserve trailing numeric signs and decimal
  points inside inverted Spanish punctuation.
- Semantic passage matching recognizes two-word trailing comments with an
  attached `#`. Bracketed passages use the model-token and lexical-word
  minimums.
- Cleaned, flagged and split DataFrames preserve nullable integer metadata.
  CSV reloads accept long fields written by VeraScan.
- HTML and PDF word diffs keep shared words unmarked when edit paths tie.
  PDF diffs name undrawable whitespace at text edges and on either side of
  an aligned passage. HTML benchmark filters distinguish labels that display
  the same omission marker.
- The CLI requires a `.json` extension for `--output-json` and validates it
  before scanning or writing reports.

## [0.6.9] - 2026-12-13

### Fixed

- Semantic matching finds interior insertions in equal-length rows and
  recognizes trailing comments of up to two words. Split passage covers use
  the six-model-token minimum with two lexical words per piece. Unknown
  tokens use their source spelling for lexical comparisons.
- Dotted-I folding handles optional separators before the combining dot.
  Fuzzy matching combines identifier underscores with mixed separators.
  Mixed n-gram lookups keep leading numeric punctuation and count those
  matches toward the document-frequency cap. Unicode quotes preserve the
  numeric punctuation they enclose.
- JSON and JSONL reject nonstandard numeric literals and diagnose invalid
  Unicode in repeated object members. Cleaned and split JSON exports retain
  the full precision of finite metadata floats.
- HTML benchmark summaries and filters display omission markers for NULs and
  unpaired surrogates. HTML and PDF diffs keep shared words unmarked across
  optional separators. PDF names undrawable whitespace in whitespace-only
  matches.

## [0.6.8] - 2026-12-13

### Added

- `verascan check --output-json` writes a JSON sidecar alongside a PDF or HTML
  report.

### Fixed

- Semantic passage matching recognizes non-adjacent word swaps, exchanged
  blocks, brackets, short trailing comments, and split identifiers.
  Repetitive tails retain valid multi-row passage covers.
- Matching folds Greek capital nu, canonically equivalent dotted I, and
  typographic apostrophes and hyphens. Fuzzy matching recognizes underscores
  used as word boundaries. N-gram scores count occurrences. N-gram matching
  and report diffs preserve trailing numeric signs and decimal points.
- Dataset errors identify malformed CSV rows and invalid Unicode by file and
  location. Exact and fuzzy matching report unpaired surrogates as input
  errors. JSON reports escape legacy surrogate values, and HTML names
  omitted surrogates and NULs.
- CLI output checks reject input and output aliases, including hard links.
  Report commands create missing output parents. The CLI validates similarity
  thresholds, rejects inapplicable Hugging Face options on `check`, and lists
  each selected method once.
- Cleaned and split exports keep integer values in columns that contain nulls.

## [0.6.7] - 2026-12-01

### Fixed

- **Y1–Y3.** Semantic one-edit matching uses model word boundaries around
  punctuation. Split pieces require two lexical words that emit model tokens,
  and each evaluation row receives its own split-cover work budget.
- **Y4–Y8.** Lexical matching folds additional Cherokee, Hebrew, and Canadian
  Syllabics lookalikes and treats Hangul fillers and the Braille blank as soft
  separators. Mixed readings retain canonical accent order and word boundaries
  around edits, including when n-grams strip parentheses.
- **Y9–Y10.** N-grams discard Unicode punctuation-only tokens. Split summaries
  report separate rates for short verbatim copies, short near-copies, and
  overlap affected by the n-gram frequency cap.
- **Y11–Y12.** Review diffs locate deleted occurrences of repeated words and
  show changes to decimal points, signs, and percentages in numeric tokens.
- **Y13–Y15.** HTML, PDF, and dashboard match labels show the value used by
  score filters. Semantic JSON exports retain the unrounded cutoff score, and
  identical semantic inputs pass a cutoff of 1.0.

## [0.6.6] - 2026-11-30

### Fixed

- **X1–X2.** Semantic containment requires six model tokens and two lexical
  words. Tokenizer-ignored characters and punctuation-only tokens cannot
  satisfy the word floor. The one-edit rescue uses the same floor for the
  source span and compares words by their tokenizer IDs. A five-token
  verbatim span stays on the embedding path.
- **X3.** Split-passage matching finds covers that use multiple training rows
  even when one row contains several of the pieces. Reordering the training
  rows preserves the eligible pairs and scores.
- **X4–X6.** Lexical matching folds additional Armenian, Latin, and Greek
  lookalikes and treats invisible marks such as the combining grapheme joiner
  and variation selectors as soft separators. Deleting a soft separator
  between a base letter and an accent restores canonical composition.
- **X7–X8.** Fuzzy and n-gram matching resolve mixed separator roles around
  substantive edits. N-gram matching reads mixed separators on either side
  and resolves each pair independently. The document frequency cap still
  applies across training rows.
- **X9–X11.** Split residuals use the n-gram tokenizer for short rows and check
  every separator reading for capped grams. When short near-copies and
  capped grams both remain, the split reports both rates.
- **X12–X13.** HTML, PDF, and dashboard diffs show insertions where they occur
  and preserve a sign directly before a number.
- **X14.** Fuzzy matches retain their unrounded MinHash estimate for the
  Python and dashboard score filters. Reports keep the existing rounded
  scores, and older JSON reports continue to filter by their saved score.
- **X15.** Every positive dashboard score has a visible bar, and only a
  score of 1 fills it.

## [0.6.5] - 2026-11-29

### Fixed

- One ordinary word no longer scores as a contained passage when the tokenizer
  splits it into six or more pieces. A passage of at least two words and six
  tokens still scores 0.9999.
- Inserting, substituting, or swapping one word inside a contained passage
  stays at or above the caller's threshold, up to 0.9999, as does deleting
  an interior word. Deleting an edge word leaves a verbatim span: six or
  more tokens keep the containment cap, and a shorter span is the same pair
  as hosting that shorter text, so it stays off the cap. A passage split
  into pieces of two or more words stays at or above the threshold too. Two
  substitutions stay unmatched, and a piece of one word is not a split cover.
- A threshold above 0.9999 still leaves a non-identical passage unmatched.
  Identical documents still score 1.0.
- The default scan folds confusable letters outside the mapped Cyrillic set,
  including Greek and Latin lookalikes and Turkish capital I.
- A format character used both inside a word and as the spaces is no longer a
  clean scan. A no-break space or other exotic space inside a word is not
  either. The same character used only as a space still matches.
- An n-gram split reports twelve-word near-copies instead of 0.0% residual
  leakage. A short exact copy no longer hides long near-copies the frequency
  cap dropped.
- An n-gram overlap that shares almost every gram stays below 1. N-gram folds
  the same copies exact scores at 1.0. Rows shorter than the gram, and grams
  the frequency cap drops, are unchanged.
- HTML and PDF diffs no longer strike characters the fold removed, and an
  extra word no longer strikes a copy both sides still contain.
- The match label no longer prints a number below the score that admitted the
  pair. The dashboard score bar stays short of full when the score is below 1.

## [0.6.4] - 2026-11-28

### Fixed

- Semantic containment no longer scores a short token span, including one
  common word, as a verbatim passage. A passage of at least six tokens that
  sits inside a longer document still scores below 1.
- One edited word inside a contained passage stays above the default
  threshold. A passage split across two training documents does too. A score
  of 1.0 still means the compared passages agree.
- A contained passage stays at 0.9999 when the threshold is above that cap,
  so a shorter document is not stored as a perfect match.
- An n-gram split reports residual overlap when retained rows share a gram
  the frequency cap removed, including rows that are not exact copies. A mix
  of short copies and capped long copies names both limits.
- `--fail-above` prints two different percentages when the rate and the gate
  collapse to one float after multiplying by 100. A rate that would round to
  100% but is not the whole evaluation set keeps extra digits.
- A cosine below 1 is not stored as 1.0, including 0.999991. The match label
  does not print 1.0000 for a score kept below 1.
- HTML and PDF word diffs leave a line unmarked when both sides contain the
  same words, including a word that only moved. A tab that does not change
  those words is unmarked in both reports. A tab the PDF font cannot draw is
  still named when that row contains it.
- The default exact and fuzzy scan folds zero-width characters and Cyrillic
  homoglyphs, so those copies are not reported as clean.

## [0.6.3] - 2026-11-25

### Fixed

- Semantic scores keep a verbatim passage that is contained in a longer
  document, including a passage the document ends with. A score of 1.0 still
  means the compared passages agree.
- An n-gram-only split reports verbatim overlap when repeated long rows lose
  their grams to the frequency cap, instead of claiming no residual leakage.
- The `--fail-above` failure line shows two different percentages when the
  summary format would round the rate and the gate to the same text.
- Fuzzy and semantic scores stay at or above the threshold that admitted the
  pair. Four-decimal rounding no longer turns a cosine below 1 into 1.0.
- HTML and PDF word diffs replace a repeated word in place, so copies that
  appear on both sides are not struck.
- PDF word diffs name control characters the bundled font cannot draw, in the
  same way they name an omitted emoji.

## [0.6.2] - 2026-11-25

### Fixed

- CSV loading keeps NUL characters and a leading UTF-8 BOM, matching JSON and
  JSONL, so a dataset written by Verascan reloads as the same text.
- Benchmark audits no longer overwrite fields named `answer` or `subject`.
  In-memory benchmark counts use the same labels as the JSON report.
- HTML and PDF reports share one word alignment, so a repeated word is not
  deleted from the HTML diff.
- Semantic scores compare overlapping passages past the embedding window, and
  a score of 1.0 means those passages agree. Thresholds outside 0–1 are
  rejected. CPU search lists every training row at or above the threshold, and
  stored scores stay inside -1–1.
- A real n-gram hit no longer displays as zero. HTML and PDF print the stored
  score to four decimals, and the HTML banner shows flagged examples beside
  the pair count.
- `--fail-above` rejects non-finite values. The failure line uses the same
  percentage as the summary.
- Report paths must end in `.pdf`, `.json`, or `.html`. Outputs that resolve
  to the same file are rejected before anything is written.
- Fuzzy matching keeps every pair whose MinHash estimate meets the threshold.
- An n-gram-only split reports verbatim overlap when retained rows are
  identical and shorter than the gram.
- PDF reports name characters the bundled font cannot draw, including emoji
  that were part of a matched string.

## [0.6.1] - 2026-11-18

### Fixed

- Preserve literal CSV text, reject missing text values in tabular inputs,
  and reload cleaned, contaminated, and split dataset exports in every supported format.
- Reject empty detection method lists and compare full MinHash signatures at a
  fuzzy threshold of 1. Identify the engines governed by the similarity threshold.
- Align contamination rates and status cutoffs across report formats and the
  dashboard, fit small rates in PDF covers, and escape benchmark labels in HTML.
- Route audit split aliases to the intended dataset and label synthetic
  benchmarks in reports.
- Handle report filename suffixes case-insensitively and report CLI user errors
  with exit code 2, including missing optional dependencies.
- Distinguish evaluation ratios from row counts on the CLI and show moved and
  dropped rows relative to the original split input.

## [0.6.0.post1] - 2026-11-05

### Changed
- Reworked the README around the 0.6.0 GPU and reporting workflow, with new
  dashboard captures, the supplied dark/light screenshots, a banner and a workflow diagram.
- Package builds now derive the PyPI Markdown description from the README and
  convert screenshot references to absolute GitHub URLs. Removed obsolete HTML report previews.
- Replaced the hardcoded PyPI version badge with a live badge and scoped the CI
  badge to pushes on `main`.

## [0.6.0] - 2026-11-03

### Added
- **Dedicated NVIDIA GPU auditing** through `verascan.gpu_audit()` and `verascan gpu`.
  - CUDA availability checks before dataset loading, selected `cuda:N` devices,
    and CLI device name, CUDA runtime, free/total memory diagnostics.
  - SentenceTransformer embeddings explicitly on CUDA; GPU-preferred FAISS
    inner-product search over normalized float32 embeddings.
  - Visible FAISS-CPU index fallback after GPU index creation, insertion, or
    search failure, while embeddings remain on CUDA. CUDA/embedding failures
    report actionable errors rather than silently using CPU embeddings.
  - Default GPU batch size 256, batched encoding/indexing/search with tqdm
    progress, optional `max_train` / `--max-train` and per-benchmark
    `max_eval` / `--max-eval`, model and dataset split/config controls.
  - Up to ten nearest training neighbors per evaluation row, filtered by score.
- **PDF export** via `report.to_pdf("report.pdf")` on both contamination and audit
  reports, plus `.pdf` CLI output for `check`, `audit`, and `gpu`.
  - Summary cover with contamination rate, train/eval sizes, methods, benchmarks;
    paginated score tables and full highlighted word-level differences.
  - ReportLab rendering independent of the HTML template, with bundled licensed
    DejaVu fonts, safe dataset markup escaping, page footers, and long-text support.
- **Local Streamlit dashboard** via `verascan dashboard report.json`.
  - Custom monochrome workspace with pure black/white themes and a header
    toggle that preserves filters and selection. Grayscale charts, controls,
    semantic pair table and word differences; color reserved for status.
  - Clean/Low/High status card, train/eval/match/rate metrics, and a dedicated
    clean state without empty charts.
  - Method and benchmark charts for reports with matches, score/method/benchmark
    filters, literal search, paginated pairs, side-by-side source text and diffs.
  - `--demo` previews five planted pairs without modifying the real report.
  - Compatible with existing JSON exports; optional `[dashboard]` extra
    (Python 3.11+), launched on localhost using the active Python environment.
- **GPU extra**: `pip install "verascan[gpu]"` requests sentence-transformers,
  faiss-gpu, torch, and datasets; documented CUDA PyTorch and FAISS platform constraints.
- GPU mocking/fallback tests, PDF content/pagination tests, dashboard widget tests,
  and CLI coverage for the new paths.

### Changed
- FAISS capability checks distinguish CPU installations before indexing and
  emit one clear CUDA-preserving fallback line. GPU installations prefer the
  standard resource/transfer API, with direct GPU flat-index construction when
  the transfer helper is unavailable. CPU-only detection avoids duplicate encoding.
- PDF cover now uses a navy summary panel, status/rate, size tiles and a
  dedicated audit-configuration section.
- GPU installation selects FAISS-CPU on Windows and non-x86-64 Linux platforms
  rather than requesting unavailable FAISS-GPU wheels. CUDA embeddings remain
  mandatory; Linux x86-64 continues to prefer FAISS-GPU.
- CPU-only PyTorch builds now produce an explicit CUDA installation diagnostic,
  even when an NVIDIA GPU and driver are present.
- PDF and the JSON dashboard are the primary reporting workflows; JSON and
  self-contained legacy HTML exports remain supported.
- GPU HF inputs default to the full training split; existing CPU dataset bounds,
  matching behavior, and `check` / `audit` / `split` defaults are unchanged.
- Added ReportLab to core dependencies. Version remains sourced by Hatch from
  `src/verascan/_version.py`, now `0.6.0`.

## [0.5.0] - 2026-10-01

### Added
- **Hugging Face Dataset Ingestion by Name**:
  - Automatically load Hugging Face datasets when passing a dataset name string (e.g. `train="imdb"`, `train="gsm8k"`, or `train="openai/gsm8k"`).
  - Safe default partition bounds: defaults to `train[:2000]` for training inputs and `test` for evaluation inputs to prevent accidental multi-gigabyte downloads.
  - Granular split & configuration controls: `train_split`, `eval_split`, `split`, and `config` parameters in `verascan.check()`, `verascan.audit()`, `verascan.split()`, and the CLI.
  - Helpful error messages: raises `ImportError: Install with pip install "verascan[hf]"` if the `datasets` dependency is missing, or a descriptive error when a dataset is unresolvable.
  - Seamless interoperability: works identically across `verascan.check()`, `verascan.audit()`, and `verascan.split()` without breaking existing inputs (`list[str]`, `list[dict]`, `pandas.DataFrame`, `datasets.Dataset`, or local files).

### Changed
- **Silent Report Summary (`report.summary()`)**:
  - `ContaminationReport.summary()`, `AuditReport.summary()`, and `SplitResult.summary()` now return the formatted summary string without writing to `stdout`.
  - CLI commands (`verascan check`, `verascan audit`, `verascan split`) print the returned summary using `typer.echo`.

## [0.4.1] - 2026-09-24

### Fixed
- **Contamination Rate Display**:
  - Never display `"0.0%"` when matches exist; formats very small non-zero rates with high precision (e.g. `0.006%` or `0.013%`) so the status banner and metrics are non-contradictory.
  - Aligned singular/plural wording for match counts in the status banner.
- **Loader Support for `list[dict]`**:
  - Added support for passing `list[dict]` to `check()`, `split()`, `load_texts()`, and `load_eval_payload()`, extracting the specified `column` (e.g. `column="question"`).
  - Preserves tabular records and column structure for downstream cleaned dataset export.
- **Clearer Dataset Name / Missing File Error**:
  - Improved error when passing a non-existent path or dataset name string (e.g. `'imdb'`): raises `FileNotFoundError: Not a data file: 'imdb'. Pass a file path, list[str], DataFrame, or Hugging Face Dataset object.`

## [0.4.0] - 2026-09-07

### Added
- **Public Benchmark Contamination Audit (`verascan.audit`)**:
  - `verascan.audit(train="train.jsonl", benchmarks=["mmlu", "gsm8k", "humaneval"])` audits a training dataset against popular public evaluation benchmarks.
  - Built on top of existing `check()` detection engines (`exact`, `ngram`, `fuzzy`, `semantic`) without duplicating logic.
  - Returns an `AuditReport` subclass of `ContaminationReport` with `benchmark_counts` and `by_benchmark()` helper methods.
- **Benchmark Presets**:
  - `mmlu`: `cais/mmlu` (config `all`, `test` split), extracting `question`.
  - `gsm8k`: `gsm8k` / `openai/gsm8k` (`test` split), extracting `question`.
  - `humaneval`: `openai_humaneval` (`test` split), extracting `prompt`.
- **Synthetic Stand-Ins (`--synthetic` / `synthetic=True`)**:
  - High-fidelity synthetic representations of `mmlu`, `gsm8k`, and `humaneval` for offline and deterministic CI/local testing without network downloads.
  - `allow_synthetic=True` fallback when Hugging Face download is unreachable.
- **CLI Audit Command (`verascan audit`)**:
  - `verascan audit --train train.jsonl --benchmarks mmlu,gsm8k,humaneval --output audit.html`.
  - Supports `--methods`, `--threshold`, `--column`, `--output`, `--output-json`, `--fail-above`, and `--synthetic`.
- **HTML Report Benchmark Visualizations**:
  - Added benchmark provenance badges (`[gsm8k]`, `[humaneval]`, `[mmlu]`) on match cards.
  - Interactive benchmark filter tabs (`All Benchmarks`, `mmlu`, `gsm8k`, `humaneval`) with dynamic count chips.
  - Summary metrics card displaying audited benchmark count and contamination breakdown.
- **GitHub Actions CI**:
  - Added `.github/workflows/ci.yml` testing pushes and pull requests on Python 3.11 with `pytest`.

## [0.3.0] - 2026-09-02

### Added
- **Leak-Free Dataset Splitting (`verascan.split`)**:
  - `verascan.split(data, eval_size=0.2, methods=["exact", "fuzzy"], seed=42)` partitions a dataset into training and evaluation sets while guaranteeing zero exact, fuzzy, or semantic leakage.
  - Iterative leak purification: detects candidate leakage between splits and moves contaminated candidate eval examples out of eval (into train by default, preserving all samples).
  - Supports `move_to="train"` (default) or `move_to="drop"`.
  - Type-safe format preservation: returns `list[str]` for string list inputs, and `pandas.DataFrame` (preserving all original columns) for DataFrames, CSV, JSONL, and HuggingFace Datasets.
  - Direct file output options: `output_train` and `output_eval` supporting `.csv`, `.jsonl`, and `.json`.
- **CLI Command (`verascan split`)**:
  - `verascan split --input data.jsonl --eval-size 0.2 --output-train train.jsonl --output-eval eval.jsonl`.
  - Configurable `--methods`, `--threshold`, `--column`, `--seed`, `--move-to`, and `--no-progress`.
- **`ngram` detection method**: GPT-3-style word *n*-gram overlap (Brown et al., 2020).
  - Lowercases text, strips punctuation per token, builds word 13-grams by default.
  - Drops training grams appearing in ≥ `ngram_max_count` documents (default 10).
  - Flags eval examples that share any retained gram; score is the per-pair overlap ratio.
  - API: `methods=["ngram"]` with optional `ngram_n` / `ngram_max_count`.
  - CLI: `--methods ngram` (combinable with `exact`, `fuzzy`, `semantic`).
- **Total Matches Property**:
  - Added `report.total_matches` convenience property on `ContaminationReport`.

## [0.2.0] - 2026-08-31

### Added
- **Cleaned eval export**: After `check()`, emit a decontaminated evaluation set with flagged rows removed.
  - `ContaminationReport.cleaned_eval()` returns a `list[str]` or `pandas.DataFrame` matching the original eval input (extra columns preserved).
  - `ContaminationReport.to_cleaned(path)` writes CSV / JSONL / JSON.
  - `contaminated_eval()` / `to_contaminated(path)` export the flagged rows.
  - CLI: `verascan check --output-cleaned PATH`.
  - Empty-contamination case returns the original eval unchanged.

## [0.1.0] - 2026-08-22

### Added
- **Core Detection Engines**:
  - `exact`: Ultra-fast SHA-256 hash-based matching with case and whitespace normalisation.
  - `fuzzy`: Near-duplicate detection using MinHash and Locality-Sensitive Hashing (LSH) via `datasketch`.
  - `semantic`: Embedding-based semantic similarity search with `sentence-transformers` and FAISS vector indexing.
- **Unified Data Loading**:
  - Direct support for Python `list[str]`, `pandas.DataFrame`, `JSONL`, `CSV`, and HuggingFace `datasets.Dataset`.
  - Custom column selection for tabular and nested datasets.
- **Reporting & Visualization**:
  - `ContaminationReport` class with query helpers (`flagged()`, `contamination_rate`, method breakdown metrics).
  - Modern, self-contained, responsive HTML reports with interactive filters, search, word-level diffs, and health indicators.
  - Machine-readable JSON export (`to_json()`) and dictionary conversion (`to_dict()`).
- **Command-Line Interface (CLI)**:
  - `verascan check` command with multi-method selection, threshold configuration, and output path options.
  - `--fail-above` CI gate flag to exit with non-zero status when contamination exceeds acceptable limits.
- **Quiet & Clean Runtime**:
  - Automatic environment configuration to silence noisy backend C++/oneDNN and framework deprecation warnings.
  - Zero startup latency for core exact/fuzzy operations.
