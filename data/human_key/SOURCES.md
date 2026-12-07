# Sources for the human-authored Cree word-splitting key

Every row in `cree_splits.csv` comes from a human author who printed a morpheme
break, or from a paradigm table in which the author isolates the affix. **No split
in this directory was produced by the GiellaLT transducer.** `code/build_human_key.py`
never loads `hfst`; every row is checked mechanically so that the printed pieces
concatenate back to the printed word, and candidates that need an unprinted
morphophonemic step are dropped rather than guessed (the drop counts are in
`results/human_key_stats.json`).

Collected 30 November 2026. Orthography is normalised to circumflex SRO the same
way the FST pipeline does (`ā→â ē→ê ī→î ō→ô ū→û`, one character to one character,
so boundary offsets are unchanged); the spelling as printed is kept in `orig_form`.

## Totals

| file | rows |
| --- | --- |
| `cree_splits.csv` | **903** (833 distinct words; 469 Plains Cree rows over 463 words, 2 Swampy Cree, 432 Woods Cree rows over 378 words) |
| `unsplit_forms.csv` | **774** (753 Bloomfield 1934, 21 Okimāsis vocabulary items) |
| `fst_lineage.csv` | **11** — itwêwina output, deliberately **not** part of the key |

By split type: `human_explicit` 607, `human_paradigm` 293, `human_lexical` 3.
By confidence: `high` 780, `medium` 3, `conflict` 120 (60 words on which two
sources or two analyses disagree; both splits are kept, as instructed).
By word class where the source states one: VTA 150, VTI 49, VAI 34, unstated 670.
By lineage (`lineage` column): `fst_team` 417 rows, `independent` 486 rows. A row
is `fst_team` when its source is Okimāsis, Snoek, Harrigan, Schmirler or Arppe.

Rows whose pieces do not concatenate to the printed word are not in the file:
the builder counted 2 such Schmirler candidates, 2 Snoek analyses whose
de-hyphenation is not the surface form (`ni-atimw-isis` for `nicēmisis`), and 236
Dacanay candidates that carry gloss labels inside the morpheme string. Every
candidate transcribed from Meet Cree and the Oxford chapter passed the check.

---

## 1. Wolfart 1973, *Plains Cree: A Grammatical Study*

- URL: https://iportal.usask.ca/record/50611
- Licence: © American Philosophical Society, *Transactions* n.s. 63(5). Not open access.
- Extracted: **0 rows.** The record page is behind a Cloudflare bot check
  (`Attention Required!`), and the volume is a print monograph, not a PDF.
- Blocked. Upload `wolfart1973_plains_cree_grammatical_study.pdf` to the uploads
  folder if a copy is available; the parser targets its hyphenated example lines
  and paradigm tables.

## 2. Okimāsis, *Cree: Language of the Plains* (textbook + workbook)

- URLs: https://ctl.uregina.ca/assets/creelanguageoftheplainstextbook.pdf ·
  https://ctl.uregina.ca/assets/creelanguageoftheplainsworkbook.pdf ·
  record https://ourspace.uregina.ca/handle/10294/8401
- Licence: CC BY-NC-ND 4.0 (stated on the workbook copyright page).
- Extracted:
  - Textbook: **324 rows** — 251 `human_paradigm` (derivation equations
    `base + -affix = derived`, singular/plural, diminutive and locative tables,
    and the VAI/VTI/VTA slot charts with their worked examples), 73
    `human_explicit` (preverb and compound hyphenation printed in the text).
  - Workbook: **22 rows**, `human_explicit` (drill sentences with hyphenated
    preverb sequences).
  - Plus **21** vocabulary items in `unsplit_forms.csv` (word + English gloss,
    no boundary printed).
- What was not extracted: the ~430 pages of running example sentences. They carry
  English translations but no morpheme breaks, so their words were not split and
  were not routed to `unsplit_forms.csv` one by one (only the vocabulary lists
  were, because they pair a word with a gloss).
- Note on the licence: this is an ND licence. The rows are short citation-level
  excerpts with attribution; the CSV as a whole inherits the non-commercial,
  no-derivatives terms for these rows.

## 3. Schmirler, Harrigan, Arppe & Wolvengrey 2020, "Plains Cree Verbal Derivational Morphology"

- URL: https://altlab.ualberta.ca/wp-content/uploads/2020/01/PAC48_Schmirler_et_al.pdf
- Licence: paper © the authors (Algonquian Conference proceedings); PDF posted publicly, no open licence stated.
- Extracted: **15 rows** — 12 `human_explicit` (examples (1), (2) and the
  hyphenated preverb strings in the text), 3 `human_lexical` (Tables 2–3
  root/medial/final breakdowns).
- What was not extracted: most of Tables 2–3. The text dump loses the column
  alignment between the stem and the morpheme row, and several morpheme strings
  need morphophonemic steps (`-amaw-iso` → `-amâso`) that the table does not
  print as surface segments. Those were dropped, not reconstructed.

## 4. Snoek et al. 2014, "Modeling the Noun Morphology of Plains Cree"

- URL: https://aclanthology.org/W14-2205.pdf (ComputEL 2014, pp. 34–42)
- Licence: ACL Anthology, freely readable; the PDF states no open licence.
- Extracted: **1 row** (`o|maskisin|iwaw|a` for `omaskisiniwâwa`).
- What was not extracted: example (2) (`o-maskisin-is-iwâw-a`) and example (9)
  (`ni-atimw-isis` for `nicēmisis`). The first failed the surface-token check
  because the OCR writes the long vowel as a combining mark; the second is an
  underlying analysis whose morphemes do not concatenate to the surface form
  (suppletion `atimw` → `cēm`), so it is not a surface split and was dropped.

## 5. Harrigan, Schmirler, Arppe et al. 2017, "Learning from the computational modeling of the Plains Cree verb"

- DOI: https://doi.org/10.1007/s11525-017-9315-x (`Morphology` 27(4), 565–598)
- Licence: © Springer; subscription article. The publisher PDF was reachable
  from this host and is used for citation-level examples only.
- Extracted: **67 rows**, all `human_explicit` — Table 1 (direct/inverse VTA
  forms printed with hyphens, with translations), example (20), and the other
  hyphenated verb forms in the text.
- What was not extracted: the paradigm material in Tables 2–5 is frequency data,
  not printed segmentations.

## 6. Dahlstrom, *Plains Cree Morphosyntax*

- URL: https://escholarship.org/uc/item/7g81p0mw
- Licence: eScholarship (University of California); the item page is public.
- Extracted: **0 rows.**
- Blocked: every PDF request returned a 919-byte HTML block page, not a PDF
  (`https://escholarship.org/content/qt7g81p0mw/qt7g81p0mw.pdf` → 0 bytes, then
  919 bytes). Upload `dahlstrom1987_plains_cree_morphosyntax.pdf` to the uploads
  folder. This is the source most worth recovering: it is built from
  morpheme-level glossed examples, which is exactly `human_explicit` material.

## 7. Arppe, Schmirler, Harrigan & Wolvengrey 2019, "A Morphosyntactically Tagged Corpus for Plains Cree"

- URL: https://altlab.ualberta.ca/wp-content/uploads/2019/05/Arppe_et_al_PAC49.pdf
- Licence: paper © the authors; PDF posted publicly, no open licence stated.
- Extracted: **9 rows**, `human_explicit` (example (1) and the hyphenated titles
  and forms cited in the text).
- Note: this paper describes the *FST-built* corpus and its hand-verified gold
  standard. The verified analyses themselves (18,646 word types) are not
  published as data, so the paper contributes examples, not a key. Its gold
  standard is FST-derived and hand-corrected, i.e. not independent of the
  transducer.

## 8. Dacanay 2024, *Woods Cree (nîhithawîwin): A Grammatical Description and Computational Modelling*

- URL: https://era.library.ualberta.ca/items/6dfa8f9c-5ccb-4c4f-a84c-4719a11bb949
  (PDF: https://ualberta.scholaris.ca/bitstreams/212f69d7-8246-4eb3-9066-78bbe96c52e2/download)
- Licence: © Daniel Benedict Dacanay 2024, ERA open-access repository (MSc thesis).
- Extracted: **432 rows**, all `human_explicit`, all `dialect = Woods Cree`.
  These come from the interlinear examples, where the author prints a surface
  line and, beneath it, the same words with morpheme hyphens.
- What was not extracted: the paradigm tables (Tables 18–30) and the possessive
  paradigm (Table 10). They list inflected forms under person labels but do not
  print a break inside each form, so splitting them would be inference from the
  thesis prose rather than an author-printed break.
- These rows are kept separate from Plains Cree throughout: every evaluation in
  `code/eval_human_key.py` filters `dialect == "Plains Cree"`.

## 9. Bloomfield 1934, *Plains Cree Texts*

- URLs: https://archive.org/details/rosettaproject_crk_book-1 ·
  https://bloomfield.kiyanaw.net/
- Licence: public domain (American Ethnological Society vol. XVI, 1934;
  Internet Archive item).
- Extracted: **753 words in `unsplit_forms.csv`, 0 splits.** Bloomfield prints
  running text with no morpheme breaks, in his own transcription (`u` for the
  long back vowel, no length marks), and the volume's English is a facing
  sentence translation, not a word gloss. Each row therefore records the word as
  printed, the translation of its sentence (paired by sentence number within
  each text, not by global position), and a note saying the translation is
  sentence-level.
- What was not extracted: everything else. The OCR of a 1934 phonetic
  transcription is not SRO, so no transliteration was attempted — that would be
  guessing. `bloomfield.kiyanaw.net` was not usable as a data source in this run.

## 10. Cree Literacy Network, Plains Cree resource lists

- URLs: https://creeliteracy.org/ · https://plainscree.atlas-ling.ca/ ·
  https://resources.atlas-ling.ca/
- Licence: site content © Cree Literacy Network / the Atlas team; some posts
  carry their own CC terms.
- Extracted: **0 rows.** The CLN material checked is blog posts and teaching
  pages without glossed word lists that print boundaries; the atlas dictionary
  is the FST-backed `itwêwina`/ALTLab stack (source 11), so its analyses are not
  independent. No Cree-word list with author-printed morpheme breaks was found
  on these sites in this pass.

## 11. Wolvengrey, *Cree: Words* and itwêwina

- URLs: https://itwewina.altlab.app/ · https://plainscree.atlas-ling.ca/
- Licence: dictionary data © Arok Wolvengrey / University of Regina Press;
  itwêwina interface by ALTLab.
- Extracted: **11 rows in `fst_lineage.csv`, none in the key.** The entries
  expose root/medial/final notes and FST-generated paradigm tables; the
  hyphenation in forms such as `ê-kî-nitawi-kâh-kîmôci-kotiskâwêyâhk` is the
  transducer's own segmentation.
- As instructed, any row from this lineage is marked `split_type = fst_lineage`
  and kept out of `cree_splits.csv`.

## 12. UniMorph `cre`

- URL: https://github.com/unimorph/cre · local copy `data/external/unimorph_cre.tsv`
- Licence: CC BY-SA 3.0.
- Extracted: **0 rows.** Confirmed again in this run: 9,577 rows, 6,443 unique
  forms, 32 lemmas, **no** segmentation marker of any kind (no `|`, `·`, `@@`,
  or hyphen in any form). It is an inflectional paradigm list
  (lemma + features + surface form), not a segmentation resource. See
  `results/external_key_check.json` (E25).

## 13. LDC LORELEI morphological segmentation (Mott et al. 2020)

- Paper: https://aclanthology.org/2020.lrec-1.493.pdf
- Licence: LDC user agreement, paid membership; the paper is ACL Anthology.
- Extracted: **0 rows. Not applicable.** The annotated data covers nine
  languages — Akan, Hindi, Hungarian, Indonesian, Russian, Spanish, Swahili,
  Tagalog, Tamil — and ships inside the LORELEI Representative Language Packs.
  No Cree or other Algonquian language is included, so there is nothing to
  obtain even with an LDC membership.

## 14. Additional searches

| source | URL | licence | rows | outcome |
| --- | --- | --- | --- | --- |
| Wolfart & Carroll, *Meet Cree* (2nd ed.) | https://archive.org/details/uap_9781772124125 | University of Alberta Press, open access on archive.org | **45** | Recovered in this pass from the archive.org upload of the 1981 second edition; see §15 for the OCR problem and what was extracted. |
| Wolfart 1996, "Sketch of Cree" | https://archive.org/details/rosettaproject_crk_detail-1 | Internet Archive, public | 0 | Re-checked this pass: still a single page. The 33 KB PDF is a one-page image (the printed page is p. 390 only), and the 1,258-byte OCR text is that page's introduction. The full sketch (pp. 390–439) is not in the item. |
| East Cree dictionary | https://dictionary.eastcree.org/ | © Cree School Board / Atlas | 0 | Entry pages require a login ("Please enter your email and password"). No bulk data, and East Cree is a different dialect in any case. |
| Moose/Swampy Cree glossaries | https://spokencree.org/glossary · https://dictionary.moosecree.atlas-ling.ca/ | © Atlas team | 0 | Offline at collection time: "Due to the worldwide cybersecurity issue caused by the php2shell vulnerability we have had to temporarily take our various websites and resources offline". |
| ODIN 2.1 (IGT database) | https://depts.washington.edu/uwcl/odin | CC BY 4.0 | 0 | 158,007 IGT instances over 1,496 languages, but the download is generated by a form (`generate-download-link.php`) and there is no browsable language index; whether `crk` is present could not be verified without downloading the full archive. Not counted as a source. |
| Algonquian Text Society editions | — | print | 0 | No open full text found. The Ahenakew–Wolfart editions are the corpus behind the ALTLab FST, so their analyses would not be independent even if obtained. |

## 15. Wolfart & Carroll 1981, *Meet Cree: A Guide to the Cree Language* (2nd ed.)

- URL: https://archive.org/details/uap_9781772124125
  (PDF: `https://archive.org/download/uap_9781772124125/9781772124125_WEB.pdf`, 12.9 MB)
- Licence: © The University of Alberta Press 1981; the upload is the University
  of Alberta Press open-access edition (ISBN 978-1-77212-412-5). Citation-level
  excerpts only.
- Extracted: **45 rows**, all `human_paradigm`, Plains Cree — the `maskisin-`
  'shoe' and dependent `-têm-` 'horse, dog' paradigms (pp. 51–52), the possessor
  prefixes with `astotin-` 'cap' (p. 44), the number/obviation table (p. 39), the
  dependent nouns (p. 46: `niskîsik`, `natay`, `nimosôm`, `nôhkom`, `nîki`),
  `miskîsik`, and the two locatives (p. 47). Each row records the affix the book
  prints beside the form (`ni-`, `-inân`, …); the builder only puts that affix at
  the edge of the printed word.
- **OCR warning.** The PDF's text layer is tesseract and is not usable for these
  forms: it reads `h` as `b` or `k`, `î` as `f`, and drops the long-vowel marks
  (`nimöbkomân` for `nimôhkomân`, `wfsahkecahk` for `wîsahkêcâhk`, `sfsip` for
  `sîsîp`). The 45 rows were read off the page images at 2370×3573 (extracted
  with pypdf), which are clean; `data/human_key/text/meetcree_checked.tsv` holds
  the checked transcription and the printed line each row came from. Nothing was
  repaired by rule — a form that could not be read was left out.
- What was not extracted: the verb-inflection chapter (pp. 53–79). Its tables
  are legible on the page images but its OCR is badly broken, and transcribing
  them all would have doubled the manual pass; they are the obvious next tranche.
  The Type III `w`-linker forms (`atimwak`, `atimwa`, `maskêkwa`) were dropped
  because the book describes the inserted `w` without printing it as a piece, so
  the boundary would have been our placement, not the author's.
- Why the rows count as independent: the book was written in 1973/1981, four
  decades before the GiellaLT transducer, and the author (Wolfart) is a
  descriptive Algonquianist, not a member of the transducer team.

## 16. Oxford, "Algonquian" (Routledge handbook chapter)

- URL: https://home.cc.umanitoba.ca/~oxfordwr/papers/Oxford_Algonquian_Routledge.pdf
- Licence: © Routledge; the author posts the PDF publicly. Citation-level
  examples only.
- Extracted: **10 rows**, all `human_explicit` — 8 Plains Cree and **2 Swampy
  Cree**, the first Swampy rows in the key. The chapter prints interlinear Cree
  with hyphens inside the Cree line: `ta-wâpaht-am`, `kêkwân-iniw` (Swampy, ex. 6,
  citing Russell & Reinholtz 1995); `ki-wâpam-â-wâw`, `wâpam-â-yêk`,
  `wâpam-ihk` (Plains, ex. 16); `ni-kiskêyiht-ên`, `ni-kiskêyim-âw`,
  `nôhtê-sipwêhtê-t` (Plains, ex. 18, citing Dahlstrom 1991);
  `ni-wâpam-â-nân-ak`, `ni-têm-inân-ak` (Plains, ex. 20, citing Wolfart 1973).
- The chapter also prints Meskwaki, Passamaquoddy, Ojibwe and Oji-Cree. Those
  were **not** harvested: the dialect label would be wrong (Oji-Cree is not
  Cree) and a blanket hyphen parser would file them as Plains Cree. Only the
  ten lines in `data/human_key/text/oxford_checked.tsv` are used.
- This is also a partial recovery of two blocked sources: Wolfart 1973 and
  Dahlstrom 1991 are cited by the examples, but only these few forms are quoted,
  not their paradigms.

## 17. Attempted this pass, not extracted

**Wolfart & Ahenakew 1998, *The Student's Dictionary of Literary Plains Cree*
(Memoir 15).** Listed at <https://umanitoba.ca/linguistics> (Memoir 15, pp.
[xiii],425, ISBN 0-921064-15-2, price not listed) where the series is sold **by conventional
mail only**: "These volumes are available by conventional mail only", cheques to
Voices of Rupert's Land. There is no PDF, no online text and no repository copy;
Google Books and the UBC RelLex entry show no preview. Published descriptions of
the entry format (UBC RelLex; Pruett's review in *Language* 76.4) describe
headword stem + English gloss + grammatical category, with no morpheme
segmentation. Since no copy could be opened, this is reported as *unverified and
not extracted*, not as "it prints no breaks". The exact URL to try again:
<https://umanitoba.ca/linguistics>.

**Uploads.** No `uploads/` folder and no uploaded files were present anywhere in
this project at the time of this pass (the repository root, `research/`, and
the home directory were checked). Wolfart 1973 and Dahlstrom 1991 therefore
remain unprocessed; the filenames requested earlier
(`wolfart1973_plains_cree_grammatical_study.pdf`,
`dahlstrom1987_plains_cree_morphosyntax.pdf`) are still the right targets.

**Moose/Swampy Cree Conversation Manual**
(<https://resources.atlas-ling.ca/media/Manual-Mushkegowuk-FINAL-text-only-colour-v2.pdf>).
Considered for Swampy rows and not extracted: it prints phrases, not morpheme
analyses, and its only internal hyphens follow preverbs (`âpihtâ-kîšikâw`). Its
roman orthography uses `š` for the N-dialect sibilant, which SRO does not have,
so converting the forms would be a transcription decision of ours rather than
the source's. The Swampy rows in the key come from Oxford §16 instead.

## What this means for independence

Of the 903 rows, **469 are Plains Cree** (463 words), 2 Swampy Cree and 432 Woods
Cree. The Plains rows come from Okimāsis, Harrigan et al., Schmirler et al.,
Snoek et al., Arppe et al., Meet Cree and the Oxford chapter. The first five are
`fst_team` lineage: Harrigan, Schmirler, Snoek and Arppe are written by the team
that built the transducer, and Okimāsis is flagged with them here at the user's
direction (her grammar is one of the descriptions the ALTLab project worked
from, and its paradigms resemble the FST's analyses).
The `lineage` column marks each row, and E27 reports the evaluation on the
`independent` subset separately. That subset is small — **52 of 463 Plains words**
before the dev/test split, 45 in the test set — and it is dominated by Meet Cree.
The FST scores *higher* there (0.932 F1, 0.846 exact) than on the lineage rows
(0.859–0.867 F1), but on 39 analysed words the interval is wide (0.876–0.980).
The dependence was not removed by the extension; it was measured.
