# GiellaLT Plains Cree transducers

Two files are kept, both from the `analyser-crk` development build
`0.1.1-dev.20261119T211436Z+build.71` (2026-11-19):

| file | role |
| --- | --- |
| `analyser-gt-desc.hfstol` | morphological analysis, descriptive norm |
| `generator-gt-desc.borders.hfstol` | generation with surface morpheme boundaries (`<`, `>`) |

Provenance: <https://github.com/giellalt/lang-crk/releases/tag/analyser-crk%2Fdev-latest>
(`analyser-crk_0.1.1-dev.20261119T211436Z+build.71_noarch-all.pkt.tar.zst`).

The 2021 release
<https://github.com/giellalt/lang-crk/releases/tag/fst-v2021.7.8> was also
inspected (`crk-strict-analyzer.hfstol`, `crk-relaxed-analyzer.hfstol`); it covers
less of this corpus, so it is not used by the experiments. Load with the `hfst`
Python package:

```python
import hfst
analyser = hfst.HfstInputStream("analyser-gt-desc.hfstol").read()
analyser.lookup("maskwak")
```

Licence: GiellaLT language resources are distributed under the LGPL-3.0-or-later
unless stated otherwise; see the upstream repository for the current terms.
