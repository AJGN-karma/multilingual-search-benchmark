<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=230&section=header&text=Multilingual%20Search%20Benchmark&fontSize=34&fontColor=EAFBFF&animation=fadeIn&color=0:10172A,55:155E75,100:0F766E" alt="Animated Multilingual Search Benchmark banner" width="100%" />
  <br />
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=18&duration=2800&pause=900&color=5EEAD4&center=true&vCenter=true&width=780&lines=One+benchmark.+Three+languages.+Three+search+strategies.;Measure+latency%2C+memory%2C+and+preprocessing.;Wikipedia+title+retrieval%2C+with+Unicode+kept+intact." alt="Animated project tagline" />
  <br />
  <strong>Performance evaluation of exact-search data structures for multilingual Wikipedia title retrieval</strong>
  <br /><br />
  <img src="https://img.shields.io/badge/languages-English%20%7C%20Kannada%20%7C%20Tulu-0f766e?style=for-the-badge" alt="English, Kannada, and Tulu" />
  <img src="https://img.shields.io/badge/search-linear%20%7C%20binary%20%7C%20hash-155e75?style=for-the-badge" alt="Linear, binary, and hash search" />
  <img src="https://img.shields.io/badge/Unicode-NFC%20exact%20match-334155?style=for-the-badge" alt="Unicode NFC exact matching" />
</div>

## At a glance

This benchmark compares three exact-search strategies against Wikipedia article-title corpora in **English, Kannada, and Tulu**. It evaluates more than lookup speed: preprocessing cost, retained and peak memory, successful and unsuccessful queries, and repeated-query workloads are measured separately.

| Corpus | Source records | Largest configured benchmark sample |
| --- | ---: | ---: |
| Tulu | 4,536 | 4,536 |
| Kannada | 47,392 | 47,392 |
| English | 19,264,252 | 1,000,000 |

## What is compared?

| Strategy | Lookup structure | Setup measured separately |
| --- | --- | --- |
| Linear search | Scan titles until a match is found | None |
| Binary search | Search titles in sorted order | Sorting |
| Hash search | Membership lookup in a Python set | Index construction |

Titles are matched by **case-sensitive exact equality** after Unicode NFC normalization. The benchmark preserves punctuation, whitespace, underscores, and diacritics; it does not transliterate or silently deduplicate source records. Each configured experiment uses 10 measured trials and 2 warm-ups. Workloads include successful, unsuccessful, and mixed queries, with repeated-query patterns.

## Results at a glance

The checked-in figures are generated from the benchmark analysis scripts. Open the image for a larger view, or browse [`results/figures`](results/figures) for all available plots.

<div align="center">
  <a href="results/figures/latency_scaling_100_query_mixed.png">
    <img src="results/figures/latency_scaling_100_query_mixed.png" alt="Mixed-query latency scaling across corpus sizes" width="88%" />
  </a>
  <br />
  <em>Mixed-query latency across corpus sizes</em>
</div>

| Workload behavior | Memory and setup cost |
| --- | --- |
| ![Workload and repetition comparison](results/figures/workload_and_repetition_comparison.png) | ![Peak memory scaling](results/figures/memory_peak_scaling.png) |

More plots: [retained memory](results/figures/memory_retained_scaling.png) · [preprocessing cost](results/figures/preprocessing_cost_scaling.png)

## Run the tests

```bash
git clone https://github.com/AJGN-karma/multilingual-search-benchmark.git
cd multilingual-search-benchmark
python -m pip install -r requirements.txt
python -m pytest
```

The raw title corpora are not included in the repository. Dataset metadata and experiment settings are in [`data/metadata/manifest.json`](data/metadata/manifest.json) and [`config/experiment.json`](config/experiment.json); the English source corpus is about 1.7 GB, and its configured benchmark sample is capped at one million titles.

## Project map

- [`src/`](src) — search implementations, benchmark workloads, campaign runners, and analysis tools
- [`config/experiment.json`](config/experiment.json) — corpus sizes, workload schedule, trials, and measurement policy
- [`data/metadata/`](data/metadata) — verified source-corpus manifest
- [`results/figures/`](results/figures) and [`results/tables/`](results/tables) — generated visualizations and result tables
- [`tests/`](tests) — search algorithm and workload tests
