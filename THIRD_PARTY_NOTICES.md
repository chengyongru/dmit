# Third-Party Notices

DMIT incorporates and derives compiled lexical frequency data, language model weights, and software dependencies from the following open-source projects and public datasets:

## Dictionaries & Linguistic Data

- **rime-ice (雾凇拼音)**: https://github.com/iDvel/rime-ice
  - License: GPL-3.0 (used as source frequency wordlists when forging `data/dmit_lexicon.bin` via `scripts/forge_data_and_train.py`).
- **google-10000-english**: https://github.com/first20hours/google-10000-english
  - License: MIT (used for English frequency ranking when forging `data/dmit_lexicon.bin`).
- **Public Multi-Domain & Conversational Training Corpora** (processed via `scripts/build_public_corpus_and_benchmark.py` and archived as standalone Release Data Assets):
  - `wangrui6/Zhihu-KOL`, `thu-coai/KdConv`, `YeungNLP/firefly-train-1.1M` (`MusicComment`/`SentimentAnalyze`), `BAAI/COIG-PC-core` (dialogue/QA), `BelleGroup/train_0.5M_CN`, `lansinuote/ChnSentiCorp`, `clue/clue`, `shibing624/alpaca-zh`, `Mxode/Chinese-Instruct`, `pleisto/wikipedia-cn-20230720-filtered`, `tldr-pages/tldr`.

## Rust Dependencies

- **windows / windows-core / windows-numerics**: MIT OR Apache-2.0 (Microsoft Corporation)
- **bytemuck**: Zlib OR Apache-2.0 OR MIT

## Installer Packaging

- **Inno Setup 6**: Modified BSD-like License (Jordan Russell & Martijn Laan)
