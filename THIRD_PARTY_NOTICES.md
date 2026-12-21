# Third-Party Notices

DMIT incorporates and derives compiled lexical frequency data and software dependencies from the following open-source projects:

## Dictionaries & Linguistic Data

- **rime-ice (雾凇拼音)**: https://github.com/iDvel/rime-ice
  - License: GPL-3.0 (used as source frequency wordlists when forging `data/dmit_lexicon.bin` via `scripts/forge_data_and_train.py`).
- **google-10000-english**: https://github.com/first20hours/google-10000-english
  - License: MIT (used for English frequency ranking when forging `data/dmit_lexicon.bin`).

## Rust Dependencies

- **windows / windows-core**: MIT OR Apache-2.0 (Microsoft Corporation)
- **bytemuck**: Zlib OR Apache-2.0 OR MIT

## Installer Packaging

- **Inno Setup 6**: Modified BSD-like License (Jordan Russell & Martijn Laan)
