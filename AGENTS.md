# AGENTS.md

## Cursor Cloud specific instructions

### Project overview

Single-process Python desktop app for organising audiobook/e-book libraries.
CLI entry point: `python pipeline.py <scan|convert|undo|gui>`.
See `README.md` for full docs.

### Prerequisites already in the VM snapshot

- Python 3.12, FFmpeg, libmagic (system-level; do not reinstall)
- All pip packages from `requirements.txt` plus dev tools (`pytest`, `mypy`, `black`, `openai`)
- `PySimpleGUI` installed from the private index (`--extra-index-url https://PySimpleGUI.net/install`)
- On Linux, `python-magic` replaces `python-magic-bin` (the latter only works on Windows)
- `openlibrary-to-sqlite` is not on PyPI; this is optional and only needed for mirror conversion

### Config setup (needed once per fresh workspace)

1. `cp settings.yaml.example settings.yaml`
2. Set `offline_mode: true` and `openlibrary.use_local_mirror: false` to avoid multi-GB downloads
3. Create library dirs: `mkdir -p _library/audiobooks _library/organized_audiobooks _library/ebooks _library/organized_ebooks`
4. Create `alias_map.json` with `{}` if it does not exist

### Running the app

- **Scan (dry run):** `python pipeline.py scan --dryrun` -- finds audio files, prints count
- **Scan (full):** `python pipeline.py scan` -- scans, groups, enriches, stages to SQLite
- **Convert:** `python pipeline.py convert --dryrun` -- executes staged moves (dryrun for safety)
- **GUI:** `python pipeline.py gui` -- requires X11/display server; will fail headless

### Lint / type-check / test

- `black --check *.py` -- formatting (codebase is not currently black-formatted; expect failures)
- `mypy --ignore-missing-imports *.py` -- type check (many pre-existing type issues)
- `pytest` -- no test files exist in the repo yet

### Known pre-existing bugs fixed during env setup

- `utils.py` line ~296: broken f-string continuation (`f` on its own line) caused SyntaxError
- `staging_db.py`: `CREATE INDEX ... ON files (processed, status)` ran before the migration that adds the `status` column, causing `OperationalError`
