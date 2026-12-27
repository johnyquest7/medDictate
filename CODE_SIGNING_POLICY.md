# Code Signing Policy

Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

## Scope & Current Status

- **Signed artifact:** The Windows setup installer (`MedDictate-Setup-Windows.exe`) published on [GitHub Releases](https://github.com/johnyquest7/medDictate/releases) and linked from the [MedDictate download page](https://johnyquest7.github.io/medDictate/).
- **Build provenance:** All release installers are built exclusively from tagged commits on `main` using the public GitHub Actions workflow (`.github/workflows/build-installers.yml`) on GitHub-hosted runners and attested with SLSA build provenance (`actions/attest-build-provenance`). No locally built developer artifacts are submitted for signing.
- **Status:** MedDictate has applied to SignPath Foundation for OSS code signing. Signed Windows installers will begin with the first release published after SignPath Foundation activates the production certificate; until then, verify every download using `SHA256SUMS.txt` and `gh attestation verify`.

## Team Roles & Security Practices

MedDictate is maintained as an open-source project by `@johnyquest7`:

- **Committers (Authors):** `@johnyquest7` — repository owner with write access to `main`.
- **Reviewers:** `@johnyquest7` — reviews all external pull requests before merging, with particular scrutiny on build scripts and CI workflows.
- **Approvers:** `@johnyquest7` — manually reviews and approves every SignPath signing request after verifying it originates from the expected tagged commit and GitHub Actions workflow run.
- **Authentication:** Multi-factor authentication (MFA) is required on both GitHub and SignPath accounts.

## Privacy Policy

This program will not transfer any information to other networked systems unless specifically requested by the user or the person installing or operating it.

- **During installation only:** When the user runs the installer (`install.ps1` / `install.command`), it downloads Python 3.12 via `uv` (`astral.sh`), Python packages from PyPI and `download.pytorch.org`, and verified Google MedASR model assets (`models-v1`) from GitHub Releases (with fallback to the public Hugging Face mirror `Johnyquest7/medasr-meddictate`).
- **During runtime:** MedDictate collects **no telemetry, analytics, crash reports, or usage metrics**. All audio capture and speech transcription run locally on the user's computer (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).

## Reporting Issues

To report suspected tampering, security issues, or false-positive antivirus detections on official release artifacts, please open an issue at <https://github.com/johnyquest7/medDictate/issues>.
