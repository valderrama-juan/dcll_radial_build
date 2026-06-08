# AGENTS.md

This repository supports Juan Valderrama's UW–Madison NEEP PhD research on DCLL neutronics/source-term modeling for facility-level tritium accountancy and monitoring.

## Hard constraints

- Do not inspect, print, copy, modify, or infer secrets, credentials, licenses, private keys, tokens, or authentication files.
- Do not use sudo.
- Work only inside this Git repository unless explicitly instructed otherwise.
- Do not point tools at the whole `~/research` tree.
- Do not run large OpenMC production simulations unless explicitly requested.
- Keep source code and lightweight documentation in this repository.
- Put heavy generated outputs, scratch files, and large simulation results under `/local.hd`, not shared CNERG NFS storage.
- Use Docker for OpenMC/DAGMC/PyNE workflows, not host Python.

## Computing context

- Machine: `cnerg-docker-05`.
- Home directory: `/filespace/j/jvalderrama`.
- `~/research` is a symlink to `/groupspace/cnerg/users/jvalderrama`.
- `/groupspace/cnerg` is shared CNERG NFS storage and is relatively full.
- Rootless Docker stores data at `/local.hd/docker/jvalderrama`.
- Main Docker image: `openmc-dagmc:jvalderrama`.
- Correct Python inside the image: `/root/.pyenv/versions/3.11.9/bin/python`.
- Shared OpenMC cross sections: `/groupspace/cnerg/common/data/openmc`, mounted read-only.

## Workflow rules

- Inspect `git status --short` before editing.
- Prefer small, reviewable changes.
- Show diffs after edits.
- Do not commit unless explicitly asked.
- Do not push unless explicitly asked.
- Avoid deleting files unless they are clearly generated artifacts or the user explicitly approves.
- If a command may be expensive, destructive, or long-running, explain it first.

## Scientific context

This repo builds from the DCLL radial-build workflow originally developed by Katie Lygre. Juan is using it as part of the neutronics/source-term side of ETI 2.0 TA3 Project 1 Task 1: Facility Level Monitoring — Digital Twins for Tritium Monitoring in Fusion Power Plants.

Near-term goal: keep this workflow reproducible and clean enough to generate source-term inputs for later dynamic tritium inventory / fuel-cycle modeling.
