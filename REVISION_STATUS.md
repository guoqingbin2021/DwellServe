# DwellServe revision status

This package is based on the handoff artifact and the revised flat manuscript in `paper/main.tex`.

## Manuscript changes

- The paper is positioned as a mechanism and replay-level operating-boundary study for process-level worker revocation with a live coordinator and reachable network.
- The main text adds a same-engine baseline ladder with Cold, Separate+R, Mixed, and DwellServe under a common resource contract.
- The stable-load pooled all-cause late-session change is stated as the primary user-level endpoint. Timely recovery, affected lateness, foreground delay, holds, and receiver capacity remain secondary endpoints.
- Guest Return is explicitly marked as replay-validated. The A40 and A10 device experiments validate mixed-step cost, prepared-prefix recovery, and staged handoff, but they do not execute Guest Return end to end.
- The manuscript separates stable loads, near-saturation load, and overload, and states the process-level fault scope.

## Build result

`paper/main.tex` compiles with the ACM class and bibliography in three pdflatex passes. The resulting PDF has 13 pages. The source audit reports no flagged prose spans and a low stylometry density tier.

## Evidence boundary

No new cloud experiment was added in this revision. The handoff artifact does not contain a complete live-controller Guest Return path. The paper therefore makes no hardware-validated Guest Return claim and keeps that limitation in the abstract, results, discussion, threats, and conclusion.
