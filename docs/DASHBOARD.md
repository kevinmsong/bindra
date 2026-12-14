# BINDRA live dashboards

The active final-model publication dashboard is **http://127.0.0.1:8770/**.
It refreshes every five seconds and supports light/dark mode. It shows the
fixed Davis ensembles, new structural case completion, cache progress,
all six generator conditions with three seeds each, training/sampling counts,
errors, new figures and manuscript review status. Queued or missing results
are not fabricated. `/api/status` exposes read-only metadata.

Start with `.venv\Scripts\python.exe -u -m bindra.manuscript.publication_dashboard --port 8770`.
The GPU worker runs separately; refreshing a dashboard does not restart training.
See [final-model execution and optimizations](FINAL_MODEL_STUDIES.md).

The controlled benchmark audit remains at **http://127.0.0.1:8769/**. Its
completed frozen-prediction results remain authoritative. Port 8768 and earlier
optimization dashboards are historical and must not be used to count replacement
case studies or generator fits. Their earlier guide is
[archived](archive/20261023-pre-replacement/DASHBOARD.md).

Only `runs/manuscript/20261023/final-model-studies/` supplies active replacement
case results. `runs/manuscript/active_study.json` identifies this root and the
separate controlled benchmark source. Worker state, computational completion
and journal submission readiness are distinct. Experiments have completed;
the dashboard now tracks the final research-package review without a GPU worker.
