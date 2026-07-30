# Local training panel

Author: Carter Schonwald

This is a dependency-free localhost view of the trainer's live wall-clock
metrics. It exists to keep loss, validation loss, update latency, and throughput
visible while an experiment is running. It is not a hosted application and has
no authentication, database, or cloud deployment surface.

The trainer appends newline-delimited metric records to `tmp/*.metrics.log`.
`server.py` selects the newest such file unless `--metrics` names one
explicitly. The browser polls only the new suffix and renders it from
`index.html`, `app.js`, and `styles.css`.

Run from the repository root:

```powershell
uv run tools/training-panel/server.py
```

Then open `http://127.0.0.1:8787`.

To select a particular run or port:

```powershell
uv run tools/training-panel/server.py --metrics tmp/training.metrics.log --port 8788
```

The server binds only to `127.0.0.1`. Metric JSON is a machine transport between
the trainer and panel; this README is the human-facing description.
