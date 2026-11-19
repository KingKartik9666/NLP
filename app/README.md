# Climate-stance demo (localhost)

Run from `k:\NLP` (CPU by default, so it does not compete with GPU training):

    k:\NLP\.venv\Scripts\python.exe -X utf8 app/server.py --run-dir runs/<run_id>

Then open http://127.0.0.1:8000. Options: `--port 8000`, `--host 127.0.0.1`, `--device cpu|cuda|auto`.

Choosing a run dir: any `runs/<run_id>/` that holds a saved checkpoint (`config.json`, `model.safetensors`,
tokenizer files, `train_config.yaml`). If `ml_pipeline/final_test.json` exists, `--run-dir` defaults to
its `winner.run_dir`; otherwise it is required. API: `GET /api/info`, `POST /api/predict` with `{"text": "..."}`.
