
# CV MLOps Starter (MNIST + S3)

This folder contains a minimal, production-shaped pipeline aligned with your architecture.

## Files

- `cv_pipeline_mnist_s3.ipynb` – end-to-end notebook: ingest → train → track → active learn → stage → prod → monitor → retrain
- `serve.py` – FastAPI inference service that loads `model.pt`
- `Dockerfile` – container for the inference service
- `requirements.txt` – Python deps

## S3 Layout

```
s3://$S3_BUCKET/YOUR_PREFIX/
  data/
    v1/mnist_raw_v1.zip
    new_labels/
  models/
    staging/
    production/
  runs/
    metrics/runs.jsonl
    drift/drift.jsonl
  annotation_queue/
```

## Quickstart

1. **Export AWS creds** and choose a bucket/prefix:

```bash
export AWS_REGION=us-east-1
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
export S3_BUCKET=your-bucket
export S3_PREFIX=cv-mnist-demo
export MLFLOW_TRACKING_URI=file:./mlruns   # or your MLflow server
```

2. **Install deps** and open the notebook:

```bash
pip install -r requirements.txt
jupyter lab
# open cv_pipeline_mnist_s3.ipynb and run all
```

3. After training, a model is pushed to `s3://$S3_BUCKET/$S3_PREFIX/models/staging/`  
   Promote to prod via the notebook cell or copy to `production/` after validation.

4. **Serve the model (local demo):** copy the best `model.pt` from MLflow/artifacts next to `serve.py` (or download from S3), then:

```bash
uvicorn serve:app --host 0.0.0.0 --port 8000
```

(Or build the image: `docker build -t mnist-serve . && docker run -p 8000:8000 mnist-serve`)

5. **Active Learning:** uncertain samples are written to `annotation_queue/`.  
   Label them and drop JSON/PNG pairs into `data/new_labels/`, then re-run the "automated retrain" cell.

## Swapping MNIST for your data

- Implement a `torch.utils.data.Dataset` that reads your images + labels from S3.
- Upload them under `data/v2/` and adjust `train_one_run()` to use your dataset.
- Everything else (MLflow, staging/prod promotion, monitoring, retraining) stays the same.
