# captcha-solver

Standalone CPU/GPU reCAPTCHA grid solver HTTP daemon (`solver_daemon.py`) used by AutoManager.

## Endpoints

- `GET /health` (requires `X-API-Key`)
- `POST /recognize-grid` (requires `X-API-Key`)

## Environment Variables

- `AUTO_MANAGER_CAPTCHA_API_KEY` (required): API key checked via `X-API-Key` header.
- `AUTO_MANAGER_CAPTCHA_SOLVER_HOST` (default `127.0.0.1`)
- `AUTO_MANAGER_CAPTCHA_SOLVER_PORT` (default `8765`)
- `AUTO_MANAGER_CAPTCHA_REQUIRE_GPU` (default `1`; set `0` for CPU mode)
- `AUTO_MANAGER_CAPTCHA_QUEUE_LIMIT` (default `8`)
- `AUTO_MANAGER_CAPTCHA_QUEUE_WAIT_SECONDS` (default `120`)

## Pretrained Weights

Model weights (`yolo12x.pt` and `recaptcha_classification_57k.onnx`) and `SHA256SUMS` are published as `v1.0.0` release assets.
