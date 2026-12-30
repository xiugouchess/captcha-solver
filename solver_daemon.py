import ast
import base64
import importlib.util
import json
import logging
import os
import pathlib
import secrets
import sys
import threading
import time
import traceback
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = os.environ.get("AUTO_MANAGER_CAPTCHA_SOLVER_HOST", "127.0.0.1")
PORT = int(os.environ.get("AUTO_MANAGER_CAPTCHA_SOLVER_PORT", "8765"))
PROVIDER = "vision_ai_recaptcha_solver"
CONFIDENCE_THRESHOLD = float(os.environ.get("AUTO_MANAGER_RECAPTCHA_GRID_CONFIDENCE", "0.7"))
DYNAMIC_CONFIDENCE_THRESHOLD = float(os.environ.get("AUTO_MANAGER_RECAPTCHA_GRID_DYNAMIC_CONFIDENCE", "0.5"))
MIN_CONFIDENCE_THRESHOLD = float(os.environ.get("AUTO_MANAGER_RECAPTCHA_GRID_MIN_CONFIDENCE", "0.2"))
FOURTH_CELL_THRESHOLD = float(os.environ.get("AUTO_MANAGER_RECAPTCHA_GRID_FOURTH_CELL_CONFIDENCE", "0.7"))
DETECTION_CONFIDENCE_THRESHOLD = float(os.environ.get("AUTO_MANAGER_RECAPTCHA_GRID_DETECTION_CONFIDENCE", "0.6"))
REQUIRE_GPU = os.environ.get("AUTO_MANAGER_CAPTCHA_REQUIRE_GPU", "1").strip().lower() not in ("0", "false", "no", "off")
API_KEY = os.environ["AUTO_MANAGER_CAPTCHA_API_KEY"].strip()
if not API_KEY:
    raise SystemExit("AUTO_MANAGER_CAPTCHA_API_KEY is required")

logging.basicConfig(
    level=getattr(logging, os.environ.get("AUTO_MANAGER_CAPTCHA_LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="[%(levelname)s] %(name)s: %(message)s",
)
LOG_LINES = []
LOG_LOCK = threading.Lock()


class MemoryLogHandler(logging.Handler):
    def emit(self, record):
        try:
            line = self.format(record)
        except Exception:
            line = record.getMessage()
        with LOG_LOCK:
            LOG_LINES.append(line)
            if len(LOG_LINES) > 400:
                del LOG_LINES[: len(LOG_LINES) - 400]


memory_log_handler = MemoryLogHandler()
memory_log_handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
logging.getLogger().addHandler(memory_log_handler)
logging.getLogger().setLevel(getattr(logging, os.environ.get("AUTO_MANAGER_CAPTCHA_LOG_LEVEL", "INFO").upper(), logging.INFO))

state_lock = threading.Lock()
work_lock = threading.Lock()
# Single worker: CPU inference already saturates all cores, so a second
# concurrent request only makes both slower. Requests queue here instead.
QUEUE_LIMIT = int(os.environ.get("AUTO_MANAGER_CAPTCHA_QUEUE_LIMIT", "8"))
QUEUE_WAIT_TIMEOUT = int(os.environ.get("AUTO_MANAGER_CAPTCHA_QUEUE_WAIT_SECONDS", "120"))
queue_lock = threading.Lock()
queue_pending = 0
queue_stats = {"accepted": 0, "rejected": 0, "maxPending": 0, "maxQueueWaitMs": 0}
state = {
    "status": "starting",
    "provider": PROVIDER,
    "device": "unknown",
    "processId": os.getpid(),
    "processIds": [os.getpid()],
    "workerCount": 1,
    "modelReady": False,
    "capabilities": [],
    "onnxRuntimeProviders": [],
    "modelDevices": {},
    "inferenceStats": {},
    "gpuProof": {},
    "lastError": "",
}
detector = None
grid_cells_for_bbox = None


def set_state(**updates):
    with state_lock:
        state.update(updates)


def health_payload():
    with state_lock:
        return dict(state)


def log_tail():
    with LOG_LOCK:
        return "\n".join(LOG_LINES[-120:])


def json_response(handler, status_code, payload):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status_code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def read_json(handler):
    length = int(handler.headers.get("Content-Length") or "0")
    if length <= 0:
        return {}
    if length > 16 * 1024 * 1024:
        raise ValueError("request body too large")
    return json.loads(handler.rfile.read(length).decode("utf-8"))


def strip_data_url(value):
    value = str(value or "").strip()
    if "," in value and value[:64].lower().startswith("data:"):
        value = value.split(",", 1)[1]
    return value


def decode_image(value):
    raw = base64.b64decode(strip_data_url(value), validate=False)
    import cv2
    import numpy as np
    array = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("imageBase64 is not a decodable image")
    return image


def onnxruntime_providers():
    try:
        import onnxruntime as ort
        try:
            preload = getattr(ort, "preload_dlls", None)
            if preload is not None:
                preload()
        except Exception:
            traceback.print_exc()
        return list(ort.get_available_providers())
    except Exception:
        traceback.print_exc()
        return []


def cuda_memory_snapshot(torch):
    if not torch.cuda.is_available():
        return {}
    try:
        return {
            "allocatedMb": round(torch.cuda.memory_allocated(0) / 1024 / 1024, 2),
            "reservedMb": round(torch.cuda.memory_reserved(0) / 1024 / 1024, 2),
            "maxAllocatedMb": round(torch.cuda.max_memory_allocated(0) / 1024 / 1024, 2),
            "maxReservedMb": round(torch.cuda.max_memory_reserved(0) / 1024 / 1024, 2),
        }
    except Exception:
        return {}


def model_backend_summary(model):
    summary = {"class": type(model).__name__}
    try:
        model_path = str(getattr(model, "ckpt_path", "") or getattr(model, "model_name", "") or "")
        if model_path:
            summary["path"] = model_path
    except Exception:
        pass
    auto_session = getattr(model, "_auto_manager_ort_session", None)
    if auto_session is not None:
        try:
            summary["autoManagerOrtProviders"] = list(auto_session.get_providers())
            summary["onnxProviders"] = list(auto_session.get_providers())
        except Exception:
            pass
        summary["autoManagerOrt"] = True
        summary["device"] = str(getattr(model, "_auto_manager_device", "cuda:0"))
        input_size = getattr(model, "_auto_manager_input_size", None)
        if input_size:
            summary["inputSize"] = list(input_size)
    inner = getattr(model, "model", None)
    if inner is not None:
        summary["innerClass"] = type(inner).__name__
        try:
            summary["innerDevice"] = str(getattr(inner, "device", ""))
        except Exception:
            pass
        try:
            parameters = getattr(inner, "parameters", None)
            if parameters is not None:
                summary["paramDevice"] = str(next(parameters()).device)
        except Exception:
            pass
    predictor = getattr(model, "predictor", None)
    if predictor is not None:
        summary["predictorClass"] = type(predictor).__name__
        backend = getattr(predictor, "model", None)
        if backend is not None:
            summary["backendClass"] = type(backend).__name__
            for attr in ("device", "fp16", "nhwc", "pt", "jit", "onnx", "engine", "dynamic"):
                try:
                    value = getattr(backend, attr, None)
                    if value is not None:
                        summary[attr] = str(value)
                except Exception:
                    pass
            session = getattr(backend, "session", None)
            if session is not None:
                try:
                    summary["onnxProviders"] = list(session.get_providers())
                except Exception:
                    pass
    return summary


def detector_device_summary(detector):
    if detector is None:
        return {}
    return {
        "classification": model_backend_summary(getattr(detector, "_classification_model", None)),
        "detection": model_backend_summary(getattr(detector, "_detection_model", None)),
    }


def summary_uses_cuda(summary):
    if not isinstance(summary, dict):
        return False
    providers = summary.get("onnxProviders")
    if isinstance(providers, list) and "CUDAExecutionProvider" in providers:
        return True
    for key in ("innerDevice", "paramDevice", "device"):
        value = str(summary.get(key) or "").lower()
        if value.startswith("cuda"):
            return True
    return False


def detector_gpu_proof(detector):
    summary = detector_device_summary(detector)
    classification = summary.get("classification") or {}
    detection = summary.get("detection") or {}
    return {
        "classificationUsesCuda": summary_uses_cuda(classification),
        "detectionUsesCuda": summary_uses_cuda(detection),
        "classificationOnnxProviders": classification.get("onnxProviders") or [],
        "detectionOnnxProviders": detection.get("onnxProviders") or [],
        "classificationDevice": classification.get("device") or classification.get("innerDevice") or classification.get("paramDevice") or "",
        "detectionDevice": detection.get("device") or detection.get("innerDevice") or detection.get("paramDevice") or "",
    }


def assert_detector_cuda_ready(detector):
    proof = detector_gpu_proof(detector)
    set_state(gpuProof=proof, modelDevices=detector_device_summary(detector))
    if not proof.get("classificationUsesCuda"):
        raise RuntimeError("classification model is not using CUDA: " + json.dumps(proof, ensure_ascii=False))
    if not proof.get("detectionUsesCuda"):
        raise RuntimeError("detection model is not using CUDA: " + json.dumps(proof, ensure_ascii=False))


def record_inference_stat(name, duration_ms, before, after):
    with state_lock:
        stats = dict(state.get("inferenceStats") or {})
        item = dict(stats.get(name) or {})
        count = int(item.get("count") or 0) + 1
        item["count"] = count
        item["lastDurationMs"] = duration_ms
        item["maxDurationMs"] = max(int(item.get("maxDurationMs") or 0), duration_ms)
        item["lastCudaBefore"] = before
        item["lastCudaAfter"] = after
        stats[name] = item
        state["inferenceStats"] = stats


def patch_yolo_predict(model, name, torch, force_half=False, force_cuda=False):
    if model is None or getattr(model, "_auto_manager_predict_patched", False):
        return
    original_predict = model.predict

    def patched_predict(*args, **kwargs):
        if force_cuda:
            kwargs.setdefault("device", 0)
            if force_half:
                kwargs.setdefault("half", True)
        before = cuda_memory_snapshot(torch)
        started = time.time()
        result = original_predict(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        duration_ms = int((time.time() - started) * 1000)
        after = cuda_memory_snapshot(torch)
        record_inference_stat(name, duration_ms, before, after)
        logging.getLogger("auto_manager.inference").info(
            "%s predict duration=%dms force_cuda=%s force_half=%s before=%s after=%s backend=%s",
            name,
            duration_ms,
            force_cuda,
            force_half,
            before,
            after,
            model_backend_summary(model),
        )
        return result

    model.predict = patched_predict
    model._auto_manager_predict_patched = True


def load_detector_class():
    package_name = "vision_ai_recaptcha_solver"
    spec = importlib.util.find_spec(package_name)
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("vision-ai-recaptcha-solver package is unavailable")
    package = types.ModuleType(package_name)
    package.__path__ = list(spec.submodule_search_locations)
    package.__package__ = package_name
    package.__spec__ = spec
    sys.modules[package_name] = package
    from vision_ai_recaptcha_solver.detector.yolo_detector import YOLODetector
    from vision_ai_recaptcha_solver.detector.grid_utils import calculate_4x4_cells
    return YOLODetector, calculate_4x4_cells


def patch_detector_skip_classification_model(YOLODetector):
    """Stop YOLODetector from building its own classification session.

    install_direct_ort_classifier replaces every classification method with a
    direct ORT session, so the one ultralytics builds in __init__ is never used
    again -- it just holds ~170MB. Only _class_names is still needed, and the
    ONNX metadata carries it.
    """
    if getattr(YOLODetector, "_auto_manager_stub_classifier_patched", False):
        return
    import onnxruntime as ort

    module = sys.modules["vision_ai_recaptcha_solver.detector.yolo_detector"]
    real_yolo = module.YOLO

    def class_names_from_onnx(model_path):
        probe = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        names = ast.literal_eval(probe.get_modelmeta().custom_metadata_map["names"])
        return {int(key): str(value) for key, value in names.items()}

    original_init = YOLODetector.__init__

    def patched_init(self, *args, **kwargs):
        class stub_classification_model:
            names = class_names_from_onnx(YOLODetector.get_model_path())

        def stub_aware_yolo(path, task=None, verbose=False):
            if task == "classify":
                return stub_classification_model()
            return real_yolo(path, task=task, verbose=verbose)

        module.YOLO = stub_aware_yolo
        try:
            original_init(self, *args, **kwargs)
        finally:
            module.YOLO = real_yolo

    YOLODetector.__init__ = patched_init
    YOLODetector._auto_manager_stub_classifier_patched = True


def patch_detector_warmup(YOLODetector):
    from concurrent.futures import Future

    if getattr(YOLODetector, "_auto_manager_deferred_warmup_patched", False):
        return

    def deferred_start_warmup_background(self):
        future = Future()
        future.set_result(None)
        self._warmup_future = None
        return future

    def gpu_warmup_models(self):
        if self._warmup_complete:
            return
        import cv2
        import numpy as np

        warmup_path = self.get_warmup_image_path()
        if warmup_path.exists():
            warmup_image = cv2.imread(str(warmup_path))
            if warmup_image is None:
                warmup_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            else:
                warmup_image = warmup_image.astype(np.uint8)
        else:
            warmup_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

        with self._suppress_third_party_logs():
            self.get_target_confidences_batch([warmup_image], 0)
            self._detection_model.predict(warmup_image, verbose=False)

        with self._warmup_lock:
            self._warmup_complete = True
            self._cleanup_executor()

    YOLODetector.start_warmup_background = deferred_start_warmup_background
    YOLODetector._warmup_models = gpu_warmup_models
    YOLODetector._auto_manager_deferred_warmup_patched = True


def classification_input_size(session):
    try:
        shape = list(session.get_inputs()[0].shape)
    except Exception:
        return [640, 640]
    if len(shape) >= 4:
        if shape[1] == 3:
            height, width = shape[2], shape[3]
        elif shape[3] == 3:
            height, width = shape[1], shape[2]
        else:
            height, width = shape[2], shape[3]
        if isinstance(height, int) and isinstance(width, int) and height > 0 and width > 0:
            return [height, width]
    return [640, 640]


def install_direct_ort_classifier(torch, detector, device):
    classification_model = getattr(detector, "_classification_model", None)
    if classification_model is None:
        raise RuntimeError("classification model is not available")
    model_path = pathlib.Path(getattr(detector, "model_path", "") or "")
    if not model_path.is_file():
        model_path = pathlib.Path(str(getattr(classification_model, "ckpt_path", "") or getattr(classification_model, "model_name", "") or ""))
    if not model_path.is_file():
        raise RuntimeError("classification ONNX model path is not available")
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image
    from ultralytics.data.augment import classify_transforms

    if device == "cuda":
        providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
        session_options = None
    else:
        providers = ["CPUExecutionProvider"]
        # CPU arena keeps every batch-9 allocation resident: 3.0GB peak vs 0.5GB with it off,
        # for +2.7% latency. This box has 3.7GB total.
        session_options = ort.SessionOptions()
        session_options.enable_cpu_mem_arena = False
    session = ort.InferenceSession(str(model_path), sess_options=session_options, providers=providers)
    actual_providers = list(session.get_providers())
    if device == "cuda" and "CUDAExecutionProvider" not in actual_providers:
        raise RuntimeError("classification ONNX session did not attach CUDAExecutionProvider: " + json.dumps(actual_providers))
    input_name = session.get_inputs()[0].name
    input_size = classification_input_size(session)
    transforms = classify_transforms(input_size)
    class_names = getattr(detector, "_class_names", {}) or {}

    def preprocess(images):
        tensors = []
        for image in images:
            if image is None:
                raise ValueError("classification image is empty")
            if len(image.shape) == 2:
                rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            tensors.append(transforms(Image.fromarray(rgb)).numpy())
        return np.stack(tensors, axis=0).astype(np.float32, copy=False)

    def infer(images):
        if not images:
            return np.empty((0, len(class_names)), dtype=np.float32)
        before = cuda_memory_snapshot(torch)
        started = time.time()
        batch = preprocess(images)
        output = session.run(None, {input_name: batch})[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        duration_ms = int((time.time() - started) * 1000)
        after = cuda_memory_snapshot(torch)
        record_inference_stat("classification", duration_ms, before, after)
        logging.getLogger("auto_manager.inference").info(
            "classification direct ORT duration=%dms batch=%d input_size=%s providers=%s before=%s after=%s",
            duration_ms,
            len(images),
            input_size,
            actual_providers,
            before,
            after,
        )
        return output

    def get_target_confidences_batch(self, images, target_class):
        output = infer(list(images or []))
        if output.shape[0] == 0:
            return []
        return [float(row[int(target_class)]) for row in output]

    def get_target_confidence(self, image, target_class):
        values = get_target_confidences_batch(self, [image], target_class)
        return values[0] if values else 0.0

    def classify_image(self, image):
        output = infer([image])
        if output.shape[0] == 0:
            return -1, 0.0, "unknown"
        row = output[0]
        class_id = int(np.argmax(row))
        confidence = float(row[class_id])
        return class_id, confidence, class_names.get(class_id, "unknown")

    detector.get_target_confidences_batch = types.MethodType(get_target_confidences_batch, detector)
    detector.get_target_confidence = types.MethodType(get_target_confidence, detector)
    detector.classify_image = types.MethodType(classify_image, detector)
    classification_model._auto_manager_ort_session = session
    classification_model._auto_manager_ort_input_name = input_name
    classification_model._auto_manager_input_size = input_size
    classification_model._auto_manager_direct_classifier = True
    classification_model._auto_manager_device = "cuda:0" if device == "cuda" else "cpu"
    set_state(modelDevices=detector_device_summary(detector), gpuProof=detector_gpu_proof(detector))


def configure_detector_gpu(torch, detector, device):
    providers = onnxruntime_providers()
    set_state(onnxRuntimeProviders=providers)
    if device != "cuda":
        install_direct_ort_classifier(torch, detector, device)
        set_state(modelDevices=detector_device_summary(detector))
        return
    if "CUDAExecutionProvider" not in providers:
        raise RuntimeError("ONNX Runtime CUDAExecutionProvider unavailable; classification model would run on CPU")
    detection_model = getattr(detector, "_detection_model", None)
    install_direct_ort_classifier(torch, detector, device)
    if detection_model is not None and hasattr(detection_model, "predictor"):
        try:
            detection_model.predictor = None
        except Exception:
            traceback.print_exc()
    try:
        if detection_model is not None and hasattr(detection_model, "to"):
            detection_model.to("cuda")
    except Exception:
        traceback.print_exc()
    patch_yolo_predict(
        detection_model,
        "detection",
        torch,
        force_half=os.environ.get("AUTO_MANAGER_RECAPTCHA_TORCH_HALF", "1").strip().lower() not in ("0", "false", "no", "off"),
        force_cuda=True,
    )
    set_state(modelDevices=detector_device_summary(detector))


def assert_cuda_usable(torch):
    if not torch.cuda.is_available():
        if REQUIRE_GPU:
            raise RuntimeError("CUDA GPU is required but torch.cuda.is_available() is false")
        return False
    try:
        tensor = torch.rand(1, device="cuda")
        torch.cuda.synchronize()
        del tensor
        return True
    except Exception as exc:
        if REQUIRE_GPU:
            raise RuntimeError(f"CUDA GPU is required but torch CUDA probe failed: {exc}") from exc
        return False


def init_solver():
    global detector, grid_cells_for_bbox
    try:
        set_state(status="starting", lastError="")
        import torch
        providers = onnxruntime_providers()
        YOLODetector, grid_cells_for_bbox = load_detector_class()
        patch_detector_warmup(YOLODetector)
        cuda_usable = assert_cuda_usable(torch)
        device = "cuda" if cuda_usable else "cpu"
        if device != "cuda":
            patch_detector_skip_classification_model(YOLODetector)
        set_state(device=device, status="warming", onnxRuntimeProviders=providers)
        detector = YOLODetector(
            verbose=False,
            logger=logging.getLogger("auto_manager.detector"),
            conf_threshold=CONFIDENCE_THRESHOLD,
            fourth_cell_threshold=FOURTH_CELL_THRESHOLD,
            detection_conf_threshold=DETECTION_CONFIDENCE_THRESHOLD,
        )
        configure_detector_gpu(torch, detector, device)
        if hasattr(detector, "ensure_warmup_complete"):
            detector.ensure_warmup_complete(timeout=None)
        if device == "cuda":
            assert_detector_cuda_ready(detector)
        set_state(
            status="ready",
            modelDevices=detector_device_summary(detector),
            gpuProof=detector_gpu_proof(detector) if device == "cuda" else {},
            modelReady=True,
            capabilities=["captcha_solver", "recaptcha_v2_grid"],
            lastError="",
        )
    except Exception as exc:
        traceback.print_exc()
        set_state(status="failed", modelReady=False, lastError=str(exc))


def require_ready():
    payload = health_payload()
    if payload.get("status") != "ready" or not payload.get("modelReady"):
        raise RuntimeError("solver is not ready: " + json.dumps(payload, ensure_ascii=False))


class QueueFull(Exception):
    pass


class QueueTimeout(Exception):
    pass


class inference_slot:
    """Admit one request at a time, with a bounded queue and visible wait time."""

    def __enter__(self):
        global queue_pending
        with queue_lock:
            if queue_pending >= QUEUE_LIMIT:
                queue_stats["rejected"] += 1
                raise QueueFull("solver queue is full: %d pending" % queue_pending)
            queue_pending += 1
            queue_stats["accepted"] += 1
            queue_stats["maxPending"] = max(queue_stats["maxPending"], queue_pending)
        waiting_since = time.time()
        if not work_lock.acquire(timeout=QUEUE_WAIT_TIMEOUT):
            with queue_lock:
                queue_pending -= 1
            raise QueueTimeout("waited %ds for the solver worker" % QUEUE_WAIT_TIMEOUT)
        self.queue_wait_ms = int((time.time() - waiting_since) * 1000)
        with queue_lock:
            queue_stats["maxQueueWaitMs"] = max(queue_stats["maxQueueWaitMs"], self.queue_wait_ms)
        return self

    def __exit__(self, *_exc):
        global queue_pending
        work_lock.release()
        with queue_lock:
            queue_pending -= 1
        return False


def queue_snapshot(queue_wait_ms=None):
    with queue_lock:
        snapshot = dict(queue_stats)
        snapshot["pending"] = queue_pending
    snapshot["limit"] = QUEUE_LIMIT
    if queue_wait_ms is not None:
        snapshot["queueWaitMs"] = queue_wait_ms
    return snapshot


def inference_stats_with_queue(queue_wait_ms=None):
    stats = dict(health_payload().get("inferenceStats") or {})
    stats["queue"] = queue_snapshot(queue_wait_ms)
    return stats


def normalized_confidences(confidences):
    items = []
    for index, item in enumerate(confidences, start=1):
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            cell = int(item[0])
            value = float(item[1] or 0.0)
        else:
            cell = index
            value = float(item or 0.0)
        items.append((cell, value))
    return items


def average_confidence(items, cells):
    selected = set(cells)
    values = [value for cell, value in items if cell in selected]
    return sum(values) / len(values) if values else 0.0


def cell_confidence_payload(confidences):
    return [
        {"cell": int(cell), "confidence": float(value)}
        for cell, value in normalized_confidences(confidences)
    ]


def confidence_cells(confidences, threshold, candidate_cells=None):
    items = normalized_confidences(confidences)
    candidates = {int(item) for item in (candidate_cells or [])}
    cells = []
    total_conf = 0.0
    for cell, value in items:
        if candidates and cell not in candidates:
            continue
        if value >= threshold:
            cells.append(cell)
            total_conf += value
    confidence = total_conf / len(cells) if cells else 0.0
    return sorted(set(cells)), confidence


def ranked_initial_cells(confidences):
    ranked = sorted(normalized_confidences(confidences), key=lambda item: item[1], reverse=True)
    if len(ranked) < 3:
        raise ValueError("not enough grid cells to rank")
    for index, (cell, value) in enumerate(ranked[:3], start=1):
        if value < MIN_CONFIDENCE_THRESHOLD:
            raise ValueError(
                f"low confidence: cell {cell} rank {index} confidence {value:.2f} below minimum {MIN_CONFIDENCE_THRESHOLD:.2f}"
            )
    cells = [cell for cell, _ in ranked[:3]]
    if len(ranked) >= 4 and ranked[3][1] >= FOURTH_CELL_THRESHOLD:
        cells.append(ranked[3][0])
    return sorted(set(cells)), average_confidence(ranked, cells)


def candidate_cells(payload, max_cell):
    result = []
    seen = set()
    for item in payload.get("candidateCells") or []:
        try:
            cell = int(item)
        except Exception:
            continue
        if cell <= 0 or cell > max_cell or cell in seen:
            continue
        seen.add(cell)
        result.append(cell)
    return result


def reloadable_recognition_error(exc):
    message = str(exc or "").lower()
    return (
        "prompt target is not supported" in message
        or "no class match found" in message
        or "low confidence" in message
        or "below minimum" in message
    )


def detect_grid_with_metadata(image, target_class, grid_size):
    if grid_cells_for_bbox is None:
        raise RuntimeError("4x4 grid mapper is unavailable")
    model = getattr(detector, "_detection_model", None)
    if model is None:
        raise RuntimeError("detection model is unavailable")
    threshold = float(getattr(detector, "detection_conf_threshold", DETECTION_CONFIDENCE_THRESHOLD))
    results = model.predict(image, conf=min(0.1, threshold), verbose=False)
    detections = []
    cell_scores = {}
    if results and len(results) > 0:
        boxes = results[0].boxes
        if boxes is not None:
            for index, class_value in enumerate(boxes.cls):
                class_id = int(class_value.item())
                if class_id != int(target_class):
                    continue
                xyxy = boxes.xyxy[index].cpu().numpy()
                bbox = tuple(int(value) for value in xyxy[:4])
                confidence = float(boxes.conf[index].item())
                cells = sorted({int(cell) for cell in grid_cells_for_bbox(bbox, grid_size)})
                selected = confidence >= threshold
                detections.append({
                    "classId": class_id,
                    "confidence": confidence,
                    "selected": selected,
                    "x1": bbox[0],
                    "y1": bbox[1],
                    "x2": bbox[2],
                    "y2": bbox[3],
                    "cells": cells,
                })
                if selected:
                    for cell in cells:
                        cell_scores[cell] = max(float(cell_scores.get(cell, 0.0)), confidence)
    confidences = sorted(cell_scores.items())
    cells = [cell for cell, _ in confidences]
    return cells, average_confidence(confidences, cells), cell_confidence_payload(confidences), detections, threshold


def recognize_grid(payload):
    require_ready()
    prompt = str(payload.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")
    rows = int(payload.get("rows") or 3)
    cols = int(payload.get("cols") or 3)
    if (rows, cols) not in ((3, 3), (4, 4)):
        raise ValueError("rows/cols must describe a 3x3 or 4x4 grid")
    image = decode_image(payload.get("imageBase64"))
    started = time.time()
    cell_confidences = []
    detections = []
    with inference_slot() as slot:
        try:
            if rows == 4:
                target = detector.get_coco_target_class(prompt)
                if target is None:
                    raise ValueError("prompt target is not supported")
                grid_size = int(min(image.shape[0], image.shape[1]))
                cells, confidence, cell_confidences, detections, detection_threshold = detect_grid_with_metadata(image, target, grid_size)
                if not cells:
                    return {
                        "status": "reloadable_error",
                        "prompt": prompt,
                        "cells": [],
                        "confidence": 0.0,
                        "cellConfidences": cell_confidences,
                        "detections": detections,
                        "error": f"no target detection above confidence threshold {detection_threshold:.2f}",
                        "durationMs": int((time.time() - started) * 1000),
                        "imageSource": str(payload.get("imageSource") or ""),
                        "imageWidth": int(payload.get("imageWidth") or 0),
                        "imageHeight": int(payload.get("imageHeight") or 0),
                        "device": health_payload().get("device", ""),
                        "gpuProof": health_payload().get("gpuProof", {}),
                        "inferenceStats": inference_stats_with_queue(slot.queue_wait_ms),
                    }
            else:
                target = detector.get_target_class(prompt)
                if target is None:
                    raise ValueError("prompt target is not supported")
                confidences = detector.classify_tiles_with_confidence(image, 3, target)
                cell_confidences = cell_confidence_payload(confidences)
                candidates = candidate_cells(payload, rows * cols)
                if candidates:
                    cells, confidence = confidence_cells(confidences, DYNAMIC_CONFIDENCE_THRESHOLD, candidates)
                else:
                    cells, confidence = ranked_initial_cells(confidences)
        except Exception as exc:
            if reloadable_recognition_error(exc):
                return {
                    "status": "reloadable_error",
                    "prompt": prompt,
                    "cells": [],
                    "confidence": 0.0,
                    "cellConfidences": cell_confidences,
                    "detections": detections,
                    "error": str(exc),
                    "durationMs": int((time.time() - started) * 1000),
                    "imageSource": str(payload.get("imageSource") or ""),
                    "imageWidth": int(payload.get("imageWidth") or 0),
                    "imageHeight": int(payload.get("imageHeight") or 0),
                    "device": health_payload().get("device", ""),
                    "gpuProof": health_payload().get("gpuProof", {}),
                    "inferenceStats": inference_stats_with_queue(slot.queue_wait_ms),
                }
            raise
    return {
        "status": "recognized",
        "prompt": prompt,
        "cells": cells,
        "confidence": confidence,
        "cellConfidences": cell_confidences,
        "detections": detections,
        "durationMs": int((time.time() - started) * 1000),
        "imageSource": str(payload.get("imageSource") or ""),
        "imageWidth": int(payload.get("imageWidth") or 0),
        "imageHeight": int(payload.get("imageHeight") or 0),
        "device": health_payload().get("device", ""),
        "gpuProof": health_payload().get("gpuProof", {}),
        "inferenceStats": inference_stats_with_queue(slot.queue_wait_ms),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "AutoManagerCaptchaSolver/1"

    def log_message(self, fmt, *args):
        sys.stderr.write("[solver-daemon] " + fmt % args + "\n")

    def authorized(self):
        if secrets.compare_digest(self.headers.get("X-API-Key", ""), API_KEY):
            return True
        json_response(self, 401, {"error": "invalid api key"})
        return False

    def do_GET(self):
        if not self.authorized():
            return
        if self.path.split("?", 1)[0] == "/health":
            json_response(self, 200, health_payload())
            return
        json_response(self, 404, {"error": "not found"})

    def do_POST(self):
        if not self.authorized():
            return
        try:
            path = self.path.split("?", 1)[0]
            payload = read_json(self)
            if path == "/recognize-grid":
                json_response(self, 200, recognize_grid(payload))
                return
            json_response(self, 404, {"error": "not found"})
        except QueueFull as exc:
            json_response(self, 429, {"error": str(exc)})
        except QueueTimeout as exc:
            json_response(self, 503, {"error": str(exc)})
        except Exception as exc:
            traceback_text = traceback.format_exc()
            print(traceback_text, flush=True)
            json_response(self, 500, {"error": str(exc), "traceback": traceback_text[-4000:], "logTail": log_tail()[-8000:]})


if __name__ == "__main__":
    threading.Thread(target=init_solver, daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[solver-daemon] listening on {HOST}:{PORT}", flush=True)
    server.serve_forever()
