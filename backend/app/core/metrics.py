"""Dependency-free Prometheus text-format metrics (request counts, latency, predictions by class)."""
import threading
from collections import defaultdict

_lock = threading.Lock()
_req = defaultdict(int)
_lat_sum = defaultdict(float)
_lat_cnt = defaultdict(int)
_pred = defaultdict(int)


def observe_request(path: str, method: str, status: int, seconds: float):
    with _lock:
        k = (path, method, status)
        _req[k] += 1
        _lat_sum[(path, method)] += seconds
        _lat_cnt[(path, method)] += 1


def observe_prediction(label: str):
    with _lock:
        _pred[label] += 1


def render() -> str:
    with _lock:
        lines = ["# TYPE onco_http_requests_total counter"]
        lines += [f'onco_http_requests_total{{path="{p}",method="{m}",status="{s}"}} {v}' for (p, m, s), v in sorted(_req.items())]
        lines.append("# TYPE onco_http_request_seconds summary")
        for (p, m), v in sorted(_lat_sum.items()):
            lines.append(f'onco_http_request_seconds_sum{{path="{p}",method="{m}"}} {v:.6f}')
            lines.append(f'onco_http_request_seconds_count{{path="{p}",method="{m}"}} {_lat_cnt[(p, m)]}')
        lines.append("# TYPE onco_predictions_total counter")
        lines += [f'onco_predictions_total{{predicted_class="{k}"}} {v}' for k, v in sorted(_pred.items())]
    return "\n".join(lines) + "\n"
