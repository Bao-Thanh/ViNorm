"""Apply each normalizer independently, then run the same frozen classifier."""
import gc
import time

import torch

from detector import Detector
from normalize import load_normalizer


def compare(texts, args):
    detector = Detector(args.device)
    results, errors, seconds = {}, {}, {}
    for method in dict.fromkeys(["E0", *args.methods]):
        print(f"\n=== {method} ===", flush=True)
        normalizer = None
        try:
            start = time.perf_counter()
            normalizer = load_normalizer(method, device=args.device)
            outputs = []
            for pos in range(0, len(texts), 128):
                part = texts[pos:pos+128]
                normalized = normalizer.batch(part)
                if len(normalized) != len(part):
                    raise ValueError("Unpaired normalizer output")
                outputs.extend(detector.predict(normalized, args.batch_size))
                print(f"{method} {len(outputs)}/{len(texts)}", flush=True)
            seconds[method] = time.perf_counter() - start
            results[method] = outputs
        except Exception as exc:
            if method == "E0":
                raise
            errors[method] = f"{type(exc).__name__}: {exc}"
            print(method, "FAILED", errors[method])
        finally:
            del normalizer
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()
    return detector.config, results, errors, seconds
