import subprocess
import time
import pytest


@pytest.mark.slow
def test_generate_with_kv_cache_is_faster():
    input_text = "The quick brown fox jumps over the lazy dog."
    to_run = [
        "python",
        "scripts/generate.py",
        "--input-text",
        input_text,
        "--model",
        "open_lm_11m",
        "--max-gen-len",
        "1024",
    ]

    start_time = time.time()
    result = subprocess.run(to_run, capture_output=True, text=True)
    end_time = time.time()
    time_without_cache = end_time - start_time

    start_time = time.time()
    to_run.append("--use-cache")
    result = subprocess.run(to_run, capture_output=True, text=True)
    end_time = time.time()
    time_with_cache = end_time - start_time

    assert result.returncode == 0
    assert result.stdout.strip() != ""
    assert time_with_cache < time_without_cache
