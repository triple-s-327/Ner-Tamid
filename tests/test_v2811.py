"""v2.8.11: Windows testbed task model = the 14B (same model as the refiner); the phone stays on the 3B."""
from isa_core.config import load_config
from isa_core.loop import history_key


def test_testbed_task_model_is_the_14b_and_matches_the_refiner():
    cfg = load_config("windows-testbed")
    assert cfg["backend"]["model"] == "qwen2.5-coder:14b-instruct-q4_K_M"
    assert cfg["refiner"]["backend"]["model"] == cfg["backend"]["model"]
    assert load_config("android")["backend"]["model"] == "qwen2.5-coder-3b-instruct-q4_k_m"


def test_task_model_change_starts_a_new_history():
    cfg = load_config("windows-testbed")
    seven = load_config("windows-testbed")
    seven["backend"]["model"] = "qwen2.5-coder:7b-instruct-q4_K_M"
    assert history_key(cfg) != history_key(seven)
