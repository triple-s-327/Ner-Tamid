"""2.5.7: llama-server runs without the host-RAM prompt cache (Android LOW_MEMORY kills, 2026-10-21/22)."""
from platforms.android import droid


def test_argv_disables_host_prompt_cache(tmp_path):
    s = droid.LlamaServer(tmp_path, tmp_path / "m.gguf", tmp_path / "log")
    for prof in ({"threads": 2, "gpu_layers": 0}, {"threads": 4, "gpu_layers": 99}):
        a = s.argv(prof)
        assert a[a.index("--cache-ram") + 1] == "0"
        assert a[a.index("-c") + 1] == "8192" and a[a.index("-np") + 1] == "1"   # ctx unchanged (eval-neutral)
