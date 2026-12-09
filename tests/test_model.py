import pytest

import transcribe


class CachedModel:
    calls = []

    def __init__(self, name, **kwargs):
        CachedModel.calls.append((name, kwargs))


class UncachedModel:
    calls = []

    def __init__(self, name, **kwargs):
        UncachedModel.calls.append((name, kwargs))
        if kwargs.get("local_files_only"):
            raise FileNotFoundError("not in cache")


def test_cached_model_loads_without_the_network(tmp_path):
    CachedModel.calls.clear()
    transcribe.open_model(CachedModel, "base.en", 4, tmp_path)
    assert len(CachedModel.calls) == 1
    name, kwargs = CachedModel.calls[0]
    assert name == "base.en" and kwargs["local_files_only"] is True
    assert kwargs["cpu_threads"] == 4 and kwargs["download_root"] == str(tmp_path)


def test_missing_model_falls_back_to_a_download_and_says_so(tmp_path, capsys):
    UncachedModel.calls.clear()
    transcribe.open_model(UncachedModel, "medium", 4, tmp_path)
    assert [c[1].get("local_files_only") for c in UncachedModel.calls] == [True, None]
    assert "model medium is not in the cache (not in cache); downloading it" in capsys.readouterr().out


class FakeConstants:
    HF_HUB_OFFLINE = False


class FakePipeline:
    seen_offline = []
    fail_offline = False
    fail_online = None

    @classmethod
    def from_pretrained(cls, name, cache_dir=None):
        cls.seen_offline.append(FakeConstants.HF_HUB_OFFLINE)
        if FakeConstants.HF_HUB_OFFLINE and cls.fail_offline:
            raise FileNotFoundError("not in cache")
        if not FakeConstants.HF_HUB_OFFLINE and cls.fail_online:
            raise cls.fail_online
        return f"pipeline:{name}"


def reset_pipeline(fail_offline=False, fail_online=None):
    FakePipeline.seen_offline = []
    FakePipeline.fail_offline = fail_offline
    FakePipeline.fail_online = fail_online
    FakeConstants.HF_HUB_OFFLINE = False


def test_cached_pipeline_loads_offline_and_restores_the_flag(tmp_path):
    reset_pipeline()
    result = transcribe.open_pipeline(FakePipeline, FakeConstants, "pyannote/x", tmp_path)
    assert result == "pipeline:pyannote/x"
    assert FakePipeline.seen_offline == [True]
    assert FakeConstants.HF_HUB_OFFLINE is False


def test_missing_pipeline_is_downloaded_online_and_says_so(tmp_path, capsys):
    reset_pipeline(fail_offline=True)
    result = transcribe.open_pipeline(FakePipeline, FakeConstants, "pyannote/x", tmp_path)
    assert result == "pipeline:pyannote/x"
    assert FakePipeline.seen_offline == [True, False]
    assert "speaker model pyannote/x is not in the cache" in capsys.readouterr().out


def test_refused_download_gives_the_access_message(tmp_path):
    reset_pipeline(fail_offline=True, fail_online=PermissionError("403 gated"))
    with pytest.raises(transcribe.FileFailed) as info:
        transcribe.open_pipeline(FakePipeline, FakeConstants, "pyannote/x", tmp_path)
    message = str(info.value)
    assert "speaker model not available: PermissionError: 403 gated" in message
    assert "uvx --from huggingface_hub hf auth login" in message
