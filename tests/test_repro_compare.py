"""Offline regression checks using small native-shaped run receipts."""
import hashlib
import importlib.util
import json
from pathlib import Path

from PIL import Image, PngImagePlugin
import pytest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "compare_runs.py"
spec = importlib.util.spec_from_file_location("compare_runs", TOOL)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def image_record(path, *, absolute_root, root):
    return {"shot_id": "shot_1", "path": absolute_root + "/" + path.relative_to(root).as_posix(),
            "sha256": compare.sha_file(path), "width": 3, "height": 2, "mime_type": "image/png"}


def make_run(root, *, original_root="/machine/first/run", policy_url="http://localhost:1", rejected_pixel=None,
             final_pixel=None, png_metadata=False, branch_score=3.0, protocol_seed=123,
             prompt_sha="a" * 64, policy_text="director raw"):
    root.mkdir()
    story = "A child follows the tracks in the snow."
    config = {"profile": "final", "expected_checkpoint_tree_sha256": "f" * 64,
              "story": story, "story_id": "story", "user_prompt": story + "\n\nCreate exactly 5 storyboard shots.",
              "story_sha256": hashlib.sha256(story.encode()).hexdigest(), "base_seed": 123, "seed_key": 91,
              "shots": 5, "output": original_root, "policy_url": policy_url, "flux_url": "http://localhost:2",
              "model": "cineevolve-final", "controller": {"base_seed": 123, "max_cycles": 2,
              "require_score_improvement": True, "score_threshold": 5.0},
              "policy": {"temperature": 1.0, "top_k": -1, "top_p": 1.0, "timeout_seconds": 900},
              "flux": {"max_workers": 4}, "prompt_files": [{"path": "a.txt", "sha256": prompt_sha}],
              "source_files": [{"path": "runtime/controller.py", "sha256": "b" * 64}]}
    write(root / "run.json", config)
    (root / "story.txt").write_text(story + "\n", encoding="utf-8")
    version_dir = root / "episodes/story/versions/v0"
    rejected_dir = root / "episodes/story/rejected_attempts/a01"
    files = []
    for folder, pixel in ((version_dir, final_pixel), (rejected_dir, rejected_pixel)):
        target = folder / "images/shot_1.png"
        target.parent.mkdir(parents=True)
        image = Image.new("RGB", (3, 2), (100, 101, 102))
        if pixel is not None:
            image.putpixel((0, 0), pixel)
        metadata = PngImagePlugin.PngInfo()
        if png_metadata:
            metadata.add_text("nonsemantic", "different encoder metadata")
        image.save(target, pnginfo=metadata)
        files.append(image_record(target, absolute_root=original_root, root=root))
    version = {"version_id": "v0", "parent_version_id": None, "director_state": "initial",
               "director_response": "canonical director", "global_plan": "plan", "images": [files[0]],
               "evaluation_response": "canonical evaluation", "evaluation_think": "one issue", "score": 4.0}
    accepted = {"attempt_id": "a00", "parent_version_id": None, "disposition": "accepted_initial",
                "parent_score": None, "candidate_score": 4.0, "accepted_version_id": "v0"}
    rejected = {"attempt_id": "a01", "parent_version_id": "v0", "disposition": "rejected_non_improving",
                "parent_score": 4.0, "candidate_score": branch_score, "director_response": "revision",
                "evaluation_response": "revision evaluation", "evaluation_think": "two issues", "images": [files[1]]}
    write(version_dir / "version.json", version)
    write(version_dir / "attempt.json", accepted)
    write(rejected_dir / "attempt.json", rejected)
    episode = {"episode_id": "story", "user_prompt": config["user_prompt"], "versions": [version],
               "current_version_id": "v0", "best_version_id": "v0", "stop_reason": "max_cycles"}
    write(root / "episodes/story/episode.json", episode)
    for index, (seed, response) in enumerate(((protocol_seed, policy_text), (125, "critic"), (224, "revision"), (225, "critic revision"))):
        # Opaque call hashes intentionally differ with the run root.
        dirname = hashlib.sha256((original_root + str(index)).encode()).hexdigest()
        record = {"seed": seed, "response": response, "response_sha256": hashlib.sha256(response.encode()).hexdigest(), "status": "accepted"}
        write(root / "protocol_calls_v1" / dirname / "attempt_0.json", record)
    final = root / "final/shot_1.png"
    final.parent.mkdir()
    final.write_bytes((version_dir / "images/shot_1.png").read_bytes())
    report = {"state": "complete", "selected_version": "v0", "self_score": 4.0, "attempts": 2,
              "accepted_versions": 1, "stop_reason": "max_cycles", "elapsed_seconds": 30,
              "run_sha256": compare.sha_file(root / "run.json"), "shot_count": 1,
              "images": [{"shot_id": "shot_1", "path": "final/shot_1.png", "sha256": compare.sha_file(final),
                          "source": "episodes/story/versions/v0/images/shot_1.png"}]}
    write(root / "result.json", report)
    write(root / "status.json", report)
    return root


def test_relocated_roots_urls_and_times_are_not_model_differences(tmp_path):
    first = make_run(tmp_path / "a")
    second = make_run(tmp_path / "b", original_root="C:/other/machine/output", policy_url="http://127.0.0.1:9000")
    report = read(second / "result.json")
    report["elapsed_seconds"] = 100
    write(second / "result.json", report)
    result = compare.compare_runs([first, second])
    assert result["passed"] is True, result
    assert result["trajectory_exact"] and result["final_pixels_exact"]
    assert result["runs"][1]["all_image_files"] == 3


def test_one_rejected_pixel_is_failure_despite_identical_final(tmp_path):
    first = make_run(tmp_path / "a")
    second = make_run(tmp_path / "b", rejected_pixel=(101, 101, 102))
    report = compare.compare_runs([first, second])
    assert not report["passed"] and not report["trajectory_exact"]
    assert report["final_pixels_exact"] is True
    assert report["first_divergence"]["kind"] == "generated_image_pixels"
    assert "a01" in report["first_divergence"]["field"]
    assert report["runs"][1]["integrity_passed"]


@pytest.mark.parametrize("pixel,kind,field", [
    (None, "policy_response", "a01.evaluation_protocol[225]"),
    ((101, 101, 102), "generated_image_pixels", "a01.images.pixels"),
])
def test_candidate_comparison_precedes_critic_and_ignores_commit_directory(tmp_path, pixel, kind, field):
    accepted = make_run(tmp_path / "a")
    rejected = make_run(tmp_path / "b", branch_score=4.0, rejected_pixel=pixel)
    # In the first run a better review commits a01 to v1, with identical image bytes to v0.
    episode_dir = accepted / "episodes/story"
    revision = (episode_dir / "rejected_attempts/a01").rename(episode_dir / "versions/v1")
    episode = read(episode_dir / "episode.json")
    critic = "better revision"
    version = dict(episode["versions"][0], version_id="v1", parent_version_id="v0", score=4.5,
                   director_state="revision", director_response="revision", evaluation_response=critic)
    image = version["images"][0].copy()
    image["path"] = image["path"].replace("versions/v0/", "versions/v1/")
    version["images"] = [image]
    write(revision / "version.json", version)
    write(revision / "attempt.json", dict(attempt_id="a01", parent_version_id="v0", parent_score=4.0,
          disposition="accepted_improvement", candidate_score=4.5, accepted_version_id="v1"))
    episode["versions"].append(version)
    episode.update(current_version_id="v1", best_version_id="v1")
    write(episode_dir / "episode.json", episode)
    result = read(accepted / "result.json")
    result.update(selected_version="v1", self_score=4.5, accepted_versions=2)
    result["images"][0]["source"] = "episodes/story/versions/v1/images/shot_1.png"
    write(accepted / "result.json", result)
    write(accepted / "status.json", result)
    for path in (accepted / "protocol_calls_v1").rglob("attempt_0.json"):
        call = read(path)
        if call["seed"] == 225:
            call.update(response=critic, response_sha256=hashlib.sha256(critic.encode()).hexdigest())
            write(path, call)

    report = compare.compare_runs([accepted, rejected])
    assert report["comparisons"][0]["integrity_passed"]
    assert report["comparisons"][0]["all_generated_pixels_exact"] == (pixel is None)
    assert report["comparisons"][0]["all_generated_files_exact"] == (pixel is None)
    assert not report["passed"] and report["final_pixels_exact"]
    assert report["first_divergence"]["kind"] == kind
    assert report["first_divergence"]["field"].startswith(field)


def test_final_one_pixel_is_detected(tmp_path):
    report = compare.compare_runs([make_run(tmp_path / "a"), make_run(tmp_path / "b", final_pixel=(0, 0, 0))])
    assert not report["final_pixels_exact"]
    assert not report["passed"]


def test_png_encoding_and_rgb_identity_are_distinguished(tmp_path):
    report = compare.compare_runs([make_run(tmp_path / "a"), make_run(tmp_path / "b", png_metadata=True)])
    assert report["final_pixels_exact"]
    assert report["comparisons"][0]["all_generated_pixels_exact"]
    assert not report["comparisons"][0]["all_generated_files_exact"]
    assert report["trajectory_exact"]
    assert not report["passed"]


def test_score_branch_difference_is_not_hidden_by_same_final(tmp_path):
    report = compare.compare_runs([make_run(tmp_path / "a"), make_run(tmp_path / "b", branch_score=2.0)])
    assert not report["passed"] and report["final_pixels_exact"]
    assert report["first_divergence"]["kind"] == "acceptance_or_score_branch"


@pytest.mark.parametrize("change,expected", [({"prompt_sha": "c" * 64}, "configuration"),
                                           ({"policy_text": "a different director"}, "policy_response"),
                                           ({"protocol_seed": 124}, "artifact_integrity")])
def test_prompt_response_and_seed_must_match(tmp_path, change, expected):
    report = compare.compare_runs([make_run(tmp_path / "a"), make_run(tmp_path / "b", **change)])
    assert not report["passed"]
    assert report["final_pixels_exact"]
    assert report["first_divergence"]["kind"] == expected


def test_bad_image_sha_is_integrity_error_even_when_images_match(tmp_path):
    first, second = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    receipt = second / "episodes/story/rejected_attempts/a01/attempt.json"
    value = read(receipt)
    value["images"][0]["sha256"] = "d" * 64
    write(receipt, value)
    report = compare.compare_runs([first, second])
    assert not report["passed"] and report["final_pixels_exact"]
    assert report["first_divergence"]["kind"] == "artifact_integrity"
    assert any(e["kind"] == "sha_mismatch" for e in report["runs"][1]["errors"])


def test_bad_protocol_sha_cannot_be_passed(tmp_path):
    first, second = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    receipt = next((second / "protocol_calls_v1").rglob("attempt_0.json"))
    record = read(receipt)
    record["response_sha256"] = "0" * 64
    write(receipt, record)
    report = compare.compare_runs([first, second])
    assert report["first_divergence"]["kind"] == "artifact_integrity"


def test_missing_receipts_do_not_look_like_two_identical_empty_runs(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    report = compare.compare_runs([a, b])
    assert not report["passed"]
    assert not report["final_pixels_exact"]
    assert report["first_divergence"]["kind"] == "artifact_integrity"


def test_multiple_runs_all_must_pass_and_self_comparison_refused(tmp_path):
    a, b, c = (make_run(tmp_path / name, original_root=f"/remote/{name}") for name in "abc")
    assert compare.compare_runs([a, b, c])["passed"]
    with pytest.raises(ValueError, match="itself"):
        compare.compare_runs([a, a])


def test_pixel_hash_includes_shape(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (2, 3), (1, 2, 3)).save(a)
    Image.new("RGB", (3, 2), (1, 2, 3)).save(b)
    assert compare.pixel_record(a)["rgb_shape_sha256"] != compare.pixel_record(b)["rgb_shape_sha256"]


def test_export_source_sha_must_remain_bound(tmp_path):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b", rejected_pixel=(0, 0, 0))
    report = read(b / "result.json")
    report["images"][0]["source"] = "episodes/story/rejected_attempts/a01/images/shot_1.png"
    write(b / "result.json", report)
    result = compare.compare_runs([a, b])
    assert any(e["kind"] == "sha_mismatch" and e["detail"] == "result.image.source" for e in result["runs"][1]["errors"])


def test_result_run_binding_invalid_after_changed_config(tmp_path):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    config = read(b / "run.json")
    config["policy"]["temperature"] = 0.0
    write(b / "run.json", config)
    result = compare.compare_runs([a, b])
    assert result["first_divergence"]["kind"] == "artifact_integrity"


def test_public_cli_writes_new_report_only(tmp_path, capsys):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    target = tmp_path / "report.json"
    assert compare.main([str(a), str(b), "--output", str(target)]) == 0
    assert read(target)["passed"]
    before = target.read_bytes()
    assert compare.main([str(a), str(b), "--output", str(target)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert target.read_bytes() == before


def test_missing_critic_receipt_fails_even_when_missing_in_both(tmp_path):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    for run in (a, b):
        for receipt in list((run / "protocol_calls_v1").rglob("attempt_0.json")):
            if read(receipt)["seed"] == 125:
                receipt.unlink()
                receipt.parent.rmdir()
    report = compare.compare_runs([a, b])
    assert not report["passed"]
    assert any(e["kind"] == "protocol_seed_schedule" for e in report["runs"][0]["errors"])


def test_final_pixels_never_true_for_missing_actual_images(tmp_path):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    (a / "final/shot_1.png").unlink()
    (b / "final/shot_1.png").unlink()
    report = compare.compare_runs([a, b])
    assert not report["passed"]
    assert not report["final_pixels_exact"]
