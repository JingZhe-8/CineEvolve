"""Reference freeze/verification stays distinct from actual model execution."""
import copy
import importlib.util
import json
from pathlib import Path
import re
import shlex

import pytest

from cineevolve.inference import cli


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("example_reference", ROOT / "tools/example_reference.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
fixture_spec = importlib.util.spec_from_file_location("reference_run_fixture", Path(__file__).with_name("test_repro_compare.py"))
fixture = importlib.util.module_from_spec(fixture_spec)
fixture_spec.loader.exec_module(fixture)
make_run, read, write = fixture.make_run, fixture.read, fixture.write


def test_direct_seed_receipts_compare_and_verify(tmp_path):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    for run in (a, b):
        config = read(run / "run.json")
        config["seed_key"] = None  # Direct --seed 123, matching the fixture's protocol calls.
        write(run / "run.json", config)
        result = read(run / "result.json")
        result["run_sha256"] = fixture.compare.sha_file(run / "run.json")
        write(run / "result.json", result)
        write(run / "status.json", result)
    assert fixture.compare.compare_runs([a, b])["passed"]
    assert reference.verify_run(b, reference.freeze_run(a))["passed"]


def test_reference_is_portable_and_contains_no_private_payload(tmp_path):
    a = make_run(tmp_path / "a", original_root="/private/alice/run", policy_text="PRIVATE RAW MODEL RESPONSE")
    b = make_run(tmp_path / "b", original_root="C:/private/bob/run", policy_url="http://127.0.0.1:9000",
                 policy_text="PRIVATE RAW MODEL RESPONSE")
    result = read(b / "result.json")
    result["elapsed_seconds"] = 1234
    write(b / "result.json", result)
    frozen = reference.freeze_run(a)
    text = json.dumps(frozen)
    assert "/private/" not in text and "C:" not in text and "http" not in text
    assert "PRIVATE RAW MODEL RESPONSE" not in text
    assert read(a / "run.json")["story"] not in text
    assert set(frozen["category_sha256"]) == set(reference.CATEGORIES)
    report = reference.verify_run(b, frozen)
    assert report["passed"] and report["integrity_passed"] and report["final_pixels_exact"]
    assert report["fresh_inference_proven"] is False


@pytest.mark.parametrize("category", reference.PIXEL_CATEGORIES)
def test_inconsistent_pixel_digest_cannot_pass(tmp_path, category):
    run = make_run(tmp_path / "run")
    frozen = reference.freeze_run(run)
    frozen["pixel_sha256"][category] = "0" * 64
    del frozen["reference_sha256"]
    frozen["reference_sha256"] = reference.digest(frozen)
    report = reference.verify_run(run, frozen)
    assert report["categories_exact"] and report["counts_exact"]
    assert not report["passed"]
    assert not report["final_pixels_exact" if category == "final_images" else "all_generated_pixels_exact"]


def test_one_final_pixel_difference_fails(tmp_path):
    frozen = reference.freeze_run(make_run(tmp_path / "a"))
    report = reference.verify_run(make_run(tmp_path / "b", final_pixel=(0, 0, 0)), frozen)
    assert report["integrity_passed"]
    assert not report["passed"] and not report["final_pixels_exact"]
    assert set(report["different_categories"]) == {"images", "final_images"}


@pytest.mark.parametrize("change,category", [({"rejected_pixel": (0, 0, 0)}, "images"),
                                            ({"branch_score": 2.0}, "attempts"),
                                            ({"policy_text": "changed recorded director"}, "protocols")])
def test_same_final_does_not_hide_intermediate_changes(tmp_path, change, category):
    frozen = reference.freeze_run(make_run(tmp_path / "a"))
    report = reference.verify_run(make_run(tmp_path / "b", **change), frozen)
    assert report["integrity_passed"] and report["final_pixels_exact"]
    assert not report["passed"] and category in report["different_categories"]


def test_png_metadata_is_distinct_from_pixel_change(tmp_path):
    frozen = reference.freeze_run(make_run(tmp_path / "a"))
    report = reference.verify_run(make_run(tmp_path / "b", png_metadata=True), frozen)
    assert report["final_pixels_exact"] and report["all_generated_pixels_exact"]
    assert not report["passed"] and "final_images" in report["different_categories"]


@pytest.mark.parametrize("mutation", [
    lambda value: value.update(schema="unknown"),
    lambda value: value.update(extra_private_path="/not/allowed"),
    lambda value: value["category_sha256"].pop("attempts"),
    lambda value: value["category_sha256"].update(config="bad digest"),
    lambda value: value["category_sha256"].update(config="0" * 64),
    lambda value: value["counts"].update(attempts=True),
    lambda value: value.update(source_integrity_passed=False),
])
def test_bad_reference_structure_or_self_digest_is_rejected(tmp_path, mutation):
    run = make_run(tmp_path / "a")
    frozen = copy.deepcopy(reference.freeze_run(run))
    mutation(frozen)
    with pytest.raises(ValueError):
        reference.verify_run(run, frozen)


def test_declared_source_sha_change_is_not_ignored(tmp_path):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    frozen = reference.freeze_run(a)
    config = read(b / "run.json")
    config["source_files"][0]["sha256"] = "c" * 64
    write(b / "run.json", config)
    result = read(b / "result.json")
    result["run_sha256"] = fixture.compare.sha_file(b / "run.json")
    write(b / "result.json", result)
    write(b / "status.json", result)
    report = reference.verify_run(b, frozen)
    assert report["integrity_passed"] and report["final_pixels_exact"]
    assert not report["passed"] and report["different_categories"] == ["config"]


def test_broken_source_binding_fails_integrity(tmp_path):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b", rejected_pixel=(0, 0, 0))
    frozen = reference.freeze_run(a)
    result = read(b / "result.json")
    result["images"][0]["source"] = "episodes/story/rejected_attempts/a01/images/shot_1.png"
    write(b / "result.json", result)
    report = reference.verify_run(b, frozen)
    assert not report["integrity_passed"] and not report["passed"]
    assert report["final_pixels_exact"]
    assert any(error["kind"] == "sha_mismatch" for error in report["integrity_errors"])


def test_invalid_run_cannot_be_frozen_or_verified_as_complete(tmp_path):
    a = make_run(tmp_path / "a")
    frozen = reference.freeze_run(a)
    (a / "final/shot_1.png").unlink()
    with pytest.raises(ValueError, match="invalid or incomplete"):
        reference.freeze_run(a)
    report = reference.verify_run(a, frozen)
    assert not report["passed"] and not report["final_pixels_exact"]


def test_reference_only_is_not_a_run(tmp_path):
    a = make_run(tmp_path / "a")
    frozen = reference.freeze_run(a)
    empty = tmp_path / "expected_only"
    empty.mkdir()
    write(empty / "expected.json", frozen)
    report = reference.verify_run(empty, frozen)
    assert not report["passed"] and not report["integrity_passed"]
    assert not report["final_pixels_exact"] and report["fresh_inference_proven"] is False


def test_reference_json_duplicate_keys_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"schema":"a","schema":"b"}', encoding="utf-8")
    with pytest.raises(ValueError):
        reference.read_reference(path)


@pytest.mark.parametrize("kind", ["orphan_version", "receipt_read", "invalid_rejection_score", "invalid_final_path"])
def test_identical_invalid_runs_cannot_pass_or_be_frozen(tmp_path, kind):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    frozen = reference.freeze_run(a)
    for root in (a, b):
        attempt = root / "episodes/story/rejected_attempts/a01/attempt.json"
        if kind == "orphan_version":
            write(root / "episodes/story/versions/v9/version.json", {"version_id": "v9"})
        elif kind == "receipt_read":
            # A last-value-wins reader would silently keep the original nested width.
            text = attempt.read_text(encoding="utf-8")
            attempt.write_text(text.replace('"width": 3', '"width": 1, "width": 3'), encoding="utf-8")
        elif kind == "invalid_rejection_score":
            write(attempt, dict(read(attempt), candidate_score=4.5))
        elif kind == "invalid_final_path":
            result = read(root / "result.json")
            image = result["images"][0]
            (root / image["path"]).unlink()
            (root / "final").rmdir()
            image["path"] = image["source"]
            write(root / "result.json", result)
            write(root / "status.json", result)

    pair = fixture.compare.compare_runs([a, b])
    assert not pair["passed"] and pair["first_divergence"]["kind"] == "artifact_integrity"
    report = reference.verify_run(b, frozen)
    assert not report["passed"] and {"kind": kind} in report["integrity_errors"]
    if kind == "invalid_final_path":
        assert not pair["final_pixels_exact"] and not report["final_pixels_exact"]
    with pytest.raises(ValueError, match=kind):
        reference.freeze_run(b)


def test_cli_freeze_verify_and_refuse_overwrites(tmp_path, capsys):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    expected, report = tmp_path / "expected.json", tmp_path / "report.json"
    assert reference.main(["freeze", str(a), "--output", str(expected)]) == 0
    assert reference.main(["verify", str(b), "--reference", str(expected), "--output", str(report)]) == 0
    assert read(report)["passed"]
    before_expected, before_report = expected.read_bytes(), report.read_bytes()
    assert reference.main(["freeze", str(a), "--output", str(expected)]) == 2
    assert reference.main(["verify", str(b), "--reference", str(expected), "--output", str(report)]) == 2
    assert expected.read_bytes() == before_expected and report.read_bytes() == before_report


@pytest.mark.parametrize(("name", "shots", "seed"), [("lantern", 4, 16), ("snow", 5, 18)])
def test_gallery_matches_story_command_and_frozen_export(name, shots, seed, tmp_path, monkeypatch):
    """Catch a stale prompt, seed, source fingerprint, gallery or copy-paste command offline."""
    example = ROOT / "examples" / name
    expected = reference.read_reference(example / "expected.json")
    assert expected["counts"]["final_images"] == shots
    story = (example / "story.txt").read_text(encoding="utf-8").strip()
    gallery = (example / "README.md").read_text(encoding="utf-8")
    assert f"> {story}" in gallery
    images = {p.stem: fixture.compare.pixel_record(p) for p in (example / "expected").glob("*.png")}
    assert sorted(images) == [f"shot_{i:02d}" for i in range(1, shots + 1)]
    assert reference.digest(images) == expected["category_sha256"]["final_images"]
    assert reference.digest(reference.image_view(images)) == expected["pixel_sha256"]["final_images"]

    docs = [gallery]
    docs.extend((ROOT / f).read_text(encoding="utf-8") for f in ("README.md", "README.zh-CN.md"))
    story_file = f"examples/{name}/story.txt"
    output = f"outputs/{name}_01"
    monkeypatch.chdir(ROOT)
    for doc in docs:
        commands = [shlex.split(line) for block in re.findall(r"```bash\n(.*?)```", doc, re.S)
                    for line in block.replace("\\\n", " ").splitlines() if story_file in line and "--local" in line]
        assert len(commands) == 1
        command = commands[0]
        assert command[:4] == ["CUDA_VISIBLE_DEVICES=0,1", "bash", "run.sh", "--local"]
        args = cli.parser().parse_args(command[4:] + ["--check"])
        assert (args.seed, args.shots, args.max_attempts, args.output.as_posix()) == (seed, shots, 10, output)
        args.output = tmp_path / name
        checked = cli.run(args)
        assert not checked["network_used"] and not args.output.exists()
        config = fixture.compare.Normalizer().normalize(checked["configuration"], config=True)
        assert reference.digest(config) == expected["category_sha256"]["config"]


@pytest.mark.parametrize(("file", "mutation", "kind"), [
    ("episodes/story/rejected_attempts/a01/attempt.json", lambda r: r["images"][0].pop("sha256"), "invalid_sha"),
    ("episodes/story/versions/v0/version.json", lambda r: r["images"][0].pop("sha256"), "invalid_sha"),
    ("episodes/story/episode.json", lambda r: r.update(versions=[None]), "invalid_versions"),
    ("status.json", lambda r: r.update(self_score=0), "status_mismatch"),
    ("status.json", lambda r: r.update(selected_version="v99"), "status_mismatch"),
    ("status.json", lambda r: r["images"][0].pop("sha256"), "status_mismatch"),
])
def test_incomplete_or_conflicting_receipts_cannot_match(tmp_path, file, mutation, kind):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    value = read(b / file)
    mutation(value)
    write(b / file, value)
    report = reference.verify_run(b, reference.freeze_run(a))
    assert not report["passed"] and not report["integrity_passed"]
    assert {"kind": kind} in report["integrity_errors"]
    assert not fixture.compare.compare_runs([a, b])["passed"]
    with pytest.raises(ValueError, match="invalid or incomplete"):
        reference.freeze_run(b)
