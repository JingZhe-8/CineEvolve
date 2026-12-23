"""Explicit image release allowlist; no blanket binary-file exception."""
import hashlib
import importlib.util
import json
from pathlib import Path

from PIL import Image
import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("demo_release_check", ROOT / "tools/release_check.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)
ASSET = "examples/lantern/expected/shot_01.png"
SNOW_DIR = "examples/snow/expected"
TEASER = "assets/teaser.png"


def png(root, name=ASSET, size=(8, 6)):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (42, 88, 123)).save(path)
    return path


def entry(path, root):
    with Image.open(path) as image:
        width, height = image.size
    return {"path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "width": width, "height": height}


def manifest(root, records, *, schema=release.DEMO_SCHEMA, **extra):
    target = root / release.DEMO_MANIFEST
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"schema": schema, "assets": records, **extra}), encoding="utf-8")


def kinds(result):
    return {finding["type"] for finding in result["findings"]}


def test_without_manifest_png_still_rejected(tmp_path):
    png(tmp_path)
    result = release.audit(tmp_path)
    assert not result["passed"]
    assert result["allowed_demo_assets"] == []
    assert "unreviewed_binary_file" in kinds(result)


def test_exact_listed_static_png_is_allowed_with_expected_json(tmp_path):
    image = png(tmp_path)
    manifest(tmp_path, [entry(image, tmp_path)])
    (image.parent.parent / "expected.json").write_text('{"result": "frozen"}', encoding="utf-8")
    result = release.audit(tmp_path)
    assert result["passed"], result["findings"]
    assert result["allowed_demo_assets"] == [ASSET]
    verified = next(item for item in result["inventory"] if item["path"] == ASSET)
    assert verified["reviewed_demo_png"] and verified["width"] == 8 and verified["height"] == 6


@pytest.mark.parametrize("count", [4, 5])
def test_snow_and_lantern_require_individually_verified_exports(tmp_path, count):
    lantern = [f"examples/lantern/expected/shot_{i:02d}.png" for i in range(1, 5)]
    direct = [f"{SNOW_DIR}/shot_{i:02d}.png" for i in range(1, count + 1)]
    records = [entry(png(tmp_path, name), tmp_path) for name in lantern + direct]
    manifest(tmp_path, records)
    result = release.audit(tmp_path)
    assert result["passed"], result["findings"]
    assert result["allowed_demo_assets"] == lantern + direct

    manifest(tmp_path, records[:-1])
    result = release.audit(tmp_path)
    assert {"path": direct[-1], "type": "unreviewed_binary_file"} in result["findings"]
    records[-1]["sha256"] = "0" * 64
    manifest(tmp_path, records)
    result = release.audit(tmp_path)
    assert "invalid_demo_asset_entry" in kinds(result)
    assert result["allowed_demo_assets"] == []


@pytest.mark.parametrize("field,value", [("sha256", "0" * 64), ("width", 9), ("height", 0),
                                         ("width", True), ("sha256", "A" * 64)])
def test_wrong_hash_or_dimensions_fail_closed(tmp_path, field, value):
    image = png(tmp_path)
    record = entry(image, tmp_path)
    record[field] = value
    manifest(tmp_path, [record])
    result = release.audit(tmp_path)
    assert not result["passed"]
    assert result["allowed_demo_assets"] == []
    assert {"invalid_demo_asset_entry", "unreviewed_binary_file"} <= kinds(result)


def test_unlisted_second_png_not_inherited_from_directory(tmp_path):
    first = png(tmp_path)
    png(tmp_path, "examples/lantern/expected/shot_02.png")
    manifest(tmp_path, [entry(first, tmp_path)])
    result = release.audit(tmp_path)
    assert not result["passed"]
    assert result["allowed_demo_assets"] == [ASSET]
    assert {"path": "examples/lantern/expected/shot_02.png", "type": "unreviewed_binary_file"} in result["findings"]


@pytest.mark.parametrize("path", ["../outside.png", "/tmp/outside.png", "examples/other.png", TEASER,
    "examples/snow/shot_01.png", "examples/snow/expected_backup/shot_01.png",
    "examples/snow/expected/subdir/shot_01.png", "examples/snow/expected/../shot_01.png",
    "examples/lantern/expected/../../outside.png", "examples/lantern/expected//shot_01.png",
    "examples/lantern/expected/./shot_01.png", "examples\\lantern\\expected\\shot_01.png",
    "examples/lantern/expected/shot_01.PNG", "examples/lantern/expected/model.pt",
    "examples/lantern/expected/drive:stream.png"])
def test_noncanonical_and_escaping_paths_rejected_before_asset_read(tmp_path, path, monkeypatch):
    image = png(tmp_path)
    record = entry(image, tmp_path)
    record["path"] = path
    manifest(tmp_path, [record])
    calls = []
    original = release._regular_file_without_links
    def traced(root, rel):
        calls.append(rel.as_posix())
        return original(root, rel)
    monkeypatch.setattr(release, "_regular_file_without_links", traced)
    result = release.audit(tmp_path)
    assert not result["passed"]
    assert calls == [release.DEMO_MANIFEST]
    assert result["allowed_demo_assets"] == []


def test_manifest_may_not_allow_wrong_format_disguised_as_png(tmp_path):
    path = png(tmp_path)
    Image.new("RGB", (8, 6)).save(path, format="JPEG")
    manifest(tmp_path, [entry(path, tmp_path)])
    result = release.audit(tmp_path)
    assert "invalid_demo_asset_entry" in kinds(result)
    assert result["allowed_demo_assets"] == []


def test_animated_png_is_not_an_ordinary_demo_png(tmp_path):
    path = png(tmp_path)
    Image.new("RGB", (8, 6), "red").save(path, save_all=True,
        append_images=[Image.new("RGB", (8, 6), "blue")], duration=100, loop=0)
    manifest(tmp_path, [entry(path, tmp_path)])
    result = release.audit(tmp_path)
    assert "invalid_demo_asset_entry" in kinds(result)
    assert result["allowed_demo_assets"] == []


def test_duplicate_and_unknown_fields_reject_entire_allowlist(tmp_path):
    path = png(tmp_path)
    record = entry(path, tmp_path)
    manifest(tmp_path, [record, record])
    assert release.audit(tmp_path)["allowed_demo_assets"] == []
    manifest(tmp_path, [{**record, "approved": True}])
    assert "invalid_demo_asset_entry" in kinds(release.audit(tmp_path))
    manifest(tmp_path, [record], unrecognized="extra")
    assert "invalid_demo_asset_manifest" in kinds(release.audit(tmp_path))


def test_missing_asset_and_invalid_schema_fail(tmp_path):
    path = png(tmp_path)
    record = entry(path, tmp_path)
    path.unlink()
    manifest(tmp_path, [record])
    assert "invalid_demo_asset_entry" in kinds(release.audit(tmp_path))
    manifest(tmp_path, [], schema="unknown")
    assert "invalid_demo_asset_manifest" in kinds(release.audit(tmp_path))


@pytest.mark.parametrize("linked", [ASSET, "examples/lantern", release.DEMO_MANIFEST])
def test_linklike_asset_ancestor_or_manifest_is_never_read(tmp_path, monkeypatch, linked):
    path = png(tmp_path)
    manifest(tmp_path, [entry(path, tmp_path)])
    original = release._is_linklike
    def linklike(candidate):
        return candidate == tmp_path / linked or original(candidate)
    monkeypatch.setattr(release, "_is_linklike", linklike)
    original_read = Path.read_bytes
    def no_asset_reads(candidate):
        if candidate == tmp_path / linked:
            raise AssertionError("linked file must not be opened")
        return original_read(candidate)
    monkeypatch.setattr(Path, "read_bytes", no_asset_reads)
    result = release.audit(tmp_path)
    assert not result["passed"]
    assert result["allowed_demo_assets"] == []
    assert "public_symlink" in kinds(result)


def test_large_unlisted_png_still_reports_unreviewed_binary(tmp_path):
    path = png(tmp_path)
    result = release.audit(tmp_path, max_text_bytes=1)
    assert {"unreviewed_binary_file", "large_unreviewed_public_file"} <= kinds(result)


def test_verified_asset_can_exceed_text_limit_without_opening_general_binary_gate(tmp_path):
    path = png(tmp_path, size=(64, 64))
    # Make a legitimate PNG with sufficient textual metadata to exceed the text
    # scanner's size limit while retaining the ordinary static image format.
    from PIL.PngImagePlugin import PngInfo
    metadata = PngInfo()
    metadata.add_text("description", "ordinary metadata " * 200)
    Image.new("RGB", (64, 64)).save(path, pnginfo=metadata)
    manifest(tmp_path, [entry(path, tmp_path)])
    result = release.audit(tmp_path, max_text_bytes=1000)
    assert result["passed"], result["findings"]


def test_audit_does_not_modify_assets_or_manifest(tmp_path):
    path = png(tmp_path)
    manifest(tmp_path, [entry(path, tmp_path)])
    before = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    release.audit(tmp_path)
    after = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert after == before


def test_sdist_manifest_includes_explicit_example_formats():
    text = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "prune examples" in text
    assert "include examples/README.md examples/demo_assets.json" in text
    for name in ("lantern", "snow"):
        assert f"include examples/{name}/README.md examples/{name}/story.txt examples/{name}/expected.json" in text
        assert f"include examples/{name}/expected/shot_*.png" in text
    assert [line for line in text.splitlines() if line.startswith(("prune assets", "include assets/"))] == [
        "prune assets", "include assets/teaser.png"]


def test_paper_teaser_is_checked_separately_from_the_demo_exports():
    result = release.audit(ROOT)
    assert result["allowed_paper_assets"] == [TEASER]
    expected = []
    for directory in release.DEMO_DIRECTORIES:
        reference = ROOT / directory.parent / "expected.json"
        count = json.loads(reference.read_bytes())["counts"]["final_images"]
        expected.extend(f"{directory}/shot_{i:02d}.png" for i in range(1, count + 1))
    assert result["allowed_demo_assets"] == sorted(expected)
    record = next(item for item in result["inventory"] if item["path"] == TEASER)
    assert record["reviewed_paper_png"]
    assert record["sha256"] == hashlib.sha256((ROOT / TEASER).read_bytes()).hexdigest()


def test_replacement_teaser_is_rejected_even_with_a_matching_demo_manifest(tmp_path):
    replacement = png(tmp_path, TEASER)
    manifest(tmp_path, [entry(replacement, tmp_path)])
    result = release.audit(tmp_path)
    assert not result["passed"]
    assert result["allowed_paper_assets"] == []
    assert {"invalid_paper_teaser", "invalid_demo_asset_entry"} <= kinds(result)


def test_paper_teaser_digest_is_required_even_when_size_and_dimensions_match(tmp_path, monkeypatch):
    replacement = png(tmp_path, TEASER)
    record = entry(replacement, tmp_path)
    monkeypatch.setattr(release, "PAPER_TEASER", dict(record, bytes=replacement.stat().st_size, sha256="0" * 64))
    result = release.audit(tmp_path)
    assert not result["passed"]
    assert result["allowed_paper_assets"] == []
    assert "invalid_paper_teaser" in kinds(result)


@pytest.mark.parametrize("name", ["second.png", "teaser.PNG", "notes.txt", "script.pyc", "nested/teaser.png"])
def test_no_other_paper_asset_is_permitted(tmp_path, name):
    path = tmp_path / "assets" / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not reviewed")
    result = release.audit(tmp_path)
    assert not result["passed"]
    assert "unexpected_public_root" in kinds(result)
    assert result["allowed_paper_assets"] == []


@pytest.mark.parametrize("linked", ["assets", TEASER])
def test_linked_paper_asset_is_not_read(tmp_path, monkeypatch, linked):
    teaser = png(tmp_path, TEASER)
    original = release._is_linklike
    monkeypatch.setattr(release, "_is_linklike", lambda p: p == tmp_path / linked or original(p))
    read = Path.read_bytes
    def check_read(path):
        assert path != teaser
        return read(path)
    monkeypatch.setattr(Path, "read_bytes", check_read)
    result = release.audit(tmp_path)
    assert not result["passed"]
    assert result["allowed_paper_assets"] == []
    assert "public_symlink" in kinds(result)

def test_public_gallery_has_only_the_two_complete_stories():
    expected = {"README.md", "demo_assets.json"}
    for name, count in (("lantern", 4), ("snow", 5)):
        expected.update(f"{name}/{file}" for file in ("story.txt", "README.md", "expected.json"))
        expected.update(f"{name}/expected/shot_{n:02d}.png" for n in range(1, count + 1))
    root = ROOT / "examples"
    assert {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == expected


@pytest.mark.parametrize("path", ["examples/extra.txt", "examples/third/story.txt", "examples/snow/notes.json",
                                  "examples/lantern/expected/shot_05.png"])
def test_stale_example_files_are_not_public(tmp_path, path):
    p = tmp_path / path
    p.parent.mkdir(parents=True)
    p.write_text("unapproved", encoding="utf-8")
    audit = release.audit(tmp_path)
    assert not audit["passed"]
    assert "unexpected_public_root" in kinds(audit)
