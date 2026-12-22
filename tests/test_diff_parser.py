"""Tests for unified diff parsing and GitHub inline line validation."""

from ai_code_review.context.diff_parser import parse_file_patch, parse_unified_diff

SAMPLE_DIFF = """diff --git a/app/service.py b/app/service.py
index 1111111..2222222 100644
--- a/app/service.py
+++ b/app/service.py
@@ -1,4 +1,6 @@
 def greet(name):
-    return "hi " + name
+    if not name:
+        return "hello"
+    return f"hello {name}"
"""


def test_parse_unified_diff_tracks_line_numbers() -> None:
    pr = parse_unified_diff(SAMPLE_DIFF, title="Test PR")
    assert len(pr.files) == 1
    f = pr.files[0]
    assert f.path == "app/service.py"
    assert f.language == "python"
    assert f.additions == 3
    assert f.deletions == 1
    assert f.has_valid_inline_line(2, "RIGHT")
    assert f.has_valid_inline_line(4, "RIGHT")
    assert f.has_valid_inline_line(2, "LEFT")
    assert not f.has_valid_inline_line(99, "RIGHT")


def test_parse_unified_diff_ignores_lockfiles() -> None:
    lock_diff = """diff --git a/uv.lock b/uv.lock
--- a/uv.lock
+++ b/uv.lock
@@ -1,1 +1,2 @@
 a = 1
+b = 2
"""
    pr = parse_unified_diff(lock_diff, ignored_patterns=["uv.lock"])
    assert pr.files == []


def test_parse_file_patch_from_github_api() -> None:
    patch = "@@ -0,0 +1,2 @@\n+x = 1\n+y = 2\n"
    cf = parse_file_patch("src/new_file.py", patch, status="added")
    assert cf.status == "added"
    assert cf.additions == 2
    assert cf.has_valid_inline_line(1, "RIGHT")
    assert cf.has_valid_inline_line(2, "RIGHT")
