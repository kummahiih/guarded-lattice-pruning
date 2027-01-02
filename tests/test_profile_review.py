"""Invented receipts exercise the record format. The final test replays the hold."""

from copy import deepcopy
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import unittest

from guarded_lattice_pruning.profile_review import check_profile


DAY = date(2027, 1, 2)
PLATFORM = "manylinux_2_27_x86_64.manylinux_2_28_x86_64"
RECORD = Path(__file__).resolve().parents[1] / "doc/results/glp-18/profile.json"


def artifact(name, *requires, version="1.0"):
    filename = f"{name}-{version}"
    if name == "numpy":
        filename += f"-cp312-cp312-{PLATFORM}.whl"
    digest = sha256(filename.encode()).hexdigest()
    return dict(
        filename=filename, version=version, license="test license", revision="a" * 40,
        origins=[f"https://fixtures.invalid/{filename}"], sha256=digest,
        expected_signer="fixture publisher", static_reviewed=True,
        provenance=dict(subject=filename, sha256=digest, signer="fixture publisher", verified=True),
        requires=list(requires), findings=[],
    )


def miniature():
    items = {
        "python": dict(artifact("python", "glibc", version="3.12.1"), abi="cp312"),
        "installer": artifact("pip", "python"),
        "numpy": artifact("numpy", "python", "openblas"),
        "openblas": artifact("blas", "libgfortran"),
        "libgfortran": artifact("fortran", "libquadmath", "zlib"),
        "libquadmath": artifact("quadmath", "glibc"),
        "glibc": artifact("libc"),
        "zlib": artifact("zlib"),
        "scanner": artifact("scanner", "database"),
        "database": artifact("database"),
        "verifier": artifact("verifier"),
    }
    return dict(
        decision="reviewed", holds=[], reviewed_on=DAY.isoformat(), valid_until="2027-01-31",
        abi="cp312", platform=PLATFORM, artifacts=items,
        artifact_count=len(items), checked_count=len(items), finding_count=0, issue_count=0,
        advisories={
            f"https://{name}.invalid/": dict(
                date=DAY.isoformat(), verified=True, sha256=sha256(name.encode()).hexdigest(),
            ) for name in ("vendor", "distro")
        },
    )


def exception(item, key, *aliases):
    return dict(
        id=key, aliases=list(aliases), sha256=item["sha256"], severity="low",
        malicious=False, known_exploited=False, disposition="exception", owner="test reviewer",
        evidence="fixture", controls="offline", issued="2027-01-01", expires="2027-01-03",
    )


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.profile = miniature()
        self.items = self.profile["artifacts"]
        self.wheel = self.items["numpy"]

    def review(self):
        return check_profile(self.profile, as_of=DAY)

    def assert_held(self, reason):
        self.assertIn(reason, " ".join(self.review().holds))

    def test_complete_record_is_consistent_without_mutation(self):
        original = deepcopy(self.profile)
        self.assertEqual(self.review().holds, ())
        self.assertEqual(self.profile, original)

    def test_required_roles_and_transitive_edges_even_with_adjusted_counts(self):
        for name in ("python", "numpy", "installer", "scanner", "verifier", "database",
                     "openblas", "libgfortran", "libquadmath", "zlib", "glibc"):
            with self.subTest(name=name):
                self.profile = miniature()
                del self.profile["artifacts"][name]
                self.profile["artifact_count"] -= 1
                self.profile["checked_count"] -= 1
                self.assert_held(name)

    def test_incomplete_or_malformed_artifact_review(self):
        for change, reason in ((dict(requires=None), "dependency list"),
                               (dict(findings=None), "findings review"),
                               (dict(static_reviewed=1), "static review"),
                               (dict(license=""), "identity")):
            with self.subTest(change=change):
                self.items["numpy"] = self.wheel | change
                self.assert_held(reason)
        self.items["numpy"] = None
        self.assert_held("invalid inventory")

    def test_unsigned_or_mismatched_receipt(self):
        proof = self.wheel["provenance"]
        for change in (None, {}, dict(verified=1), dict(verified=False), dict(signer="other"),
                       dict(subject="other.whl"), dict(sha256="b" * 64)):
            with self.subTest(change=change):
                self.wheel["provenance"] = proof | change if change else change
                self.assert_held("unverified digest")
        self.wheel["provenance"] = proof
        del self.wheel["expected_signer"]
        self.assert_held("unverified digest")

    def test_pins_and_single_origin(self):
        for change, reason in ((dict(version=">=1"), "unpinned version"),
                               (dict(version="1.x"), "unpinned version"),
                               (dict(revision="main"), "unpinned source"),
                               (dict(origins=self.wheel["origins"] * 2), "origin"),
                               (dict(origins=["https://other.invalid/different"]), "origin")):
            with self.subTest(change=change):
                self.items["numpy"] = self.wheel | change
                self.assert_held(reason)
        self.items["numpy"] = self.wheel
        self.wheel["sha256"] = self.wheel["provenance"]["sha256"] = "bad"
        self.assert_held("unverified digest")

    def test_published_digest_must_match_local_receipt(self):
        self.wheel["published_sha256"] = self.wheel["sha256"]
        self.assertEqual(self.review().holds, ())
        self.wheel["published_sha256"] = "a" * 64
        self.assert_held("published digest mismatch")

    def test_one_receipt_cannot_fill_two_inventory_slots(self):
        self.items["scanner"] = deepcopy(self.items["verifier"])
        self.assert_held("duplicate artifact digest")

    def test_wrong_abi_platform_or_interpreter(self):
        for change in (dict(abi="cp313"), dict(platform="win_amd64")):
            self.profile = miniature() | change
            self.assert_held("ABI or platform")
        self.profile = miniature()
        self.profile["artifacts"]["python"]["version"] = "3.11.1"
        self.assert_held("ABI or platform")

    def test_stale_or_future_review(self):
        for day in (date(2027, 1, 1), date(2027, 2, 1)):
            self.assertIn("missing or stale review", check_profile(self.profile, as_of=day).holds)

    def test_two_distinct_verified_snapshots_on_review_date(self):
        feeds = self.profile["advisories"]
        source = next(iter(feeds))
        snapshot = feeds[source]
        for change in (dict(verified=False), dict(sha256=""), dict(date="2027-01-01")):
            feeds[source] = snapshot | change
            self.assert_held("advisory snapshot")
        feeds.pop(source)
        self.assert_held("missing advisory sources")
        feeds[next(iter(feeds)) + "mirror"] = snapshot
        self.assert_held("distinct advisory sources")

    def test_inventory_and_report_counts_are_exact_integers(self):
        for key in ("artifact_count", "checked_count", "finding_count", "issue_count"):
            for value in (False, None, self.profile[key] + 1):
                with self.subTest(key=key, value=value):
                    self.profile = miniature() | {key: value}
                    self.assert_held(key)

    def test_alias_chains_bridge_groups_and_stay_scoped_to_artifact(self):
        self.wheel["findings"] = [
            exception(self.wheel, "A", "B"), exception(self.wheel, "D", "C"),
            exception(self.wheel, "c", "b"),
        ]
        other = self.items["openblas"]
        other["findings"] = [exception(other, "A")]
        self.profile.update(finding_count=4, issue_count=2)
        result = self.review()
        self.assertEqual(result.holds, ())
        self.assertEqual(result.issues, (("numpy", ("A", "B", "C", "D")), ("openblas", ("A",))))
        self.profile["issue_count"] = 1
        self.assert_held("issue_count")

    def test_alias_does_not_hide_unresolved_or_expired_report(self):
        first = exception(self.wheel, "A", "B")
        second = exception(self.wheel, "B")
        self.profile.update(finding_count=2, issue_count=1)
        for change in (dict(disposition="open"), dict(severity="high"), dict(malicious=True),
                       dict(known_exploited=True), dict(sha256="f" * 64), dict(owner=""),
                       dict(expires=DAY.isoformat()), dict(expires="2027-02-01")):
            with self.subTest(change=change):
                self.wheel["findings"] = [first, second | change]
                self.assert_held("unresolved finding")
                self.assertEqual(self.review().issues, (("numpy", ("A", "B")),))

    def test_malformed_aliases_fail_closed(self):
        self.profile.update(finding_count=2, issue_count=2)
        for aliases in (None, "alias", [" "], [{}]):
            self.wheel["findings"] = [
                exception(self.wheel, "A"), exception(self.wheel, "B") | dict(aliases=aliases),
            ]
            self.assert_held("invalid finding")
            self.assertEqual(self.review().issues, (("numpy", ("A",)), ("numpy", ("B",))))

    def test_missing_evidence_and_explicit_holds(self):
        self.assertTrue(check_profile({}, as_of=DAY).holds)
        self.profile["holds"] = ["no image manifest"]
        self.assert_held("no image manifest")
        self.profile.update(holds=[], decision="hold")
        self.assert_held("review decision")

    def test_actual_review_stays_on_hold(self):
        record = json.loads(RECORD.read_text(encoding="utf-8"))
        result = check_profile(record, as_of=DAY)
        self.assertEqual(record["decision"], "hold")
        self.assertEqual((len(record["artifacts"]), record["checked_count"]), (11, 0))
        self.assertEqual(len(result.issues), 9)
        self.assertIn(("glibc", ("CVE-2026-148716", "GLIBC-SA-2026-0037")), result.issues)
        self.assertNotIn("missing or mismatched NumPy wheel, ABI or platform", result.holds)
        self.assertIn("missing scanner", result.holds)
        self.assertIn("missing verifier", result.holds)
        self.assertIn("numpy: unverified digest or provenance mismatch", result.holds)
        self.assertIn("checked_count mismatch", result.holds)
        for key in ("artifact_count", "finding_count", "issue_count"):
            self.assertNotIn(f"{key} mismatch", result.holds)
