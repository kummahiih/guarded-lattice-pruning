import json
import unittest
from copy import deepcopy
from datetime import date
from hashlib import sha256
from pathlib import Path

from guarded_lattice_pruning.gpu_profile import check_profile


DAY = date(2027, 1, 2)
PLATFORM = "manylinux_2_28_x86_64"
TARGET = Path(__file__).resolve().parents[1] / "doc/results/gpu-02/profile.json"


def artifact(name, version, *requires):
    """Invented identities and receipts for consistency tests only."""
    filename = f"{name}-{version}"
    if name == "torch":
        filename += f"-cp312-cp312-{PLATFORM}.whl"
    digest = sha256(filename.encode()).hexdigest()
    return dict(
        filename=filename, version=version, license="test license", revision="123abc",
        origins=[f"https://fixtures.invalid/{filename}"], sha256=digest,
        expected_signer="test signer",
        provenance=dict(signer="test signer", subject=filename, verified=True, sha256=digest),
        requires=list(requires), findings=[],
    )


def miniature(build="cuda"):
    items = {
        "python": dict(artifact("python", "3.12.1"), abi="cp312"),
        "torch": dict(artifact("torch", "1.2.3", "cpu-math", "helper"), build=build),
        "helper": artifact("helper", "2.0", "transitive"),
        "transitive": artifact("transitive", "1.0"),
        "cpu-math": artifact("math", "1.0"),
    }
    profile = dict(
        reviewed_on=DAY.isoformat(), valid_until="2027-01-31", holds=[],
        platform=PLATFORM, abi="cp312", artifacts=items,
        advisories={
            f"https://{name}.invalid/": dict(
                date=DAY.isoformat(), verified=True, sha256=sha256(name.encode()).hexdigest(),
            ) for name in ("vendor", "distro")
        },
    )
    if build == "cuda":
        items.update({
            "cuda-runtime": artifact("runtime", "13.2.86"),
            "cublas": artifact("blas", "13.4.3.11", "cuda-runtime"),
            "cusolver": artifact("solver", "12.2.0.11", "cublas"),
        })
        profile["cuda"] = dict(
            holds=[], driver=artifact("driver", "595.10.1"),
            device_family="test family", architecture="test arch",
            compatibility=dict(
                compatible=True, source="https://vendor.invalid/table", date=DAY.isoformat(),
                device_family="test family", architecture="test arch",
                platform=PLATFORM, minimum_driver="595.9",
                versions={"driver": "595.10.1", "torch": "1.2.3", "cuda-runtime": "13.2.86",
                          "cublas": "13.4.3.11", "cusolver": "12.2.0.11"},
            ),
        )
    profile["artifact_count"] = len(items)
    return profile


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.profile = miniature()
        self.torch = self.profile["artifacts"]["torch"]
        self.cuda = self.profile["cuda"]

    def assert_held(self, reason, *, cpu=True):
        result = check_profile(self.profile, as_of=DAY)
        self.assertEqual(result.cpu_permitted, not cpu)
        self.assertFalse(result.cuda_permitted)
        self.assertIn(reason, " ".join(result.cuda_holds))
        if cpu:
            self.assertIn(reason, " ".join(result.cpu_holds))

    def test_one_reviewed_build_can_cover_both_devices(self):
        original = deepcopy(self.profile)
        result = check_profile(self.profile, as_of=DAY)
        self.assertTrue(result.cpu_permitted and result.cuda_permitted, result)
        self.assertEqual(self.profile, original)

    def test_cpu_only_build_cannot_inherit_cuda_permission(self):
        self.profile = miniature("cpu")
        self.profile["cuda"] = self.cuda
        self.assert_held("CUDA-capable", cpu=False)

    def test_missing_host_evidence_leaves_cpu_eligible(self):
        del self.profile["cuda"]
        self.assert_held("missing CUDA host", cpu=False)

    def test_missing_native_or_transitive_artifacts_even_with_matching_count(self):
        for name in ("cpu-math", "cuda-runtime", "cublas", "cusolver", "transitive"):
            with self.subTest(name=name):
                self.profile = miniature()
                del self.profile["artifacts"][name]
                self.profile["artifact_count"] -= 1
                self.assert_held(name)

    def test_inventory_must_reconcile(self):
        self.profile["artifact_count"] += 1
        self.assert_held("inventory count")

    def test_artifacts_need_version_revision_and_license(self):
        helper = self.profile["artifacts"]["helper"]
        for change, reason in ((dict(version=">=2"), "unpinned"),
                               (dict(revision=""), "identity"), (dict(license=None), "identity")):
            with self.subTest(change=change):
                self.profile["artifacts"]["helper"] = helper | change
                self.assert_held(reason)

    def test_ambiguous_or_misdirected_wheel(self):
        for origins in ([], self.torch["origins"] + ["https://other.invalid/torch.whl"],
                        ["https://fixtures.invalid/another.whl"], ["http://untrusted.invalid"]):
            with self.subTest(origins=origins):
                self.torch["origins"] = origins
                self.assert_held("origin")

    def test_abi_and_platform_must_match_interpreter_and_wheel(self):
        for change in (dict(abi="cp313"), dict(platform="win_amd64")):
            with self.subTest(change=change):
                self.profile = miniature() | change
                self.assert_held("ABI or platform")
        self.profile = miniature()
        self.profile["artifacts"]["python"]["version"] = "3.11.1"
        self.assert_held("ABI or platform")

    def test_unverified_or_mismatched_hash(self):
        proof = self.torch["provenance"]
        for change in (dict(verified=False), dict(verified=1), dict(signer="other"),
                       dict(subject="other.whl"), dict(sha256="f" * 64)):
            with self.subTest(change=change):
                self.torch["provenance"] = proof | change
                self.assert_held("unverified digest")
        self.torch["sha256"] = self.torch["provenance"]["sha256"] = "bad"
        self.assert_held("unverified digest")

    def test_missing_or_unverified_driver(self):
        self.cuda["driver"]["provenance"]["verified"] = False
        self.assert_held("driver: unverified", cpu=False)
        del self.cuda["driver"]
        self.assert_held("missing NVIDIA driver", cpu=False)

    def test_compatibility_is_bound_to_each_version_and_host(self):
        matrix = self.cuda["compatibility"]
        for key in matrix["versions"]:
            with self.subTest(key=key):
                original = matrix["versions"][key]
                matrix["versions"][key] = "1.0"
                self.assert_held("compatibility", cpu=False)
                matrix["versions"][key] = original
        for change in (dict(compatible=False), dict(platform="win_amd64"),
                       dict(device_family="another"), dict(architecture="another"),
                       dict(source=""), dict(date="2026-12-01")):
            with self.subTest(change=change):
                self.cuda["compatibility"] = matrix | change
                self.assert_held("compatibility", cpu=False)

    def test_driver_floor_uses_numeric_components(self):
        self.cuda["compatibility"]["minimum_driver"] = "595.10.2"
        self.assert_held("insufficient driver", cpu=False)

    def test_stale_review_or_unverified_feed(self):
        self.assertFalse(check_profile(self.profile, as_of=date(2027, 2, 1)).cpu_permitted)
        feed = next(iter(self.profile["advisories"].values()))
        feed["date"] = "2026-12-31"
        self.assert_held("stale advisory")
        feed.update(date=DAY.isoformat(), verified=False)
        self.assert_held("unverified")

    def test_manual_holds_are_binding(self):
        self.cuda["holds"] = ["unsupported architecture"]
        self.assert_held("unsupported architecture", cpu=False)
        self.profile["holds"] = ["image provenance missing"]
        self.assert_held("image provenance missing")

    def test_only_current_lower_risk_exceptions_are_eligible(self):
        exception = dict(
            id="fixture", severity="low", issued="2027-01-01", expires="2027-01-03",
            owner="reviewer", evidence="test report", controls="isolation",
            disposition="exception", malicious=False, known_exploited=False,
            sha256=self.torch["sha256"],
        )
        self.torch["findings"] = [exception]
        self.assertTrue(check_profile(self.profile, as_of=DAY).cuda_permitted)
        for change in (dict(severity="high"), dict(severity="critical"), dict(severity="unknown"),
                       dict(malicious=True), dict(known_exploited=True), dict(disposition="open"),
                       dict(expires=DAY.isoformat()), dict(expires="2027-02-01"),
                       dict(issued="2027-01-04"), dict(sha256="0" * 64), dict(controls="")):
            with self.subTest(change=change):
                self.torch["findings"] = [exception, exception | change]
                self.assert_held("unresolved finding")

    def test_missing_evidence_fails_closed(self):
        result = check_profile({}, as_of=DAY)
        self.assertFalse(result.cpu_permitted or result.cuda_permitted)
        del self.torch["findings"]
        self.assert_held("missing findings")

    def test_actual_review_is_held_separately_from_the_miniature(self):
        result = check_profile(json.loads(TARGET.read_text(encoding="utf-8")), as_of=DAY)
        self.assertFalse(result.cpu_permitted or result.cuda_permitted)
        self.assertIn("missing torch", result.cpu_holds)
        self.assertIn("missing NVIDIA driver", result.cuda_holds)
        self.assertNotIn("missing NVIDIA driver", result.cpu_holds)

    def test_desktop_versions_and_registry_metadata_are_not_verified_artifacts(self):
        desktop = json.loads(TARGET.with_name("desktop.json").read_text(encoding="utf-8"))
        result = check_profile(desktop, as_of=DAY)
        self.assertFalse(result.cpu_permitted or result.cuda_permitted)
        self.assertNotIn("inventory count mismatch", result.cpu_holds)
        self.assertNotIn("missing torch", result.cpu_holds)
        self.assertNotIn("missing NVIDIA driver", result.cuda_holds)
        self.assertIn("torch: unverified digest or provenance mismatch", result.cpu_holds)
        self.assertIn("driver: unverified digest or provenance mismatch", result.cuda_holds)
        self.assertNotIn("driver: unverified digest or provenance mismatch", result.cpu_holds)
        self.assertIn("missing or mismatched CUDA compatibility evidence", result.cuda_holds)

    def test_desktop_candidates_match_the_planned_wheels(self):
        desktop = json.loads(TARGET.with_name("desktop.json").read_text(encoding="utf-8"))
        rows = []
        for item in desktop["artifacts"].values():
            if "distribution" not in item:
                continue
            name = item["distribution"].lower().replace("_", "-")
            wheel = item["candidate"]
            self.assertEqual(wheel["release"], f"https://pypi.org/project/{name}/{item['version']}/")
            prefix = name.replace("-", "_") + "-" + item["version"] + "-"
            self.assertTrue(wheel["filename"].startswith(prefix))
            self.assertRegex(wheel["sha256"], r"^[0-9a-f]{64}$")
            if name not in ("numpy", "pip"):
                rows.append(wheel["filename"] + " " + wheel["sha256"])
        self.assertEqual(len(rows), 29)
        digest = sha256("\n".join(sorted(rows)).encode("ascii")).hexdigest()
        self.assertEqual(digest, "1fb1c2618aff553a819a00633dd9cddae7c06322ffaa04561e5b27a77ce58ec4")

    def test_desktop_package_revisions_agree_with_the_module_and_venv(self):
        desktop = json.loads(TARGET.with_name("desktop.json").read_text(encoding="utf-8"))
        packages = desktop["reported_os_packages"]
        native = packages["amd64"]
        driver = desktop["cuda"]["driver"]["version"]
        self.assertEqual(native["nvidia-driver-595-open"], native["libnvidia-compute-595"])
        self.assertEqual(native["nvidia-driver-595-open"].split("-")[0], driver)
        python = desktop["virtual_environment"]["version"]
        self.assertEqual(python, desktop["artifacts"]["python"]["version"])
        for name in ("python3.14", "python3.14-minimal", "libpython3.14-stdlib"):
            self.assertEqual(native[name].split("-")[0], python)
        for name, revision in packages["i386"].items():
            self.assertEqual(revision, native[name])
