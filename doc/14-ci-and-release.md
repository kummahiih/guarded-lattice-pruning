# CI, release security and disclosure

[GLP design plans](README.md) · Phase 0 · 1 January 2027

These are proposed controls. No workflows, publishing credentials or disclosure channels are configured by this plan.

Run untrusted PRs with read-only contents at most, no secrets, no OIDC permission, no shared writable cache and no privileged runner. No privileged checkout of fork code. Use synthetic fixtures. Pin actions to reviewed full SHAs and nested images by digest. Audit bundled JavaScript, installer downloads and permissions. Scan on changes, weekly and before every release. Fail on stale feeds, missing inventory or scanner self-check failure.

Use isolated reproducible builds from a protected tag. Compare two clean wheel builds, inventory sources and artifacts in SPDX or CycloneDX, and attest digests. A separate protected publishing job verifies evidence and has the sole PyPI [Trusted Publishing](https://docs.pypi.org/trusted-publishers/security-model/) OIDC permission, with no build scripts or persistent token. [GHSA-5xjx-3w67-w9x9](https://github.com/pypa/gh-action-pypi-publish/security/advisories/GHSA-5xjx-3w67-w9x9) affects publisher versions through 1.14.2. The [1.14.3 helper](https://github.com/pypa/gh-action-pypi-publish/blob/v1.14.3/create-docker-action.py) still selects a tagged container. Verify its digest or change the publisher.

Follow [GitHub’s secure use guidance](https://docs.github.com/en/actions/reference/security/secure-use), [artifact attestations](https://docs.github.com/en/actions/concepts/security/artifact-attestations) and [PEP 740](https://peps.python.org/pep-0740/). Restrict the PyPI publisher to the intended owner, repository, workflow and protected environment. Keep `id-token: write` out of PR and model jobs. Pin runner images and audit any checkout, setup, artifact transfer and attestation steps independently. Delete temporary credentials and artifacts after policy-defined retention.

## Proposed SECURITY.md text

Enable GitHub private vulnerability reporting before launch. Report affected versions, source, impact and a minimal safe reproduction privately. Do not submit secrets, private data or executable payloads. We aim to acknowledge within three business days and triage within seven. The latest supported minor line receives fixes. Coordinate disclosure, publish affected versions, mitigations and patched artifact hashes. Use a tested private fallback contact before announcing support.

## CI artifacts under review

These are candidate source pins resolved from upstream GitHub commit records on 1 January 2027. They are **not an approved lock**. No action was added, installed or executed. The four GitHub actions list MIT licenses and use Node 24 in their action manifests. The PyPA composite action lists BSD-3-Clause.

### Proposed separation of duties

- [checkout v7.0.1](https://github.com/actions/checkout/blob/3d3c42e5aac5ba805825da76410c181273ba90b1/action.yml) • `3d3c42e5aac5ba805825da76410c181273ba90b1`. Give PR jobs only read access, disable credential persistence, submodules and LFS, and use an ephemeral workspace. Never run fork code on a persistent GPU runner.
- [setup-python v7.1.0](https://github.com/actions/setup-python/blob/6d4fd22b20465ccc0f7354476588e8df7c9ca0e0/action.yml) • `6d4fd22b20465ccc0f7354476588e8df7c9ca0e0`. Prefer an already reviewed image digest if possible. Verify interpreters fetched by the installer, forbid floating versions and avoid PR-shared release caches.
- [upload-artifact v7.0.2](https://github.com/actions/upload-artifact/blob/cf430e030ddbb5b0abf93d22962f4752f3646cd9/action.yml) • `cf430e030ddbb5b0abf93d22962f4752f3646cd9`. Upload an allowlisted build directory only. Check for credentials, caches, data and unexpected hidden content. Record digest and source run.
- [download-artifact v8.0.2](https://github.com/actions/download-artifact/blob/9000827ccba6bdab643e8b6fd33ac0654aef8333/action.yml) • `9000827ccba6bdab643e8b6fd33ac0654aef8333`. Bind to a trusted build run and immutable ID, stage in an empty location, and verify the archive and extracted file set. [GHSA-cxww-7g56-2vh6](https://github.com/advisories/GHSA-cxww-7g56-2vh6) affected earlier v4 extraction before 4.1.3. Never promote PR-generated artifacts.
- [PyPI publisher v1.14.3](https://github.com/pypa/gh-action-pypi-publish/blob/7245906fb61fa33a13554f9d5fb856fe61758086/action.yml) • `7245906fb61fa33a13554f9d5fb856fe61758086`. Hold until the dynamically selected image is covered by admission policy. This revision calls a separate setup-python revision, `a309ff8b426b58ec0e2a45f0f869d46889d02405`. Review that dependency independently.

### First review packet

Capture source tree and revision, provenance, all referenced actions, image layers, Node runtime, npm lock and bundled distribution, shell and post-job hooks, network destinations, requested scopes, actual write paths and advisory results. Rebuild JavaScript bundles or verify their correspondence to reviewed source. Include action licenses in the tooling inventory. Separate PR test, scheduled reassessment, build, attestation and publication responsibilities. Default repository permissions to none and grant narrowly per job.

An assessor should be able to trace every release digest to its commit, independent rebuild, successful checks, scanner and database versions, policy exceptions and protected environment approval. The trust review remains incomplete until those records exist.

---

[Previous · Scanner review and artifact admission](13-scanner-bootstrap.md) · [Plan index](README.md) · [Next · Licensing and project governance](15-licensing.md)
