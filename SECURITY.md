# Dependency security and responsible use

**Review date:** 28 December 2026 · AI-assisted portfolio maintenance

The supported workflows are educational, local-data analyses, not production financial or moderation services. Keep raw datasets and trained models private; load only trusted data and locally generated serialized models.

## Automated maintenance

- CI actions are pinned to full commit SHAs, use read-only permissions, and do not persist checkout credentials.
- Independent pip-audit workflows scan the supported lightweight TF-IDF pipeline and archival notebook environment. Dependabot proposes grouped routine minor/patch updates weekly, with at most one version-update pull request per ecosystem; major library changes require separate compatibility and evidence review. Review and test updates before merging. Do not silently alter benchmark versions or claim the historical results were reproduced using a changed environment.
- A dependency audit checks published package advisories, not every vulnerability in the project or infrastructure.

## Open upstream advisory

CI reported [CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) in transitive Pillow 13.0.0 for the legacy notebook requirements file. The advisory lists no patched release at the review date. The maintained lightweight TF-IDF pipeline requirements scan passed without known vulnerabilities; the legacy notebook generates word clouds. A review of committed Python and notebook code did not identify direct use of Pillow ImageMath division/modulo or untrusted TIFF processing. This is a limited source review, not proof of non-exploitability. Avoid processing untrusted images, keep this project local/educational, and upgrade to a compatible verified fixed release when available. The vulnerability is **not suppressed**; the extended security workflow intentionally reports the unresolved upstream advisory independently of functional tests.

Do not publish confidential vulnerability details, credentials, personal records or raw datasets in public issues. Report suspected security issues through a private communication channel agreed with the repository owner.
