# Security policy

## Supported versions

Only the latest release on PyPI receives security fixes.

## Reporting a vulnerability

Please do not open a public issue. Use
[Report a vulnerability](https://github.com/samueljayasingh/runeocr/security/advisories/new) and include the version,
the steps to reproduce and the impact you expect. Do not attach confidential documents.

You can expect a first reply within 7 days.

## Running the HTTP service

The service has no authentication or rate limiting. Keep it on a private network or put it behind a gateway that
provides both, and treat uploaded files as untrusted.
