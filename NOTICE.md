# Notices

This repository vendors the `scenario/` package from OpenRT so that the
scenario-conditioned attacks can import `scenario.*` directly. OpenRT is
licensed under AGPLv3. The copied license is preserved at
`third_party/OpenRT/LICENSE`.

The PyPI dependency is pinned as `openrt==0.0.2` in `requirements.txt`. The
published OpenRT package installs the `OpenRT.*` package, while this repository
vendors the companion top-level `scenario/` package used by the paper code.

`scenario/renellm` and `scenario/redqueen` are retained only because OpenRT
imports attack implementations package-wide at import time. They are compatibility
modules, not supported evaluation methods in this release.
