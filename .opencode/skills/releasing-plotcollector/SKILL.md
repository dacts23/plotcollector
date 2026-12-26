---
name: releasing-plotcollector
description: Use when releasing plotcollector to GitHub and PyPI, bumping setup.py VERSION, building wheels, creating a plotcollector-* tag or GitHub release, publishing the wheel, or troubleshooting PyPI trusted-publisher, invalid-publisher, duplicate-version, or failed workflow errors.
---

# Releasing plotcollector

Release from `main`; merge any feature branch first. No merge is needed when `main` already contains the release commit.

## Version and checks

1. Pick a new `X.Y.Z` version. Check PyPI first; never reuse a published version:
   ```bash
   python -c "import json,urllib.request; print(json.load(urllib.request.urlopen('https://pypi.org/pypi/plotcollector/json'))['info']['version'])"
   ```
2. Set `VERSION = 'X.Y.Z'` in `setup.py`.
3. Delete stale build output, then run the tests and build both the wheel and sdist:
   ```bash
   rm -rf dist
   python -m pytest -q
   python -m build
   python -m twine check dist/*
   ```
   `python -m build` must produce both `dist/plotcollector-X.Y.Z-py3-none-any.whl` and `dist/plotcollector-X.Y.Z.tar.gz`. Do not publish if either file is missing.

## Publish

4. Commit and push the release to `main`:
   ```bash
   git add -A
   git commit -m "Release X.Y.Z"
   git push origin main
   ```
5. Create and push the annotated tag, then publish a non-draft GitHub release:
   ```bash
   git tag -a plotcollector-X.Y.Z -m "plotcollector X.Y.Z"
   git push origin plotcollector-X.Y.Z
   gh release create plotcollector-X.Y.Z --title "plotcollector X.Y.Z" --notes "Release X.Y.Z"
   ```
   Publishing the release triggers `.github/workflows/publish.yml`, which runs the tests, builds the sdist and wheel, attaches both files to the GitHub release, and uploads them to PyPI through trusted publishing. No PyPI token is needed.

## Verify

6. Watch the run and require both jobs (`build`, `publish`) to succeed:
   ```bash
   gh run list --workflow publish.yml --limit 1
   gh run watch <run-id> --exit-status
   ```
7. Verify the GitHub release contains both built distributions:
   ```bash
   gh release view plotcollector-X.Y.Z --json assets --jq '.assets[].name'
   ```
   Confirm `plotcollector-X.Y.Z-py3-none-any.whl` and `plotcollector-X.Y.Z.tar.gz` are listed.
8. Verify the exact version on PyPI. The general `pypi/plotcollector/json` endpoint can lag after publishing; the version-specific endpoint is authoritative:
   ```bash
   python -c "import json,urllib.request; d=json.load(urllib.request.urlopen('https://pypi.org/pypi/plotcollector/X.Y.Z/json')); print(d['info']['version'], [u['filename'] for u in d['urls']])"
   ```
   Confirm both `plotcollector-X.Y.Z-py3-none-any.whl` and `plotcollector-X.Y.Z.tar.gz` are listed. Optionally update the active environment from the published wheel:
   ```bash
   python -m pip install --upgrade --force-reinstall --no-deps plotcollector==X.Y.Z
   ```

## When publish fails

- Inspect the failing job first: `gh run view <run-id> --log-failed`.
- `invalid-publisher` / trusted-publishing exchange failure: the PyPI project must have a GitHub trusted publisher matching owner `dacts23`, repository `plotcollector`, workflow `publish.yml`, environment `pypi`. Fix https://pypi.org/manage/project/plotcollector/settings/publishing/, then rerun:
  ```bash
  gh run rerun <run-id> --failed
  ```
- `File already exists` / version exists: PyPI cannot overwrite a version. Bump `VERSION`, commit, and repeat with a new tag.
- If the GitHub release was created as a draft, publish it; the workflow only triggers on the published event.
- If the workflow succeeded but the GitHub release has no assets, upload the locally built files: `gh release upload plotcollector-X.Y.Z dist/* --clobber`.

## Common mistakes

- Building without deleting stale files from `dist/`.
- Publishing without checking that both the wheel and sdist exist and pass `twine check`.
- Creating a draft release and expecting the workflow to run.
- Checking only the cached "latest" PyPI endpoint after a successful workflow, or checking only PyPI without verifying the GitHub release assets.
- Using a tag name other than `plotcollector-X.Y.Z`.
