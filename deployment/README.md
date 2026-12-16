# MotorScope browser edition

This folder builds a standalone static site. The original dashboard and Python inference server run separately.

## Automatic deployment

[GitHub Actions](../.github/workflows/deploy.yml) tests pull requests to `main`. Pushes to `main` and manual runs on `main` also publish the tested site to [JagadishSuresh/MotorScope](https://huggingface.co/spaces/JagadishSuresh/MotorScope). The publish step runs only in the original repository.

1. Create a [fine-grained Hugging Face token](https://huggingface.co/settings/tokens) with write permission restricted to the MotorScope Space.
2. Save it as the GitHub Actions repository secret [HF_TOKEN](https://github.com/JAGADISH-JSK/Hybrid-Vehicle-Recognition/settings/secrets/actions/new). Keep the token out of source files and logs.
3. Push the workflow to `main`. Check the [Actions run](https://github.com/JAGADISH-JSK/Hybrid-Vehicle-Recognition/actions) and test the [live site](https://jagadishsuresh-motorscope.static.hf.space/) after the Space rebuilds.

The runner verifies the pinned GitHub release, exports both classifiers and tests the assembled site in Chrome. The upload uses small, checksum-verified parts to avoid large-file download errors. It leaves unrelated Space files and older parts in place. If a test fails, the publish step is skipped. Use **Run workflow** on `main` to retry the current version.

Edit `web/index.html`, `web/style.css`, `deployment/dashboard.js` and `deployment/worker.js` for website changes. To replace weights, update the GitHub release references and SHA-256 hashes in `prepare_models.py`. Local training folders are excluded from Git.

## Try the local build

Double-click **Preview.bat** and open [the preview](http://127.0.0.1:8080) in Chrome. Keep the terminal open. Press Ctrl+C to stop. Opening index.html directly from disk prevents the worker from loading.

The browser downloads about 88 MB for the first sample and another 47 MB for the second classifier. Sessions stay in memory while the page is open. Browser caching varies. A modern browser with WebAssembly SIMD and OffscreenCanvas is required.

## Rebuild from the project root

Use the same Python environment as the desktop app, the two extracted training folders, yolov8n.onnx and Node.js with npm. The exporter checks all three output heads against PyTorch on a deterministic input. The test uses an installed Chrome browser and a temporary loopback server.

```powershell
python -m pip install onnx==1.23.2
npm ci --prefix deployment --ignore-scripts
python deployment/build.py
node deployment/test.cjs
```

Run the build with `--site-only` after UI changes to reuse existing ONNX files. Generated files under `dist/` are intentionally excluded from Git. The static dashboard uses the original HTML and CSS and its own dashboard.js and worker.js. Keep the two dashboard scripts in sync when changing shared UI behavior.

## Update a Space affected by large-file HTTP 502 errors

After building dist, run `python deployment/parts.py` and `node deployment/test.cjs --packed`.
The second test simulates failed downloads for the five large assets. The generated
dashboard reassembles compressed parts and verifies each SHA-256 digest locally.
Use a fresh `deployment/upload-fix` folder when rebuilding changed weights.

For an existing Space, upload the contents of `upload-fix` together to the Space root.
Keep the existing HTML, CSS, runtime module, labels, samples, notices and reports.
The generated dashboard supersedes the one in dist. Uploading dist/dashboard.js again
restores direct downloads. Test in a signed-out browser after the Space rebuilds.

## Before making the demo public

1. Review redistribution rights for the bundled weights, sample images and runtime libraries. Anyone with access to the site can download them. Review the project source link and make the corresponding source accessible to visitors.
2. Create a Hugging Face **Static HTML** Space. Place the **contents** of dist at its root, including README.md with its Space metadata. Preserve binary files and filenames. No credentials belong in these files.
3. Check the deployed URL in a signed-out window and on a phone. Try both samples, a new photo and the comparison tab. The original test reports describe the Python pipeline. Browser decoding and preprocessing can change individual predictions.
