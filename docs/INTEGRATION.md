# Connecting an app to vaxextract

Every app makes **one call**, `extract(file)`, and gets back the same JSON as `POST /api/extract`. Behind it:

1. The device reads the file (OCR on images and scanned pages, the text layer of PDFs) with the server's own
   models, step for step. Checked on the 56 benchmark documents: the same words as the server.
2. Only the words and their positions go to `POST /api/extract-tokens` (docs/TOKEN_SPEC.md). The server does the
   layout, the LLM call and the rules: there is one extractor for every platform.
3. If the device can't read the file (old browser, TIFF, out of memory, the server asks for another reading), the
   file is uploaded to `POST /api/extract` instead. Same answer, read on the server.

The answer says which happened: `via: "device"` or `via: "upload"` (with `fallback`: why).

## Server

| Setting | What |
|---|---|
| `python tools/fetch_web_deps.py` | Downloads the browser reader's libraries (~38 MB, ONNX Runtime, OpenCV, PDFium) into `device/web/vendor/`. Run once per deployment. |
| `VAX_CORS_ORIGINS` | Comma-separated origins of websites on other domains, e.g. `https://app.example.com,https://admin.example.com`. Not needed for the mobile apps. |
| Models | Served from the server at `/ocr-bench/models/det.onnx`, `rec.onnx`, `rec_keys.json` (the same files the server reads with). Apps download them once and cache them. |

## Angular (or any website)

The module is plain JavaScript (ES module) with TypeScript types: `device/web/vax-extract.js`
and `vax-extract.d.ts`. Load it from the server so it always matches the server's version:

```ts
// vax.service.ts
import { Injectable } from "@angular/core";
import type { Extractor, ExtractResponse } from "./vax-extract";   // copy vax-extract.d.ts into the app

const API = "https://vax.example.com";                               // the vaxextract server

@Injectable({ providedIn: "root" })
export class VaxService {
  private vax: Promise<Extractor> = import(/* webpackIgnore: true */ `${API}/ocr-bench/vax-extract.js`)
    .then((m) => m.createExtractor({ api: API }));

  /** Call when the upload screen opens: loads the reader (~38 MB first visit, then from the browser cache). */
  warmUp() { this.vax.then((v) => v.supported() && v.warmUp()).catch(() => {}); }

  async extract(file: File, targets: string[]): Promise<ExtractResponse> {
    return (await this.vax).extract(file, { targets });
  }
}
```

- **Speed needs cross-origin isolation.** Multi-threaded reading needs the page served with
  `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` (or `credentialless`).
  Without them it reads on one thread: the same result, about 2–3× slower. These headers also affect other
  third-party content on the page (iframes, images, scripts from other domains must allow it), so check the app
  before turning them on. The server already sends `Cross-Origin-Resource-Policy: cross-origin` on the reader's files.
- `onStage` reports `loading` / `reading` / `extracting` / `uploading` for a progress message.
- `createExtractor({ api: API, device: "off" })` always uploads (a switch for weak devices or for support).
- Images it reads on the device: JPEG, PNG, WebP, BMP, and PDFs. TIFF and GIF are uploaded.

## Flutter (2 apps + kiosk)

The package is `device/app` (path or git dependency). It needs `path_provider` in the app for a cache folder.

```dart
import 'package:path_provider/path_provider.dart';
import 'package:vax_ocr/vax_ocr.dart';

// once, e.g. at app start (downloads the models from the server the first time, ~15 MB)
final vax = await VaxExtractor.load(
  api: Uri.parse('https://vax.example.com'),
  cacheDir: (await getApplicationSupportDirectory()).path,
);

// per file
final r = await vax.extract(bytes, fileName, targets: ['Rabies', 'Parvo']);
r.result;   // the same JSON as POST /api/extract
r.via;      // 'device' or 'upload'
```

- OpenCV is built from source by `opencv_dart`'s build hook. Put this in **the app's** `pubspec.yaml` (it needs
  `imgcodecs` to decode photos; leaving out the rest keeps the build smaller). On a 16 GB machine keep
  `parallel_jobs: 2` or the Windows compiler runs out of memory:

  ```yaml
  hooks:
    user_defines:
      dartcv4:
        parallel_jobs: 2
        include_modules: [imgproc, imgcodecs]
        exclude_modules: [videoio, dnn]
  ```
- `VaxExtractor.load(..., deviceRead: false)` always uploads. If the reader can't start on a device,
  `load` still returns an extractor that uploads (`vax.readsOnDevice` is false).
- Platforms: Android, Windows, macOS, Linux get PDFium from `pdfium_dart`'s build hook. **iOS** also needs the
  `pdfium_flutter` package for the PDFium binary. ONNX Runtime and OpenCV come with `flutter_onnxruntime` and
  `opencv_dart`.
- Reading runs on the calling isolate; keep the UI responsive with a progress indicator (a page takes ~2–4 s on a
  laptop CPU; phones not measured yet).
- Images it reads on the device: JPEG, PNG, WebP, BMP, and PDFs. TIFF and GIF are uploaded.

## Licences to ship

All on-device parts are MIT, Apache 2.0 or BSD: PP-OCRv6 models and RapidOCR (Apache 2.0), ONNX Runtime (MIT),
OpenCV (Apache 2.0), PDFium (BSD-3/Apache 2.0), clipper-lib (Boost), flutter_onnxruntime and pdfium_dart (MIT).
Apache 2.0 asks for its licence text and attribution notices in the app's open-source licences screen.
