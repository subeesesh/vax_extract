// One call for the Flutter apps and the kiosk: read a vet record on this device, send only the words to the
// server, get the extraction JSON back. If the device can't read it (TIFF, out of memory, the server asks for
// another reading), the file is uploaded instead: the same answer, read on the server.
//
//   final vax = await VaxExtractor.load(api: Uri.parse('https://<server>'), cacheDir: (await getApplicationSupportDirectory()).path);
//   final r = await vax.extract(bytes, 'record.pdf', targets: ['Rabies', 'Parvo']);
//   // r.result: the same JSON as POST /api/extract; r.via: 'device' or 'upload'
//
// The OCR models are downloaded once from the server (GET /ocr-bench/models/...) into cacheDir, so the app
// always reads with the server's own models. Same mirror of the web module (device/web/vax-extract.js).
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:opencv_dart/opencv_dart.dart' as cv;

import 'ocr.dart';
import 'pdf.dart';

class ExtractResponse {
  /// The server's /api/extract answer (the slim payload, or the whole Result when `full`).
  final Map<String, dynamic> result;

  /// 'device': read here, only words were sent. 'upload': the file was sent and read on the server.
  final String via;
  final double? readSeconds;

  /// Why the file was uploaded instead of read here.
  final String? fallback;
  ExtractResponse(this.result, this.via, {this.readSeconds, this.fallback});
}

class ExtractError implements Exception {
  final int status;
  final String message;
  ExtractError(this.status, this.message);
  @override
  String toString() => 'ExtractError($status): $message';
}

class VaxExtractor {
  final Uri api;
  final http.Client _http;
  final VaxOcr? _ocr;
  final VaxPdf? _pdf;
  final String engine;

  VaxExtractor._(this.api, this._http, this._ocr, this._pdf, this.engine);

  /// Downloads the models into [cacheDir] if missing and starts the reader. With [deviceRead] false (or if the
  /// reader can't start on this device) every file is uploaded.
  static Future<VaxExtractor> load({
    required Uri api,
    required String cacheDir,
    bool deviceRead = true,
    int? threads,
    http.Client? client,
    String platform = 'flutter',
  }) async {
    final c = client ?? http.Client();
    if (!deviceRead) return VaxExtractor._(api, c, null, null, 'upload');
    try {
      final dir = Directory('$cacheDir/vax_ocr_models')..createSync(recursive: true);
      Future<File> get(String name) async {
        final f = File('${dir.path}/$name');
        if (f.existsSync() && f.lengthSync() > 0) return f;
        final r = await c.get(api.resolve('/ocr-bench/models/$name'));
        if (r.statusCode != 200) throw ExtractError(r.statusCode, 'model $name: HTTP ${r.statusCode}');
        final tmp = File('${f.path}.part')..writeAsBytesSync(r.bodyBytes);
        return tmp.renameSync(f.path);
      }

      final det = await get('det.onnx'), rec = await get('rec.onnx'), keysFile = await get('rec_keys.json');
      final keys = (jsonDecode(keysFile.readAsStringSync()) as List).cast<String>();
      final ocr = await VaxOcr.create(detPath: det.path, recPath: rec.path, keys: keys, threads: threads);
      return VaxExtractor._(api, c, ocr, VaxPdf(ocr), 'vax_ocr/$platform');
    } catch (e) {
      // the app still works: files go to the server
      return VaxExtractor._(api, c, null, null, 'upload (reader failed to start: $e)');
    }
  }

  bool get readsOnDevice => _ocr != null;

  static bool _isPdf(Uint8List b) => b.length > 5 && String.fromCharCodes(b.sublist(0, 5)) == '%PDF-';
  static final _images = RegExp(r'\.(jpe?g|png|webp|bmp)$', caseSensitive: false);

  /// The file read on this device: a document of docs/TOKEN_SPEC.md (words + boxes, no pixels).
  Future<Map<String, Object?>> readOnDevice(Uint8List bytes, String fileName) async {
    final ocr = _ocr!;
    if (_isPdf(bytes)) return (await _pdf!.read(bytes)).toJson(engine: '$engine+pdfium');
    final sw = Stopwatch()..start();
    // OpenCV decodes with EXIF orientation applied (as the server's ImageOps.exif_transpose)
    final bgr = cv.imdecode(bytes, cv.IMREAD_COLOR);
    if (bgr.isEmpty) throw StateError('could not decode $fileName');
    final rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB);
    try {
      final page = await ocr.readPage(Uint8List.fromList(rgb.data), rgb.cols, rgb.rows, channels: 3);
      return {'version': 1, 'kind': 'image', 'engine': engine, 'ocrSeconds': sw.elapsedMicroseconds / 1e6, 'pages': [page.toJson()]};
    } finally {
      bgr.dispose();
      rgb.dispose();
    }
  }

  Future<Map<String, dynamic>> _upload(Uint8List bytes, String fileName, List<String> targets, bool full) async {
    final req = http.MultipartRequest('POST', api.resolve('/api/extract'))
      ..fields['targets'] = targets.join(';')
      ..fields['full'] = '$full'
      ..files.add(http.MultipartFile.fromBytes('file', bytes, filename: fileName));
    final r = await http.Response.fromStream(await _http.send(req));
    final body = _json(r);
    if (r.statusCode != 200) throw ExtractError(r.statusCode, '${body['detail'] ?? 'HTTP ${r.statusCode}'}');
    return body;
  }

  static Map<String, dynamic> _json(http.Response r) {
    try {
      return (jsonDecode(utf8.decode(r.bodyBytes)) as Map).cast<String, dynamic>();
    } catch (_) {
      return {};
    }
  }

  /// Reads [bytes] here (or uploads them) and returns the extraction.
  Future<ExtractResponse> extract(Uint8List bytes, String fileName,
      {List<String> targets = const [], bool full = false}) async {
    final canDevice = readsOnDevice && (_isPdf(bytes) || _images.hasMatch(fileName));
    if (!canDevice) {
      return ExtractResponse(await _upload(bytes, fileName, targets, full), 'upload',
          fallback: readsOnDevice ? 'not readable on this device' : engine);
    }
    Map<String, Object?> doc;
    try {
      doc = await readOnDevice(bytes, fileName);
    } catch (e) {
      return ExtractResponse(await _upload(bytes, fileName, targets, full), 'upload', fallback: 'device: $e');
    }
    final r = await _http.post(api.resolve('/api/extract-tokens'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({'document': doc, 'targets': targets, 'full': full, 'fileName': fileName}));
    if (r.statusCode == 200) {
      return ExtractResponse(_json(r), 'device', readSeconds: (doc['ocrSeconds'] as num?)?.toDouble());
    }
    if (r.statusCode == 422) {
      // the server wants pages read again (a bad text layer, a turned page): let it read the file
      return ExtractResponse(await _upload(bytes, fileName, targets, full), 'upload',
          fallback: 'server asked for another reading');
    }
    final body = _json(r);
    throw ExtractError(r.statusCode, '${body['detail'] ?? 'HTTP ${r.statusCode}'}');
  }

  Future<void> close() async {
    await _ocr?.close();
    _http.close();
  }
}
