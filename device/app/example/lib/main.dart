// Headless check runner (Windows desktop): reads the raw pixel dumps from
//   python tools/device_tokens.py pixels <folder> --out <pixels>
// with vax_ocr and writes a bundle for
//   python tools/device_tokens.py compare <device_ref> <bundle.json>
//
//   build\windows\x64\runner\Release\vax_ocr_check.exe --pixels <dir> --models <dir> --out <bundle.json> [--threads N] [--only text]
// PDFs (text layer, or rendered + OCR with lib/src/pdf.dart): add --pdfs <folder of .pdf> (--keys <rec_keys.json> without --pixels)
import 'dart:convert';
import 'dart:io';

import 'package:flutter/widgets.dart';
import 'package:vax_ocr/vax_ocr.dart';

Future<void> main(List<String> argv) async {
  WidgetsFlutterBinding.ensureInitialized();
  final args = <String, String>{};
  for (var i = 0; i + 1 < argv.length; i++) {
    if (argv[i].startsWith('--')) args[argv[i].substring(2)] = argv[i + 1];
  }
  final log = File(args['log'] ?? 'vax_ocr_check.log').openWrite();
  void say(String s) {
    stdout.writeln(s);
    log.writeln(s);
  }

  try {
    if (args['files'] != null) {
      await _extractorCheck(args, say);
      await log.close();
      exit(0);
    }
    for (final k in ['models', 'out']) {
      if (!args.containsKey(k)) throw ArgumentError('missing --$k');
    }
    if (args['pixels'] == null && args['pdfs'] == null) throw ArgumentError('missing --pixels or --pdfs');
    final pixDir = Directory(args['pixels'] ?? '.');
    final keys =
        (jsonDecode(File(args['keys'] ?? '${pixDir.path}/rec_keys.json').readAsStringSync()) as List).cast<String>();
    final ocr = await VaxOcr.create(
      detPath: '${args['models']}/PP-OCRv6_det_small.onnx',
      recPath: '${args['models']}/PP-OCRv6_rec_small.onnx',
      keys: keys,
      threads: args['threads'] != null ? int.parse(args['threads']!) : null,
    );
    final names = args['pixels'] == null ? <String>[] : pixDir
        .listSync()
        .whereType<File>()
        .map((f) => f.uri.pathSegments.last)
        .where((n) => n.endsWith('.frames.json'))
        .map((n) => n.substring(0, n.length - '.frames.json'.length))
        .where((n) => args['only'] == null || n.contains(args['only']!))
        .toList()
      ..sort();
    final bundle = <String, Object>{};
    for (final name in names) {
      final frames = (jsonDecode(File('${pixDir.path}/$name.frames.json').readAsStringSync()) as List).cast<List>();
      final pages = <Map<String, Object>>[];
      var total = 0.0;
      for (var i = 0; i < frames.length; i++) {
        final w = frames[i][0] as int, h = frames[i][1] as int;
        final px = File('${pixDir.path}/$name.f$i.rgb').readAsBytesSync();
        final page = await ocr.readPage(px, w, h, channels: 3);
        total += page.times.total;
        say('  page $i: pre ${page.times.pre.round()} ms, det ${page.times.det.round()} ms, rec ${page.times.rec.round()} ms'
            '${page.times.rotated ? ' (rotated)' : ''}');
        pages.add(page.toJson());
      }
      bundle[name] = {'version': 1, 'kind': 'image', 'engine': 'vax_ocr/flutter-windows', 'ocrSeconds': total / 1000, 'pages': pages};
      say('$name: ${pages.fold<int>(0, (a, p) => a + (p['tokens'] as List).length)} tokens, ${(total / 1000).toStringAsFixed(2)} s');
    }
    var nPdf = 0;
    if (args['pdfs'] != null) {
      final reader = VaxPdf(ocr);
      final pdfs = Directory(args['pdfs']!)
          .listSync()
          .whereType<File>()
          .where((f) => f.path.toLowerCase().endsWith('.pdf'))
          .where((f) => args['only'] == null || f.uri.pathSegments.last.contains(args['only']!))
          .toList()
        ..sort((a, b) => a.path.compareTo(b.path));
      for (final f in pdfs) {
        final name = Uri.decodeComponent(f.uri.pathSegments.last);
        final read = await reader.read(f.readAsBytesSync());
        bundle[name] = read.toJson(engine: 'vax_ocr/pdfium-windows');
        nPdf++;
        say('$name: ${read.pages.map((p) => p['source']).join(',')}, '
            '${read.pages.fold<int>(0, (a, p) => a + (p['tokens'] as List).length)} tokens, '
            '${(read.times.total / 1000).toStringAsFixed(2)} s');
      }
    }
    File(args['out']!).writeAsStringSync(jsonEncode(bundle));
    say('${names.length + nPdf} files -> ${args['out']}');
    await ocr.close();
    await log.flush();
    exit(0);
  } catch (e, st) {
    say('ERROR $e\n$st');
    await log.flush();
    exit(1);
  }
}

// The app path, VaxExtractor: models downloaded from the server, real files decoded on the device.
//   vax_ocr_check.exe --files <folder> --list <names.txt> --api http://127.0.0.1:8765 --cache <dir> --out <bundle.json>
//                     [--e2e "a.pdf;b.webp"] [--threads N]
// --out gets the device readings (compare with tools/device_tokens.py), <out>.e2e.json the full extractions.
Future<void> _extractorCheck(Map<String, String> args, void Function(String) say) async {
  final vax = await VaxExtractor.load(
      api: Uri.parse(args['api'] ?? 'http://127.0.0.1:8765'),
      cacheDir: args['cache'] ?? Directory.systemTemp.path,
      threads: args['threads'] != null ? int.parse(args['threads']!) : null,
      platform: 'flutter-windows');
  if (!vax.readsOnDevice) throw StateError('reader did not start: ${vax.engine}');
  final want = args['list'] == null
      ? null
      : File(args['list']!).readAsLinesSync().map((l) => l.trim()).where((l) => l.isNotEmpty).toSet();
  final files = <String, File>{};
  for (final f in Directory(args['files']!).listSync(recursive: true).whereType<File>()) {
    final name = f.uri.pathSegments.last;
    final n = Uri.decodeComponent(name);
    if ((want == null || want.contains(n)) && !files.containsKey(n)) files[n] = f;
  }
  final bundle = <String, Object?>{};
  for (final n in files.keys.toList()..sort()) {
    final sw = Stopwatch()..start();
    try {
      bundle[n] = await vax.readOnDevice(files[n]!.readAsBytesSync(), n);
      say('$n: ${(sw.elapsedMilliseconds / 1000).toStringAsFixed(2)} s');
    } catch (e) {
      say('$n: ERROR $e');
    }
  }
  File(args['out']!).writeAsStringSync(jsonEncode(bundle));
  say('${bundle.length} files -> ${args['out']}');
  if (args['e2e'] == null) return;
  const targets = ['Rabies', 'DHLPP / FVRCP', 'Bordetella', 'Parvo', 'Canine Influenza'];
  final e2e = <String, Object?>{};
  for (final n in args['e2e']!.split(';')) {
    try {
      final r = await vax.extract(files[n]!.readAsBytesSync(), n, targets: targets);
      e2e[n] = {'via': r.via, 'fallback': r.fallback, 'readSeconds': r.readSeconds, 'result': r.result};
      say('e2e $n: via ${r.via}${r.fallback != null ? ' (${r.fallback})' : ''}');
    } catch (e) {
      e2e[n] = {'error': '$e'};
      say('e2e $n: ERROR $e');
    }
  }
  File('${args['out']}.e2e.json').writeAsStringSync(jsonEncode(e2e));
  await vax.close();
}
