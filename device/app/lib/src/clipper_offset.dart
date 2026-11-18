// Polygon offset with round joins for one closed polygon: Clipper 6.4.2's ClipperOffset (the version pyclipper
// wraps on the server), ported from clipper-lib's JavaScript (Boost Software License 1.0, (c) Angus Johnson).
//
// Only what RapidOCR's unclip uses: AddPath(jtRound, etClosedPolygon) on integer points, then Execute(delta > 0).
// Clipper's final union pass is left out: it only reorders points and drops redundant ones, and the caller
// takes cv.minAreaRect of the result, which depends only on the convex hull of the points.
import 'dart:math' as math;

const double _twoPi = 6.28318530717959;
const double _arcTolerance = 0.25;

/// Clipper's Round: half away from zero.
int clipperRound(double v) => v < 0 ? -((-v + 0.5).floor()) : (v + 0.5).floor();

double _area(List<(int, int)> p) {
  if (p.length < 3) return 0;
  double a = 0;
  for (int i = 0, j = p.length - 1; i < p.length; j = i++) {
    a += (p[j].$1 + p[i].$1).toDouble() * (p[j].$2 - p[i].$2);
  }
  return -a * 0.5;
}

/// Offsets `path` (integer points; the server truncates float corners to integers first) outwards by `delta`.
List<(int, int)> offsetRoundClosed(List<(int, int)> path, double delta) {
  // AddPath: strip a closing duplicate and consecutive duplicates
  var highI = path.length - 1;
  if (highI < 0) return const [];
  while (highI > 0 && path[0] == path[highI]) {
    highI--;
  }
  final src = <(int, int)>[path[0]];
  for (var i = 1; i <= highI; i++) {
    if (src.last != path[i]) src.add(path[i]);
  }
  if (src.length < 3) return const [];
  // FixOrientations: a single closed polygon is reversed when its orientation is negative
  final poly = _area(src) >= 0 ? src : src.reversed.toList();

  if (delta.abs() < 1e-20) return poly;
  final y = _arcTolerance > delta.abs() * _arcTolerance ? delta.abs() * _arcTolerance : _arcTolerance;
  final steps = 3.14159265358979 / math.acos(1 - y / delta.abs());
  var sinStep = math.sin(_twoPi / steps);
  final cosStep = math.cos(_twoPi / steps);
  final stepsPerRad = steps / _twoPi;
  if (delta < 0) sinStep = -sinStep;

  final len = poly.length;
  final nx = List<double>.filled(len, 0), ny = List<double>.filled(len, 0);
  for (var j = 0; j < len; j++) {
    final a = poly[j], b = poly[(j + 1) % len];
    final dx = (b.$1 - a.$1).toDouble(), dy = (b.$2 - a.$2).toDouble();
    if (dx == 0 && dy == 0) continue;
    final f = 1 / math.sqrt(dx * dx + dy * dy);
    nx[j] = dy * f;
    ny[j] = -dx * f;
  }

  final out = <(int, int)>[];
  void push(double x, double y) => out.add((clipperRound(x), clipperRound(y)));

  var k = len - 1;
  for (var j = 0; j < len; j++) {
    final px = poly[j].$1.toDouble(), py = poly[j].$2.toDouble();
    var sinA = nx[k] * ny[j] - nx[j] * ny[k];
    var handled = false;
    if ((sinA * delta).abs() < 1.0) {
      final cosA = nx[k] * nx[j] + ny[j] * ny[k];
      if (cosA > 0) {
        push(px + nx[k] * delta, py + ny[k] * delta);
        handled = true; // k stays
      }
    } else if (sinA > 1) {
      sinA = 1.0;
    } else if (sinA < -1) {
      sinA = -1.0;
    }
    if (handled) continue;
    if (sinA * delta < 0) {
      push(px + nx[k] * delta, py + ny[k] * delta);
      out.add(poly[j]);
      push(px + nx[j] * delta, py + ny[j] * delta);
    } else {
      // DoRound
      final a = math.atan2(sinA, nx[k] * nx[j] + ny[k] * ny[j]);
      final n = math.max(clipperRound(stepsPerRad * a.abs()), 1);
      var x = nx[k], yy = ny[k];
      for (var i = 0; i < n; i++) {
        push(px + x * delta, py + yy * delta);
        final x2 = x;
        x = x * cosStep - sinStep * yy;
        yy = x2 * sinStep + yy * cosStep;
      }
      push(px + nx[j] * delta, py + ny[j] * delta);
    }
    k = j;
  }
  return out;
}
