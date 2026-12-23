import Foundation
import Vision
import AppKit

// Usage: swift ocr.swift IMAGE — prints recognised text, rebuilt into rows by vertical position.
let url = URL(fileURLWithPath: CommandLine.arguments[1])
guard let image = NSImage(contentsOf: url), let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("cannot read image\n", stderr); exit(1)
}
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false
try VNImageRequestHandler(cgImage: cg).perform([request])
let obs = (request.results ?? []).compactMap { o -> (CGRect, String)? in
    guard let t = o.topCandidates(1).first else { return nil }
    return (o.boundingBox, t.string)
}
// Group boxes whose vertical centres are close into one row, then sort left to right.
var rows: [[(CGRect, String)]] = []
for item in obs.sorted(by: { $0.0.midY > $1.0.midY }) {
    if let last = rows.last?.first, abs(last.0.midY - item.0.midY) < item.0.height * 0.6 {
        rows[rows.count - 1].append(item)
    } else {
        rows.append([item])
    }
}
for row in rows {
    print(row.sorted { $0.0.minX < $1.0.minX }.map { $0.1 }.joined(separator: "   "))
}
