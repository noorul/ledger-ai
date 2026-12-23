import AppKit
import Foundation
import Vision

// Usage: ocr IMAGE
// Prints one recognised text box per line, tab-separated:
//   left  middle  height  text
// Positions are fractions of the image size, measured from the top-left corner.
// Grouping boxes into rows happens in Python (ledger_ai.ocr.group_rows).
let url = URL(fileURLWithPath: CommandLine.arguments[1])
guard let image = NSImage(contentsOf: url), let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("cannot read image\n", stderr); exit(1)
}
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false
try VNImageRequestHandler(cgImage: cg).perform([request])
for observation in request.results ?? [] {
    guard let text = observation.topCandidates(1).first?.string else { continue }
    let box = observation.boundingBox  // Vision's origin is bottom-left
    let line = String(format: "%.5f\t%.5f\t%.5f\t", box.minX, 1 - box.midY, box.height) + text
    print(line.replacingOccurrences(of: "\n", with: " "))
}
