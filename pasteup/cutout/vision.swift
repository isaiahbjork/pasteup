// pasteup-vision: subject mask and face boxes with Apple Vision (macOS 14+).
//
//   pasteup-vision <image> <mask.png> <faces.json>
//
// The mask is written at the image's full frame size, not cropped to the subject,
// because pasteup needs to see where the subject meets the frame edge.
// Faces are normalised boxes with a top-left origin: [{"x":..,"y":..,"w":..,"h":..}].
import AppKit
import CoreImage
import Foundation
import Vision

let args = CommandLine.arguments
guard args.count == 4 else {
    FileHandle.standardError.write("usage: pasteup-vision <image> <mask.png> <faces.json>\n".data(using: .utf8)!)
    exit(2)
}
guard let image = CIImage(contentsOf: URL(fileURLWithPath: args[1]), options: [.applyOrientationProperty: true]) else {
    FileHandle.standardError.write("cannot read \(args[1])\n".data(using: .utf8)!)
    exit(2)
}

let handler = VNImageRequestHandler(ciImage: image)
let subject = VNGenerateForegroundInstanceMaskRequest()
let faces = VNDetectFaceRectanglesRequest()

do {
    try handler.perform([subject, faces])
} catch {
    FileHandle.standardError.write("vision failed: \(error)\n".data(using: .utf8)!)
    exit(1)
}

var faceList: [[String: Double]] = []
for f in faces.results ?? [] {
    let b = f.boundingBox  // normalised, bottom-left origin
    faceList.append(["x": b.minX, "y": 1.0 - b.maxY, "w": b.width, "h": b.height, "confidence": Double(f.confidence)])
}
let facesData = try! JSONSerialization.data(withJSONObject: ["faces": faceList], options: [.sortedKeys])
try! facesData.write(to: URL(fileURLWithPath: args[3]))

guard let result = subject.results?.first, !result.allInstances.isEmpty else {
    print("no-subject")
    exit(3)
}

do {
    let buffer = try result.generateScaledMaskForImage(forInstances: result.allInstances, from: handler)
    let mask = CIImage(cvPixelBuffer: buffer)
    let ctx = CIContext()
    try ctx.writePNGRepresentation(
        of: mask, to: URL(fileURLWithPath: args[2]), format: .L8,
        colorSpace: CGColorSpaceCreateDeviceGray())
    print("ok \(result.allInstances.count)")
} catch {
    FileHandle.standardError.write("mask failed: \(error)\n".data(using: .utf8)!)
    exit(1)
}
