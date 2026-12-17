// Local OCR of bytes supplied by Hermes. No screen, AX, input, network or display APIs.
// Build: swiftc -O tools/computer_use/elara_ocr.swift -o /absolute/path/elara-ocr
import Foundation
import CoreText
import ImageIO
import Vision

struct Line: Encodable {
    let text: String
    let confidence: Float
    let bounds: [Double]
}

struct Result: Encodable {
    let version = 1
    let width: Int
    let height: Int
    let lines: [Line]
}

enum OCRFailure: Error { case invalidArguments, invalidImage }

func warmupImage() throws -> CGImage {
    guard let context = CGContext(data: nil, width: 640, height: 160, bitsPerComponent: 8,
                                  bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else {
        throw OCRFailure.invalidImage
    }
    context.setFillColor(CGColor(gray: 1, alpha: 1))
    context.fill(CGRect(x: 0, y: 0, width: 640, height: 160))
    let text = NSAttributedString(string: "Elara OCR warmup 123", attributes: [
        NSAttributedString.Key(kCTFontAttributeName as String): CTFontCreateWithName("Helvetica" as CFString, 32, nil)
    ])
    context.textPosition = CGPoint(x: 40, y: 60)
    CTLineDraw(CTLineCreateWithAttributedString(text), context)
    guard let image = context.makeImage() else { throw OCRFailure.invalidImage }
    return image
}

do {
    guard CommandLine.arguments.count == 2 else {
        throw OCRFailure.invalidArguments
    }
    let image: CGImage
    switch CommandLine.arguments[1] {
    case "--warmup":
        image = try warmupImage()
    case "--stdin":
        let data = FileHandle.standardInput.readDataToEndOfFile()
        guard data.count <= 64 * 1024 * 1024,
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let decoded = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw OCRFailure.invalidImage
        }
        image = decoded
    default:
        throw OCRFailure.invalidArguments
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
    let width = Double(image.width), height = Double(image.height)
    let lines = (request.results ?? []).compactMap { observation -> Line? in
        guard let candidate = observation.topCandidates(1).first else { return nil }
        let box = observation.boundingBox
        return Line(text: candidate.string, confidence: candidate.confidence,
                    bounds: [box.minX * width, (1 - box.maxY) * height,
                             box.width * width, box.height * height])
    }
    let result = Result(width: image.width, height: image.height, lines: lines)
    FileHandle.standardOutput.write(try JSONEncoder().encode(result))
    FileHandle.standardOutput.write(Data([10]))
} catch {
    FileHandle.standardError.write(Data("elara-ocr: \(error)\n".utf8))
    exit(1)
}
