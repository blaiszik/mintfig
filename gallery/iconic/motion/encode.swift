// Encodes numbered JPEG frames as an H.264 MP4 with macOS's own encoder.
//   swiftc -O encode.swift -o encode && ./encode <frame-dir> <out.mp4> [fps=60] [megabits=16]
import AVFoundation
import ImageIO

let args = CommandLine.arguments
let folder = URL(fileURLWithPath: args[1]), output = URL(fileURLWithPath: args[2])
let fps = args.count > 3 ? Int32(args[3])! : 60, megabits = args.count > 4 ? Double(args[4])! : 16
let frames = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
    .filter { $0.pathExtension == "jpg" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
func load(_ url: URL) -> CGImage {
    CGImageSourceCreateImageAtIndex(CGImageSourceCreateWithURL(url as CFURL, nil)!, 0, nil)!
}
let first = load(frames[0]), width = first.width, height = first.height
// Written to a temporary folder first: the fast-start pass can leave a scratch copy beside its output.
let work = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
try FileManager.default.createDirectory(at: work, withIntermediateDirectories: true)
let draft = work.appendingPathComponent("film.mp4")
let writer = try AVAssetWriter(outputURL: draft, fileType: .mp4)
writer.shouldOptimizeForNetworkUse = true
let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
    AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height,
    AVVideoColorPropertiesKey: [
        AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
        AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
        AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2],
    AVVideoCompressionPropertiesKey: [
        AVVideoAverageBitRateKey: megabits * 1e6, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
        AVVideoMaxKeyFrameIntervalKey: fps * 2, AVVideoExpectedSourceFrameRateKey: fps]])
input.expectsMediaDataInRealTime = false
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
    kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height])
writer.add(input)
guard writer.startWriting() else { fatalError("\(writer.error!)") }
writer.startSession(atSourceTime: .zero)
// Same space in and out, so pixel values pass through untouched.
for (i, url) in frames.enumerated() {
    autoreleasepool {
        while !input.isReadyForMoreMediaData { usleep(1000) }
        let image = load(url); var buffer: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &buffer)
        CVPixelBufferLockBaseAddress(buffer!, [])
        let context = CGContext(data: CVPixelBufferGetBaseAddress(buffer!), width: width, height: height, bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer!), space: image.colorSpace!,
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        CVPixelBufferUnlockBaseAddress(buffer!, [])
        guard adaptor.append(buffer!, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: fps)) else { fatalError("\(writer.error!)") }
    }
}
input.markAsFinished()
let done = DispatchSemaphore(value: 0)
writer.finishWriting { done.signal() }
done.wait()
guard writer.status == .completed else { fatalError("\(writer.error!)") }
try? FileManager.default.removeItem(at: output)
try FileManager.default.moveItem(at: draft, to: output)
try? FileManager.default.removeItem(at: work)
print("OK  \(output.lastPathComponent)  \(width)x\(height)  \(frames.count) frames at \(fps) fps")
