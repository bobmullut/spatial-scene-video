// Helper for src/spatial.py with two jobs:
//   spatial-render decode photo target   reads a photo in any format macOS knows
//   spatial-render render job.json       renders a splat scene along the camera positions to a video

import AVFoundation
import CoreVideo
import Foundation
import ImageIO
import Metal
import RealityKit
import VideoToolbox

struct Job: Decodable {
    let scene: String
    let output: String
    let width: Int
    let height: Int
    let timescale: Int  // frames per second = timescale / frameTicks, such as 24000 / 1001
    let frameTicks: Int
    let format: String  // "mp4" (HEVC), "h264" or "prores"
    let focal: Float  // focal length in output pixels
    let poses: [[Float]]  // 12 values per frame: camera -> world, 3 x 4, row by row, OpenCV axes
}

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ text: String) { description = text }
}

// MARK: - Photo

/// Detects incomplete downloads, which ImageIO silently pads with a flat color.
func isCutOff(_ file: Data, _ source: CGImageSource, _ index: Int) -> Bool {
    func last(_ bytes: [UInt8]) -> Int {
        file.range(of: Data(bytes), options: .backwards)?.lowerBound ?? -1
    }
    switch CGImageSourceGetType(source) as String? {
    case "public.png":
        return last(Array("IEND".utf8)) < 0
    case "public.jpeg":
        // The status is also wrong for some complete JPEGs, so look for the end marker (FFD9)
        // after the last scan (FFDA).
        return CGImageSourceGetStatusAtIndex(source, index) != .statusComplete
            && last([0xFF, 0xD9]) < last([0xFF, 0xDA])
    default:
        return false
    }
}

/// Writes the photo upright as 8-bit sRGB: a JSON line with its size, then the RGBA values.
func decode(_ path: String, to target: String) throws {
    let file = try Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe)
    guard let source = CGImageSourceCreateWithData(file as CFData, nil),
        CGImageSourceGetCount(source) > 0
    else { throw Failure("not a readable image") }
    let index = CGImageSourceGetPrimaryImageIndex(source)
    let options: [CFString: Any] = [
        kCGImageSourceShouldCacheImmediately: true,
        kCGImageSourceDecodeRequest: kCGImageSourceDecodeToSDR,
    ]
    guard let image = CGImageSourceCreateImageAtIndex(source, index, options as CFDictionary) else {
        throw Failure("not a readable image")
    }
    guard image.dataProvider?.data != nil, !isCutOff(file, source, index) else {
        throw Failure("the image is incomplete or damaged")
    }

    let info = CGImageSourceCopyPropertiesAtIndex(source, index, nil) as? [CFString: Any] ?? [:]
    let orientation = info[kCGImagePropertyOrientation] as? Int ?? 1
    let (w, h) = (CGFloat(image.width), CGFloat(image.height))
    let upright: CGAffineTransform =
        switch orientation {  // EXIF values 2 to 8: mirrored and/or rotated
        case 2: .init(a: -1, b: 0, c: 0, d: 1, tx: w, ty: 0)
        case 3: .init(a: -1, b: 0, c: 0, d: -1, tx: w, ty: h)
        case 4: .init(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: h)
        case 5: .init(a: 0, b: -1, c: -1, d: 0, tx: h, ty: w)
        case 6: .init(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: w)
        case 7: .init(a: 0, b: 1, c: 1, d: 0, tx: 0, ty: 0)
        case 8: .init(a: 0, b: 1, c: -1, d: 0, tx: h, ty: 0)
        default: .identity
        }
    let swapped = (5...8).contains(orientation)
    let (width, height) = swapped ? (image.height, image.width) : (image.width, image.height)
    guard
        let context = CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
    else { throw Failure("not enough memory for \(width)x\(height)") }
    context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))  // behind transparency
    context.fill(CGRect(x: 0, y: 0, width: width, height: height))
    context.interpolationQuality = .none
    context.concatenate(upright)
    context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))

    let exif = info[kCGImagePropertyExifDictionary] as? [CFString: Any] ?? [:]
    let header: [String: Any] = [
        "width": width, "height": height,
        "focal35": exif[kCGImagePropertyExifFocalLenIn35mmFilm] as? Double ?? 0,
        "focal": exif[kCGImagePropertyExifFocalLength] as? Double ?? 0,
    ]
    var data = try JSONSerialization.data(withJSONObject: header) + Data([10])
    data.append(Data(bytesNoCopy: context.data!, count: width * height * 4, deallocator: .none))
    try data.write(to: URL(fileURLWithPath: target))
}

// MARK: - Scene

@MainActor
func loadSplats(_ path: String) throws -> Entity {
    let raw = try Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe)
    guard let newline = raw.firstIndex(of: 10) else { throw Failure("the scene file is damaged") }
    let stride = 14
    let count = (raw.count - newline - 1) / (stride * 4)
    var values = [Float](repeating: 0, count: count * stride)
    _ = values.withUnsafeMutableBytes { raw.copyBytes(to: $0, from: (newline + 1)..<raw.count) }

    func buffer(_ width: Int, _ fill: (Int, UnsafeMutablePointer<Float>) -> Void) throws
        -> LowLevelBuffer
    {
        let result = try LowLevelBuffer(descriptor: .init(capacity: count * width * 4))
        result.replaceUnsafeMutableBytes { bytes in
            let target = bytes.bindMemory(to: Float.self).baseAddress!
            for i in 0..<count { fill(i * stride, target + i * width) }
        }
        result.bytesUsed = count * width * 4
        return result
    }

    let position = try buffer(3) { i, out in for k in 0..<3 { out[k] = values[i + k] } }
    let scale = try buffer(3) { i, out in for k in 0..<3 { out[k] = values[i + 3 + k] } }
    // RealityKit expects quaternions as w, x, y, z.
    let rotation = try buffer(4) { i, out in
        out[0] = values[i + 9]
        for k in 0..<3 { out[k + 1] = values[i + 6 + k] }
    }
    let opacity = try buffer(1) { i, out in out[0] = values[i + 10] }
    let band0: Float = 0.28209479177387814
    let color = try buffer(3) { i, out in
        for k in 0..<3 { out[k] = (values[i + 11 + k] - 0.5) / band0 }
    }

    let resource = GaussianSplatResource(
        try .init(
            count: count,
            position: .init(buffer: position, format: .float3, stride: 12, offset: 0),
            scale: .init(buffer: scale, format: .float3, stride: 12, offset: 0),
            rotation: .init(buffer: rotation, format: .float4, stride: 16, offset: 0),
            opacity: .init(buffer: opacity, format: .float, stride: 4, offset: 0),
            sphericalHarmonics: (
                .init(buffer: color, format: .float3, stride: 12, offset: 0), .zero
            )))
    resource.scaleActivation = .identity
    resource.opacityActivation = .identity
    resource.projectionMode = .perspective
    resource.sortingMode = .depth
    resource.colorSpace = CGColorSpace(name: CGColorSpace.linearSRGB)!

    let entity = Entity()
    entity.components.set(GaussianSplatComponent(resource))
    // OpenCV (y down, z forward) -> RealityKit (y up, z backward)
    entity.orientation = simd_quatf(angle: .pi, axis: [1, 0, 0])
    return entity
}

func cameraMatrix(_ p: [Float]) -> float4x4 {
    // F * M * F with F = diag(1, -1, -1)
    float4x4(
        SIMD4(p[0], -p[4], -p[8], 0),
        SIMD4(-p[1], p[5], p[9], 0),
        SIMD4(-p[2], p[6], p[10], 0),
        SIMD4(p[3], -p[7], -p[11], 1))
}

// MARK: - Video

func writerSettings(_ job: Job) -> [String: Any] {
    var settings: [String: Any] = [
        AVVideoWidthKey: job.width,
        AVVideoHeightKey: job.height,
        AVVideoColorPropertiesKey: [
            AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
            AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
            AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
        ],
    ]
    if job.format == "prores" {
        settings[AVVideoCodecKey] = AVVideoCodecType.proRes422HQ
    } else {
        let fps = Double(job.timescale) / Double(job.frameTicks)
        let h264 = job.format == "h264"
        settings[AVVideoCodecKey] = h264 ? AVVideoCodecType.h264 : AVVideoCodecType.hevc
        settings[AVVideoCompressionPropertiesKey] = [
            AVVideoQualityKey: 0.75,
            AVVideoExpectedSourceFrameRateKey: fps,
            AVVideoMaxKeyFrameIntervalKey: Int(fps.rounded()),
            AVVideoProfileLevelKey: h264
                ? AVVideoProfileLevelH264HighAutoLevel
                : kVTProfileLevel_HEVC_Main10_AutoLevel as String,
        ]
    }
    return settings
}

// Converts linear half floats to 16-bit sRGB. Where the camera looks behind a subject, alpha is
// below 1. These gaps are filled from the mipmaps, that is, with the surrounding colors.
let encodeSource = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void encode(texture2d<float> source [[texture(0)]],
                       texture2d<float, access::write> target [[texture(1)]],
                       uint2 p [[thread_position_in_grid]]) {
        constexpr sampler smooth(filter::linear, mip_filter::nearest, address::clamp_to_edge);
        float2 uv = (float2(p) + 0.5) / float2(target.get_width(), target.get_height());
        float4 sum = source.read(p);
        for (uint i = 1; i < source.get_num_mip_levels() && sum.a < 0.998; i++) {
            sum += (1.0 - sum.a) * source.sample(smooth, uv, level(i));
        }
        float3 c = saturate(sum.rgb / max(sum.a, 0.001));
        c = select(1.055 * pow(c, 1.0 / 2.4) - 0.055, 12.92 * c, c <= 0.0031308);
        target.write(float4(c, 1.0), p);
    }
    """

@MainActor
func render(_ job: Job) async throws {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw Failure("no GPU found")
    }
    let library = try await device.makeLibrary(source: encodeSource, options: nil)
    let pipeline = try await device.makeComputePipelineState(
        function: library.makeFunction(name: "encode")!)

    // Scene and camera
    let camera = Entity()
    camera.components.set(
        PerspectiveCameraComponent(
            near: 0.01, far: 100_000,
            fieldOfViewInDegrees: 2 * atan(Float(job.height) / 2 / job.focal) * 180 / .pi,
            fieldOfViewOrientation: .vertical))
    let renderer = try RealityRenderer()
    renderer.entities.append(contentsOf: [try loadSplats(job.scene), camera])
    renderer.activeCamera = camera
    renderer.cameraSettings.isToneMappingEnabled = false
    renderer.cameraSettings.colorBackground = .color(CGColor(red: 0, green: 0, blue: 0, alpha: 0))

    let descriptor = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .rgba16Float, width: job.width, height: job.height, mipmapped: false)
    descriptor.usage = [.renderTarget, .shaderRead]
    descriptor.storageMode = .private
    guard let frame = device.makeTexture(descriptor: descriptor) else {
        throw Failure("not enough graphics memory for \(job.width)x\(job.height)")
    }
    let pyramidDescriptor = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .rgba16Float, width: job.width, height: job.height, mipmapped: true)
    pyramidDescriptor.usage = .shaderRead
    pyramidDescriptor.storageMode = .private
    guard let pyramid = device.makeTexture(descriptor: pyramidDescriptor) else {
        throw Failure("not enough graphics memory for \(job.width)x\(job.height)")
    }
    let average = device.makeBuffer(length: 256, options: .storageModeShared)!
    let output = try RealityRenderer.CameraOutput(.singleProjection(colorTexture: frame))

    func draw(_ pose: [Float]) async throws {
        camera.setTransformMatrix(cameraMatrix(pose), relativeTo: nil)
        try await withCheckedThrowingContinuation { (done: CheckedContinuation<Void, Error>) in
            do {
                try renderer.updateAndRender(
                    deltaTime: Double(job.frameTicks) / Double(job.timescale), cameraOutput: output,
                    onComplete: { _ in done.resume() })
            } catch { done.resume(throwing: error) }
        }
    }

    // Output file
    let url = URL(fileURLWithPath: job.output)
    let writer = try AVAssetWriter(outputURL: url, fileType: job.format == "prores" ? .mov : .mp4)
    let input = AVAssetWriterInput(mediaType: .video, outputSettings: writerSettings(job))
    input.expectsMediaDataInRealTime = false
    // Without this, 23.976 frames per second would be rounded to 24.
    input.mediaTimeScale = CMTimeScale(job.timescale)
    writer.movieTimeScale = CMTimeScale(job.timescale)
    let adaptor = AVAssetWriterInputPixelBufferAdaptor(
        assetWriterInput: input,
        sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_64RGBALE,
            kCVPixelBufferWidthKey as String: job.width,
            kCVPixelBufferHeightKey as String: job.height,
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ])
    writer.add(input)
    guard writer.startWriting(), let pool = adaptor.pixelBufferPool else {
        throw writer.error ?? Failure("cannot create the video file")
    }
    writer.startSession(atSourceTime: .zero)
    var cache: CVMetalTextureCache?
    CVMetalTextureCacheCreate(nil, nil, device, nil, &cache)

    // RealityKit needs the first few frames to build and sort the splats.
    for _ in 0..<8 { try await draw(job.poses[0]) }

    for (index, pose) in job.poses.enumerated() {
        try await draw(pose)

        var buffer: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer)
        guard let buffer else { throw Failure("no pixel buffer available") }
        for (key, value) in [
            (kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2),
            (kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_sRGB),
            (kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2),
        ] { CVBufferSetAttachment(buffer, key, value, .shouldPropagate) }
        var wrapped: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(
            nil, cache!, buffer, nil, .rgba16Unorm, job.width, job.height, 0, &wrapped)
        guard let wrapped, let target = CVMetalTextureGetTexture(wrapped),
            let commands = queue.makeCommandBuffer(),
            let copy = commands.makeBlitCommandEncoder()
        else { throw Failure("cannot convert frame \(index)") }
        copy.copy(
            from: frame, sourceSlice: 0, sourceLevel: 0, to: pyramid, destinationSlice: 0,
            destinationLevel: 0, sliceCount: 1, levelCount: 1)
        copy.generateMipmaps(for: pyramid)
        // The last mipmap is a single pixel, the average of the frame.
        copy.copy(
            from: pyramid, sourceSlice: 0, sourceLevel: pyramid.mipmapLevelCount - 1,
            sourceOrigin: MTLOrigin(), sourceSize: MTLSize(width: 1, height: 1, depth: 1),
            to: average, destinationOffset: 0, destinationBytesPerRow: 256,
            destinationBytesPerImage: 256)
        copy.endEncoding()
        guard let encoder = commands.makeComputeCommandEncoder()
        else { throw Failure("cannot convert frame \(index)") }
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(pyramid, index: 0)
        encoder.setTexture(target, index: 1)
        encoder.dispatchThreads(
            MTLSize(width: job.width, height: job.height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        encoder.endEncoding()
        commands.commit()
        await commands.completed()
        // RealityKit leaves frames empty that are too large, without reporting an error.
        guard average.contents().load(fromByteOffset: 6, as: Float16.self) > 0.01 else {
            throw Failure("the video would be black. Try a smaller --size")
        }

        while !input.isReadyForMoreMediaData {
            if writer.status != .writing { throw writer.error ?? Failure("writing stopped") }
            try await Task.sleep(for: .milliseconds(2))
        }
        let time = CMTime(
            value: CMTimeValue(index * job.frameTicks), timescale: CMTimeScale(job.timescale))
        guard adaptor.append(buffer, withPresentationTime: time) else {
            throw writer.error ?? Failure("cannot write frame \(index)")
        }
        print("\(index + 1)/\(job.poses.count)")
        fflush(stdout)
    }

    input.markAsFinished()
    writer.endSession(
        atSourceTime: CMTime(
            value: CMTimeValue(job.poses.count * job.frameTicks),
            timescale: CMTimeScale(job.timescale)))
    await writer.finishWriting()
    if writer.status != .completed { throw writer.error ?? Failure("the video is incomplete") }
}

do {
    let arguments = CommandLine.arguments
    switch (arguments.dropFirst().first, arguments.count) {
    case ("decode", 4):
        try decode(arguments[2], to: arguments[3])
    case ("render", 3):
        let data = try Data(contentsOf: URL(fileURLWithPath: arguments[2]))
        try await render(try JSONDecoder().decode(Job.self, from: data))
    default:
        throw Failure("usage: spatial-render decode photo target | spatial-render render job.json")
    }
} catch {
    let text = (error as? Failure)?.description ?? error.localizedDescription
    FileHandle.standardError.write(Data("\(text)\n".utf8))
    exit(1)
}
