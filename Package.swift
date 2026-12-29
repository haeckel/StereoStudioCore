// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "StereoStudioCore",
    platforms: [
        .macOS("27.0")
    ],
    products: [
        .library(
            name: "StereoStudioCore",
            targets: ["StereoStudioCore"]
        )
    ],
    targets: [
        .target(
            name: "StereoStudioCore",
            path: "Sources/StereoStudioCore"
        ),
        .testTarget(
            name: "StereoStudioCoreTests",
            dependencies: ["StereoStudioCore"],
            path: "Tests/StereoStudioCoreTests"
        )
    ]
)
