// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "bogo4metal",
    platforms: [.macOS(.v26)],
    targets: [
        .target(name: "BogoCore"),
        .executableTarget(name: "bogo4metal", dependencies: ["BogoCore"]),
        .testTarget(name: "BogoCoreTests", dependencies: ["BogoCore"]),
    ],
    swiftLanguageModes: [.v5]
)
