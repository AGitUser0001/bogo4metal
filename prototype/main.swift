import Metal
import Foundation
let src = """
#include <metal_stdlib>
using namespace metal;
constant ulong G = 0x9e3779b97f4a7c15UL;
struct Params { ulong seed; ulong base; uint run; uint floor_; };
static inline ulong mix(ulong v) {
  v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9UL;
  v = (v ^ (v >> 27)) * 0x94d049bb133111ebUL;
  return v ^ (v >> 31);
}
static inline uint next(thread uint4 &s) {
  uint r = rotate(s.x + s.w, 7u) + s.x, t = s.y << 9;
  s.z ^= s.x; s.w ^= s.y; s.y ^= s.z; s.x ^= s.w; s.z ^= t; s.w = rotate(s.w, 11u);
  return r;
}
// Same bookkeeping as fastbogo: positions hit by a foreign draw, and fixed points.
#define DRAW(I) { uint v = next(s); while (v < uint(0x100000000UL % (I + 1))) v = next(s); \\
  uint bit = 1u << (v % uint(I + 1)); uint self = 1u << I; \\
  fixed_ += uint(bit == self && (hits & self) == 0); hits |= bit == self ? 0u : bit; }
#define BOUND(I) if (fixed_ + popcount(~hits & ((1u << I) - 1)) <= best) continue;
kernel void bogo(constant Params &p [[buffer(0)]], device atomic_uint *out [[buffer(1)]], uint id [[thread_position_in_grid]]) {
  uint start = id * p.run, best = p.floor_, found = 0;
  ulong z = p.seed + (p.base + start) * G + G;
  ulong b = mix(z);
  for (uint k = 0; k < p.run; k++) {
    ulong a = b; z += G; b = mix(z);
    uint4 s = uint4(uint(a), uint(a >> 32), uint(b), uint(b >> 32));
    uint hits = 0, fixed_ = 0;
    DRAW(24) DRAW(23) DRAW(22) DRAW(21) DRAW(20) DRAW(19) DRAW(18) DRAW(17) DRAW(16) DRAW(15) DRAW(14) DRAW(13)
    BOUND(13)
    DRAW(12) BOUND(12) DRAW(11) BOUND(11) DRAW(10) BOUND(10) DRAW(9) BOUND(9) DRAW(8) BOUND(8) DRAW(7) BOUND(7)
    DRAW(6) DRAW(5) DRAW(4) DRAW(3) DRAW(2) DRAW(1)
    uint score = fixed_ + uint((hits & 1) == 0);
    if (score > best) { best = score; found = (score << 27) | (0x7ffffffu - (start + k)); }
  }
  if (found) atomic_fetch_max_explicit(out, found, memory_order_relaxed);
}
"""
struct Params { var seed: UInt64; var base: UInt64; var run: UInt32; var floor_: UInt32 }
let dev = MTLCreateSystemDefaultDevice()!, queue = dev.makeCommandQueue()!
let pipe = try dev.makeComputePipelineState(function: dev.makeLibrary(source: src, options: nil).makeFunction(name: "bogo")!)
let run = 256
func scan(seed: UInt64, base: UInt64, count: Int, floor: UInt32) -> (UInt32, UInt64) {
  let out = dev.makeBuffer(length: 4, options: .storageModeShared)!
  out.contents().storeBytes(of: 0, as: UInt32.self)
  var p = Params(seed: seed, base: base, run: UInt32(run), floor_: floor)
  let cb = queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe); e.setBytes(&p, length: MemoryLayout<Params>.stride, index: 0); e.setBuffer(out, offset: 0, index: 1)
  e.dispatchThreads(MTLSize(width: count / run, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: pipe.maxTotalThreadsPerThreadgroup, height: 1, depth: 1))
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  if let err = cb.error { fatalError("\(err)") }
  let v = out.contents().load(as: UInt32.self)
  return v == 0 ? (floor, .max) : (v >> 27, base + UInt64(0x7ffffff - (v & 0x7ffffff)))
}
let chunk = 1 << 27
func hunt(seed: UInt64, chunks: Int, floor: UInt32 = 0) -> (UInt32, UInt64) {
  var best = (floor, UInt64.max)
  for c in 0..<chunks { let r = scan(seed: seed, base: UInt64(c * chunk), count: chunk, floor: best.0); if r.0 > best.0 { best = r } }
  return best
}
print(dev.name, "| simd width", pipe.threadExecutionWidth)
for s in [1, 2, 3] as [UInt64] { let r = hunt(seed: s, chunks: 8); print("CHECK seed", s, "count", 8 * chunk, "best", r.0, "index", r.1) }
for f in [12, 13, 14] as [UInt32] {
  for round in 1...2 {
    let n = 160, t = Date(); _ = hunt(seed: 99, chunks: n, floor: f); let dt = Date().timeIntervalSince(t)
    print(String(format: "floor %d round %d: %.2f B/s (%.1fs)", f, round, Double(n * chunk) / dt / 1e9, dt))
  }
}
