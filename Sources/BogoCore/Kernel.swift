/// Metal source for the scan kernel, compiled at runtime so that the separate
/// Metal toolchain download is not required.
///
/// Each thread walks RUN consecutive indices, so neighbouring indices share one
/// SplitMix64 output. An index passes through two stages:
///
/// 1. Screen: draw positions 24...SCREEN_LAST without rejection sampling and
///    bound the final score. `hit` holds every position drawn, `foreign` those
///    drawn by a different position. A position is fixed when it is hit but not
///    foreign, and can still become fixed while it is unhit. Two indices are
///    screened side by side, which keeps the arithmetic units busier.
/// 2. Exact: indices that could beat the current best are recomputed from
///    scratch with rejection sampling. Only this stage reports.
///
/// The 32 lanes of a SIMD group share one pool of survivors and evaluate them
/// 32 at a time, so no lane waits for another to finish a longer queue. This
/// needs full SIMD groups: the dispatch is rounded up to whole threadgroups and
/// indices past the end are dropped before the exact stage.
///
/// Any draw below 25 might need rejection, so the screen also keeps indices
/// whose smallest draw is that low; results stay exact.
enum Kernel {
    /// Fewer than 32 survivors are left over when two more per lane are added.
    static let poolSize = 96

    static let source = """
    #include <metal_stdlib>
    using namespace metal;

    constant ulong G = 0x9e3779b97f4a7c15UL;
    struct Params { ulong seed; ulong base; uint count; uint floor; };

    static inline ulong mix(ulong v) {
      v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9UL;
      v = (v ^ (v >> 27)) * 0x94d049bb133111ebUL;
      return v ^ (v >> 31);
    }
    static inline uint4 state(ulong a, ulong b) {
      return uint4(uint(a), uint(a >> 32), uint(b), uint(b >> 32));
    }
    static inline uint next(thread uint4 &s) {
      uint r = rotate(s.x + s.w, 7u) + s.x, t = s.y << 9;
      s.z ^= s.x; s.w ^= s.y; s.y ^= s.z; s.x ^= s.w; s.z ^= t; s.w = rotate(s.w, 11u);
      return r;
    }

    // bits[m][j] is 1 << (j % m) for j below 2 * m.
    #define B5(m, j) 1u << ((j) % m), 1u << ((j + 1) % m), 1u << ((j + 2) % m), 1u << ((j + 3) % m), 1u << ((j + 4) % m)
    #define B25(m, j) B5(m, j), B5(m, j + 5), B5(m, j + 10), B5(m, j + 15), B5(m, j + 20)
    #define ROW(m) { B25(m, 0), B25(m, 25) }
    constant uint bits[26][50] = {
      ROW(1), ROW(1), ROW(2), ROW(3), ROW(4), ROW(5), ROW(6), ROW(7), ROW(8), ROW(9), ROW(10), ROW(11), ROW(12),
      ROW(13), ROW(14), ROW(15), ROW(16), ROW(17), ROW(18), ROW(19), ROW(20), ROW(21), ROW(22), ROW(23), ROW(24), ROW(25) };

    // 1 << (v % M). Rounding the reciprocal down makes the quotient at most one
    // too small, so the remainder stays below 2 * M and the table absorbs it.
    template <uint M> static inline uint drawBit(uint v) {
      constexpr uint reciprocal = uint(0x100000000UL / M);
      return bits[M][v - mulhi(v, reciprocal) * M];
    }

    template <uint I> static inline void screen(thread uint4 &s, thread uint4 &t, thread uint2 &hit, thread uint2 &foreign, thread uint2 &low) {
      uint2 v = uint2(next(s), next(t));
      uint2 bit = uint2(drawBit<I + 1>(v.x), drawBit<I + 1>(v.y));
      low = min(low, v);
      hit |= bit;
      foreign |= bit & ~(1u << I);
      if constexpr (I > SCREEN_LAST) screen<I - 1>(s, t, hit, foreign, low);
    }

    // Appends the index of every lane that is `alive` to the pool.
    static inline void keep(bool alive, uint index, uint lane, threadgroup uint *pool, thread uint &pooled) {
      uint lanes = uint(ulong(simd_ballot(alive)));
      if (alive) pool[pooled + popcount(lanes & ((1u << lane) - 1))] = index;
      pooled += popcount(lanes);
    }

    // One exact step; gives up as soon as the score cannot exceed `best`.
    template <uint I> static inline uint exact(thread uint4 &s, uint hit, uint foreign, uint best) {
      constexpr uint threshold = uint(0x100000000UL % (I + 1));
      uint v = next(s);
      while (v < threshold) v = next(s);
      uint bit = drawBit<I + 1>(v);
      hit |= bit;
      foreign |= bit & ~(1u << I);
      if constexpr (I <= SCREEN_LAST) {
        if (popcount((hit & ~foreign) | (~hit & ((1u << I) - 1))) <= best) return 0;
      }
      if constexpr (I > 1) return exact<I - 1>(s, hit, foreign, best);
      else return popcount(hit & ~foreign) + uint((hit & 1) == 0);
    }

    kernel void scan(constant Params &p [[buffer(0)]],
                     device atomic_uint *out [[buffer(1)]],
                     threadgroup uint *pools [[threadgroup(0)]],
                     uint id [[thread_position_in_grid]],
                     uint group [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
      threadgroup uint *pool = pools + group * POOL;
      uint start = id * RUN;
      // Another thread's best may tie with a lower index here, so only scores
      // below it can be skipped.
      uint shared = atomic_load_explicit(out, memory_order_relaxed) >> 27;
      uint best = max(p.floor, max(shared, 1u) - 1);
      uint found = 0, pooled = 0;
      ulong z = p.seed + (p.base + start) * G + G;
      ulong c = mix(z);

      for (uint k = 0; k < RUN; k += 2) {
        ulong a = c;
        z += G; ulong b = mix(z);
        z += G; c = mix(z);
        uint4 s = state(a, b), t = state(b, c);
        uint2 hit = 0, foreign = 0, low = ~0u;
        screen<24>(s, t, hit, foreign, low);
        uint2 bound = popcount((hit & ~foreign) | (~hit & ((1u << SCREEN_LAST) - 1)));
        bool2 alive = bound > best || low < 25;
        keep(alive.x, start + k, lane, pool, pooled);
        keep(alive.y, start + k + 1, lane, pool, pooled);

        bool last = k + 2 == RUN;
        while (pooled >= 32 || (last && pooled > 0)) {
          uint take = min(pooled, 32u);
          pooled -= take;
          simdgroup_barrier(mem_flags::mem_threadgroup);
          uint index = pool[pooled + lane];
          simdgroup_barrier(mem_flags::mem_threadgroup);
          if (lane < take && index < p.count) {
            ulong y = p.seed + (p.base + index) * G + G;
            uint4 e = state(mix(y), mix(y + G));
            if (all(e == 0)) e.x = 1;
            uint score = exact<24>(e, 0, 0, best);
            // Lanes do not see indices in order, so later ties still count.
            if (score > best) { best = score - 1; found = max(found, (score << 27) | (0x7ffffffu - index)); }
          }
        }
      }
      if (found) atomic_fetch_max_explicit(out, found, memory_order_relaxed);
    }
    """
}
