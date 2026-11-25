//! Product quantization (Jégou, Douze and Schmid 2011). A vector of width `d` is split into `m`
//! subvectors of width `d / m`; each is replaced by the index of its nearest centroid in that
//! subspace's codebook of `2^nbits` centroids. The squared distance from a query to a coded vector
//! is estimated asymmetrically (ADC): the query stays exact, and the distance is the sum, over the
//! subspaces, of a lookup table of query-to-centroid distances.

const std = @import("std");
const kmeans = @import("kmeans.zig");

pub const Error = kmeans.Error || error{ InvalidShape, BitsOutOfRange, InvalidCode };

pub const Codebook = struct {
    d: usize,
    m: usize,
    nbits: u8,
    /// `m * ksub * dsub` floats: subspace, then centroid, then component.
    centroids: []f32,

    /// `2^nbits`, or 0 when `nbits` is too large to shift by.
    pub fn ksub(cb: Codebook) usize {
        return std.math.shl(usize, 1, cb.nbits);
    }

    pub fn dsub(cb: Codebook) usize {
        return if (cb.m == 0) 0 else cb.d / cb.m;
    }

    pub fn deinit(cb: Codebook, gpa: std.mem.Allocator) void {
        gpa.free(cb.centroids);
    }

    pub fn validate(cb: Codebook) Error!void {
        if (cb.nbits == 0 or cb.nbits > 8) return error.BitsOutOfRange;
        if (cb.m == 0 or cb.d == 0 or cb.d % cb.m != 0) return error.InvalidShape;
        const expected = std.math.mul(usize, cb.ksub(), cb.d) catch return error.InvalidShape;
        if (cb.centroids.len != expected) return error.InvalidShape;
    }

    fn sub(cb: Codebook, j: usize) []const f32 {
        const w = cb.ksub() * cb.dsub();
        return cb.centroids[j * w ..][0..w];
    }

    pub fn checkCode(cb: Codebook, code: []const u8) Error!void {
        if (code.len != cb.m) return error.DimensionMismatch;
        const k = cb.ksub();
        for (code) |c| if (c >= k) return error.InvalidCode;
    }

    /// Writes the `m` centroid indices of `x` into `out`.
    pub fn encode(cb: Codebook, x: []const f32, out: []u8) Error!void {
        try cb.validate();
        if (x.len != cb.d or out.len != cb.m) return error.DimensionMismatch;
        try kmeans.checkFinite(x);
        const s = cb.dsub();
        for (0..cb.m) |j| out[j] = @intCast(kmeans.nearest(cb.sub(j), x[j * s ..][0..s]).index);
    }

    /// The ADC table for query `q`: `m * ksub` squared distances.
    pub fn table(cb: Codebook, q: []const f32, out: []f32) Error!void {
        try cb.validate();
        const tab_len = std.math.mul(usize, cb.m, cb.ksub()) catch return error.InvalidShape;
        if (q.len != cb.d or out.len != tab_len) return error.DimensionMismatch;
        try kmeans.checkFinite(q);
        const s = cb.dsub();
        const ksub_n = cb.ksub();
        for (0..cb.m) |j| {
            const c = cb.sub(j);
            const row = out[j * ksub_n ..][0..ksub_n];
            const qsub = q[j * s ..][0..s];
            for (0..ksub_n) |k| row[k] = @floatCast(kmeans.dist2(c[k * s ..][0..s], qsub));
        }
    }

    /// Fast ADC distance assuming `cb` is valid, `tab.len == cb.m * cb.ksub()`,
    /// `code.len == cb.m`, and every `code[j] < cb.ksub()`.
    pub fn adcUnchecked(cb: Codebook, tab: []const f32, code: []const u8) f32 {
        const ksub_n = cb.ksub();
        const m = cb.m;
        std.debug.assert(code.len == m);
        std.debug.assert(tab.len == m * ksub_n);
        var s0: f32 = 0;
        var s1: f32 = 0;
        var s2: f32 = 0;
        var s3: f32 = 0;
        var j: usize = 0;
        var tab_off: usize = 0;
        while (j + 4 <= m) : (j += 4) {
            s0 += tab[tab_off + code[j]];
            tab_off += ksub_n;
            s1 += tab[tab_off + code[j + 1]];
            tab_off += ksub_n;
            s2 += tab[tab_off + code[j + 2]];
            tab_off += ksub_n;
            s3 += tab[tab_off + code[j + 3]];
            tab_off += ksub_n;
        }
        var s = (s0 + s1) + (s2 + s3);
        while (j < m) : (j += 1) {
            s += tab[tab_off + code[j]];
            tab_off += ksub_n;
        }
        return s;
    }

    /// The ADC distance of `code` from a table written by `table`.
    pub fn adc(cb: Codebook, tab: []const f32, code: []const u8) Error!f32 {
        try cb.validate();
        const tab_len = std.math.mul(usize, cb.m, cb.ksub()) catch return error.InvalidShape;
        if (tab.len != tab_len) return error.DimensionMismatch;
        try cb.checkCode(code);
        return cb.adcUnchecked(tab, code);
    }

    /// Writes the reconstruction of `code`.
    pub fn decode(cb: Codebook, code: []const u8, out: []f32) Error!void {
        try cb.validate();
        if (out.len != cb.d) return error.DimensionMismatch;
        try cb.checkCode(code);
        const s = cb.dsub();
        for (code, 0..) |c, j| @memcpy(out[j * s ..][0..s], cb.sub(j)[@as(usize, c) * s ..][0..s]);
    }
};

/// Copies given centroids into a codebook.
pub fn fromCentroids(gpa: std.mem.Allocator, d: usize, m: usize, nbits: u8, centroids: []const f32) Error!Codebook {
    if (m == 0 or d == 0 or d % m != 0) return error.InvalidShape;
    if (nbits == 0 or nbits > 8) return error.BitsOutOfRange;
    if (centroids.len != std.math.mul(usize, @as(usize, 1) << @intCast(nbits), d) catch return error.InvalidShape) return error.InvalidShape;
    try kmeans.checkFinite(centroids);
    return .{ .d = d, .m = m, .nbits = nbits, .centroids = try gpa.dupe(f32, centroids) };
}

/// Trains one codebook per subspace with k-means (subspace `j` seeded with `splitmix64(seed, j)`).
pub fn train(gpa: std.mem.Allocator, data: []const f32, d: usize, m: usize, nbits: u8, iters: usize, seed: u64) Error!Codebook {
    if (m == 0 or d == 0 or d % m != 0 or data.len % d != 0) return error.InvalidShape;
    if (nbits == 0 or nbits > 8) return error.BitsOutOfRange;
    const n = data.len / d;
    const s = d / m;
    const k = @as(usize, 1) << @intCast(nbits);
    if (n < k) return error.TooFewPoints;
    try kmeans.checkFinite(data);
    const cents_len = std.math.mul(usize, k, d) catch return error.InvalidShape;
    const sub_len = std.math.mul(usize, n, s) catch return error.InvalidShape;
    const cents = try gpa.alloc(f32, cents_len);
    errdefer gpa.free(cents);
    const subdata = try gpa.alloc(f32, sub_len);
    defer gpa.free(subdata);
    const sub_cents_len = k * s;
    for (0..m) |j| {
        for (0..n) |i| @memcpy(subdata[i * s ..][0..s], data[i * d + j * s ..][0..s]);
        _ = try kmeans.train(gpa, subdata, s, k, iters, kmeans.splitmix64(seed, j), cents[j * sub_cents_len ..][0..sub_cents_len]);
    }
    return .{ .d = d, .m = m, .nbits = nbits, .centroids = cents };
}

test "encode, decode and ADC agree" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(2);
    const r = prng.random();
    const n = 400;
    const d = 16;
    var data: [n * d]f32 = undefined;
    for (&data) |*x| x.* = r.floatNorm(f32);
    const cb = try train(gpa, &data, d, 4, 4, 10, 1);
    defer cb.deinit(gpa);
    var code: [4]u8 = undefined;
    var rec: [d]f32 = undefined;
    var tab: [4 * 16]f32 = undefined;
    try cb.encode(data[0..d], &code);
    try cb.decode(&code, &rec);
    try cb.table(data[d .. 2 * d], &tab);
    // ADC equals the exact distance from the query to the reconstruction.
    try std.testing.expectApproxEqRel(@as(f32, @floatCast(kmeans.dist2(&rec, data[d .. 2 * d]))), try cb.adc(&tab, &code), 1e-5);
    // The reconstruction is closer than the zero vector, on average.
    var err: f64 = 0;
    var base: f64 = 0;
    for (0..n) |i| {
        try cb.encode(data[i * d ..][0..d], &code);
        try cb.decode(&code, &rec);
        err += kmeans.dist2(&rec, data[i * d ..][0..d]);
        for (data[i * d ..][0..d]) |x| base += @as(f64, x) * x;
    }
    try std.testing.expect(err < 0.6 * base);
}

test "fromCentroids rejects zero width" {
    try std.testing.expectError(error.InvalidShape, fromCentroids(std.testing.allocator, 0, 1, 1, &.{}));
    try std.testing.expectError(error.InvalidShape, fromCentroids(std.testing.allocator, 0, 3, 2, &.{}));
}

test "encode, table, adc and decode reject bad lengths and codes" {
    const gpa = std.testing.allocator;
    // d = 2, m = 2, nbits = 1: two centroids per one-wide subspace.
    const cb = try fromCentroids(gpa, 2, 2, 1, &.{ 0, 1, 2, 3 });
    defer cb.deinit(gpa);
    var code: [2]u8 = undefined;
    var tab: [4]f32 = undefined;
    var rec: [2]f32 = undefined;
    try std.testing.expectError(error.DimensionMismatch, cb.encode(&.{1}, &code));
    try std.testing.expectError(error.DimensionMismatch, cb.encode(&.{ 1, 2 }, code[0..1]));
    try std.testing.expectError(error.DimensionMismatch, cb.table(&.{ 1, 2 }, tab[0..3]));
    try cb.table(&.{ 1, 2 }, &tab);
    try std.testing.expectError(error.DimensionMismatch, cb.adc(tab[0..2], &.{ 0, 0 }));
    try std.testing.expectError(error.DimensionMismatch, cb.adc(&tab, &.{0}));
    try std.testing.expectError(error.InvalidCode, cb.adc(&tab, &.{ 0, 2 }));
    try std.testing.expectError(error.InvalidCode, cb.adc(&tab, &.{ 255, 0 }));
    try std.testing.expectError(error.InvalidCode, cb.decode(&.{ 0, 2 }, &rec));
    try std.testing.expectError(error.DimensionMismatch, cb.decode(&.{ 0, 1 }, rec[0..1]));
    try cb.decode(&.{ 1, 0 }, &rec);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2 }, &rec);
}

test "a hand-built codebook with an invalid shape is rejected" {
    var cents = [_]f32{ 0, 1 };
    var code: [1]u8 = undefined;
    const zero_m: Codebook = .{ .d = 2, .m = 0, .nbits = 1, .centroids = &cents };
    try std.testing.expectError(error.InvalidShape, zero_m.encode(&.{ 0, 0 }, &code));
    const wide: Codebook = .{ .d = 1, .m = 1, .nbits = 200, .centroids = &cents };
    try std.testing.expectError(error.BitsOutOfRange, wide.encode(&.{0}, &code));
    const short: Codebook = .{ .d = 2, .m = 1, .nbits = 1, .centroids = &cents };
    try std.testing.expectError(error.InvalidShape, short.encode(&.{ 0, 0 }, &code));
}

fn trainAlloc(gpa: std.mem.Allocator, data: []const f32) !void {
    const cb = try train(gpa, data, 4, 2, 1, 3, 5);
    defer cb.deinit(gpa);
    const copy = try fromCentroids(gpa, cb.d, cb.m, cb.nbits, cb.centroids);
    copy.deinit(gpa);
}

test "train and fromCentroids free everything on allocation failure" {
    var data: [8 * 4]f32 = undefined;
    for (&data, 0..) |*x, i| x.* = @floatFromInt(i % 7);
    try std.testing.checkAllAllocationFailures(std.testing.allocator, trainAlloc, .{@as([]const f32, &data)});
}

test "validate rejects ksub * d overflow and train rejects TooFewPoints before allocating" {
    var cents = [_]f32{ 0, 1 };
    const overflow_cb: Codebook = .{
        .d = std.math.maxInt(usize) / 2,
        .m = 1,
        .nbits = 2,
        .centroids = &cents,
    };
    try std.testing.expectError(error.InvalidShape, overflow_cb.validate());
    var code: [1]u8 = undefined;
    try std.testing.expectError(error.InvalidShape, overflow_cb.encode(&.{0}, &code));

    const small_data = [_]f32{ 1, 2, 3, 4 };
    try std.testing.expectError(error.TooFewPoints, train(std.testing.failing_allocator, &small_data, 2, 1, 2, 1, 0));
}

test "fromCentroids, encode and table reject non-finite values" {
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.NonFiniteValue, fromCentroids(gpa, 2, 1, 1, &.{ 0, 0, std.math.nan(f32), 1 }));
    try std.testing.expectError(error.NonFiniteValue, fromCentroids(gpa, 2, 1, 1, &.{ 0, 0, std.math.inf(f32), 1 }));
    const cb = try fromCentroids(gpa, 2, 1, 1, &.{ 0, 0, 1, 1 });
    defer cb.deinit(gpa);
    var code: [1]u8 = undefined;
    var tab: [2]f32 = undefined;
    try std.testing.expectError(error.NonFiniteValue, cb.encode(&.{ std.math.nan(f32), 0 }, &code));
    try std.testing.expectError(error.NonFiniteValue, cb.encode(&.{ -std.math.inf(f32), 0 }, &code));
    try std.testing.expectError(error.NonFiniteValue, cb.table(&.{ 0, std.math.nan(f32) }, &tab));
    try std.testing.expectError(error.NonFiniteValue, cb.table(&.{ 0, std.math.inf(f32) }, &tab));
}

test "adcUnchecked matches adc across unrolled and tail subspace counts" {
    const gpa = std.testing.allocator;
    inline for (.{ 1, 2, 3, 4, 5, 7, 8, 9 }) |m| {
        const d = m * 2;
        const nbits: u8 = 3;
        const ksub_n: usize = 1 << nbits;
        const cents = try gpa.alloc(f32, ksub_n * d);
        defer gpa.free(cents);
        for (cents, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 17) % 29)) - 14.0;
        const cb = try fromCentroids(gpa, d, m, nbits, cents);
        defer cb.deinit(gpa);
        var q: [d]f32 = undefined;
        for (&q, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.25 - 1.0;
        var tab: [m * ksub_n]f32 = undefined;
        try cb.table(&q, &tab);
        var code: [m]u8 = undefined;
        for (&code, 0..) |*c, j| c.* = @intCast((j * 3 + 1) % ksub_n);
        const checked = try cb.adc(&tab, &code);
        const unchecked = cb.adcUnchecked(&tab, &code);
        try std.testing.expectEqual(checked, unchecked);
    }
}
