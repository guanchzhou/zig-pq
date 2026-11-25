//! k-means for codebook training: k-means++ seeding from a seeded SplitMix64 stream, then Lloyd
//! iterations. Squared Euclidean distances accumulate in f64; ties go to the lower centroid index;
//! a centroid that loses all its points keeps its previous position.

const std = @import("std");

pub const Error = error{ OutOfMemory, TooFewPoints, DimensionMismatch, NonFiniteValue };

pub fn checkFinite(data: []const f32) Error!void {
    for (data) |v| if (!std.math.isFinite(v)) return error.NonFiniteValue;
}

pub fn splitmix64(seed: u64, i: u64) u64 {
    var z = seed +% (i +% 1) *% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn uniform(seed: u64, i: u64) f64 {
    return @as(f64, @floatFromInt(splitmix64(seed, i) >> 11)) * 0x1p-53;
}

pub fn dist2(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    const lanes = 4;
    const Vec32 = @Vector(lanes, f32);
    const Vec64 = @Vector(lanes, f64);
    var acc: Vec64 = @splat(0.0);
    var i: usize = 0;
    while (i + lanes <= a.len) : (i += lanes) {
        const va: Vec64 = @floatCast(@as(Vec32, a[i..][0..lanes].*));
        const vb: Vec64 = @floatCast(@as(Vec32, b[i..][0..lanes].*));
        const diff = va - vb;
        acc = @mulAdd(Vec64, diff, diff, acc);
    }
    var s = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) {
        const t = @as(f64, a[i]) - b[i];
        s += t * t;
    }
    return s;
}

/// Index of the centroid nearest to `x` among `k` row-major centroids of width `x.len`.
/// An empty `x` is at distance 0 from centroid 0.
pub fn nearest(centroids: []const f32, x: []const f32) struct { index: u32, dist2: f64 } {
    const d = x.len;
    if (d == 0) return .{ .index = 0, .dist2 = 0 };
    const k = @min(centroids.len / d, std.math.maxInt(u32));
    var best: u32 = 0;
    var best_d: f64 = std.math.inf(f64);
    for (0..k) |c| {
        const v = dist2(centroids[c * d ..][0..d], x);
        if (v < best_d) {
            best_d = v;
            best = @intCast(c);
        }
    }
    return .{ .index = best, .dist2 = best_d };
}

fn lloydStepBuf(data: []const f32, d: usize, centroids: []f32, assign: []u32, sums: []f64, counts: []usize) f64 {
    const n = data.len / d;
    const k = centroids.len / d;
    var objective: f64 = 0;
    for (0..n) |i| {
        const r = nearest(centroids, data[i * d ..][0..d]);
        assign[i] = r.index;
        objective += r.dist2;
    }
    @memset(sums, 0);
    @memset(counts, 0);
    for (0..n) |i| {
        const c = assign[i];
        counts[c] += 1;
        for (sums[c * d ..][0..d], data[i * d ..][0..d]) |*s, x| s.* += x;
    }
    for (0..k) |c| {
        if (counts[c] == 0) continue;
        const inv = 1.0 / @as(f64, @floatFromInt(counts[c]));
        for (centroids[c * d ..][0..d], sums[c * d ..][0..d]) |*v, s| v.* = @floatCast(s * inv);
    }
    return objective;
}

/// One Lloyd iteration: assigns every point, then moves each centroid to the mean of its points.
/// Returns the objective (sum of squared distances) of the assignment made.
pub fn lloydStep(gpa: std.mem.Allocator, data: []const f32, d: usize, centroids: []f32, assign: []u32) Error!f64 {
    if (d == 0 or data.len % d != 0 or centroids.len == 0 or centroids.len % d != 0) return error.DimensionMismatch;
    const n = data.len / d;
    const k = centroids.len / d;
    if (k > std.math.maxInt(u32)) return error.DimensionMismatch;
    if (assign.len != n) return error.DimensionMismatch;
    try checkFinite(data);
    try checkFinite(centroids);
    const sums = try gpa.alloc(f64, k * d);
    defer gpa.free(sums);
    const counts = try gpa.alloc(usize, k);
    defer gpa.free(counts);
    return lloydStepBuf(data, d, centroids, assign, sums, counts);
}

/// Trains `k` centroids of width `d` on `data` with k-means++ seeding and `iters` Lloyd iterations.
pub fn train(gpa: std.mem.Allocator, data: []const f32, d: usize, k: usize, iters: usize, seed: u64, out: []f32) Error!f64 {
    if (d == 0 or data.len % d != 0) return error.DimensionMismatch;
    if (k > std.math.maxInt(u32)) return error.DimensionMismatch;
    if (out.len != std.math.mul(usize, k, d) catch return error.DimensionMismatch) return error.DimensionMismatch;
    const n = data.len / d;
    if (n < k or k == 0) return error.TooFewPoints;
    try checkFinite(data);
    const closest = try gpa.alloc(f64, n);
    defer gpa.free(closest);
    var draw: u64 = 0;
    const first: usize = @intCast(splitmix64(seed, draw) % @as(u64, n));
    draw += 1;
    @memcpy(out[0..d], data[first * d ..][0..d]);
    for (0..n) |i| closest[i] = dist2(out[0..d], data[i * d ..][0..d]);
    for (1..k) |c| {
        var total: f64 = 0;
        for (closest) |v| total += v;
        var pick: usize = 0;
        if (total > 0) {
            var target = uniform(seed, draw) * total;
            for (closest, 0..) |v, i| {
                pick = i;
                if (target < v) break;
                target -= v;
            }
        } else pick = c % n;
        draw += 1;
        @memcpy(out[c * d ..][0..d], data[pick * d ..][0..d]);
        for (0..n) |i| closest[i] = @min(closest[i], dist2(out[c * d ..][0..d], data[i * d ..][0..d]));
    }
    if (iters == 0) return 0;
    const assign = try gpa.alloc(u32, n);
    defer gpa.free(assign);
    const sums = try gpa.alloc(f64, k * d);
    defer gpa.free(sums);
    const counts = try gpa.alloc(usize, k);
    defer gpa.free(counts);
    var objective: f64 = 0;
    for (0..iters) |_| objective = lloydStepBuf(data, d, out, assign, sums, counts);
    return objective;
}

test "two clear clusters" {
    const gpa = std.testing.allocator;
    const data = [_]f32{ 0, 0, 0.1, 0, 0, 0.1, 10, 10, 10.1, 10, 10, 10.1 };
    var c: [4]f32 = undefined;
    _ = try train(gpa, &data, 2, 2, 5, 7, &c);
    const a = nearest(&c, &.{ 0, 0 }).index;
    const b = nearest(&c, &.{ 10, 10 }).index;
    try std.testing.expect(a != b);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0333333), c[a * 2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0333333), c[b * 2], 1e-5);
}

test "the objective never increases" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(4);
    const r = prng.random();
    var data: [300 * 4]f32 = undefined;
    for (&data) |*x| x.* = r.floatNorm(f32);
    var c: [16 * 4]f32 = undefined;
    _ = try train(gpa, &data, 4, 16, 0, 9, &c);
    var assign: [300]u32 = undefined;
    var prev = std.math.inf(f64);
    for (0..10) |_| {
        const o = try lloydStep(gpa, &data, 4, &c, &assign);
        try std.testing.expect(o <= prev + 1e-9);
        prev = o;
    }
}

test "non-finite data is rejected" {
    const gpa = std.testing.allocator;
    var c: [2]f32 = undefined;
    try std.testing.expectError(error.NonFiniteValue, train(gpa, &.{ 0, 1, std.math.nan(f32), 2 }, 2, 1, 1, 0, &c));
    try std.testing.expectError(error.NonFiniteValue, train(gpa, &.{ 0, 1, std.math.inf(f32), 2 }, 2, 1, 1, 0, &c));
    var assign: [2]u32 = undefined;
    c = .{ 0, 0 };
    try std.testing.expectError(error.NonFiniteValue, lloydStep(gpa, &.{ 0, 1, -std.math.inf(f32), 2 }, 2, &c, &assign));
}

test "train rejects k * d overflow" {
    var c: [2]f32 = undefined;
    try std.testing.expectError(error.DimensionMismatch, train(std.testing.allocator, &.{ 0, 1 }, 2, std.math.maxInt(usize) / 2 + 1, 1, 0, &c));
}

test "nearest of an empty vector" {
    const r = nearest(&.{}, &.{});
    try std.testing.expectEqual(@as(u32, 0), r.index);
    try std.testing.expectEqual(@as(f64, 0), r.dist2);
}

fn trainAlloc(gpa: std.mem.Allocator, data: []const f32) !void {
    var c: [3 * 2]f32 = undefined;
    _ = try train(gpa, data, 2, 3, 4, 1, &c);
    var assign: [6]u32 = undefined;
    _ = try lloydStep(gpa, data, 2, &c, &assign);
}

test "train and lloydStep free everything on allocation failure" {
    const data = [_]f32{ 0, 0, 1, 0, 0, 1, 5, 5, 6, 5, 5, 6 };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, trainAlloc, .{@as([]const f32, &data)});
}

test "train and lloydStep reject k above maxInt(u32)" {
    if (@bitSizeOf(usize) > 32) {
        const over_k: usize = @as(usize, std.math.maxInt(u32)) + 1;
        var out: [1]f32 = undefined;
        try std.testing.expectError(error.DimensionMismatch, train(std.testing.failing_allocator, &.{ 1, 2 }, 1, over_k, 1, 0, &out));
        var dummy_centroids = @as([*]f32, @ptrCast(&out))[0..over_k];
        var assign: [1]u32 = undefined;
        try std.testing.expectError(error.DimensionMismatch, lloydStep(std.testing.failing_allocator, &.{1}, 1, dummy_centroids[0..over_k], &assign));
    }
}

test "train handles single-point dataset cleanly" {
    const gpa = std.testing.allocator;
    const data = [_]f32{ 3.5, -2.0 };
    var c: [2]f32 = undefined;
    const obj = try train(gpa, &data, 2, 1, 3, 42, &c);
    try std.testing.expectEqual(@as(f64, 0), obj);
    try std.testing.expectEqualSlices(f32, &data, &c);
}
