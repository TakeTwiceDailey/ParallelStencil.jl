# GPU batch for the `inplace` feature (issue #215): correctness at scale, negative control and benchmark.
# Development helper on the feature branch only (not intended for the upstream PR).
#
# Run (from the repository root, with CUDA installed in the active environment):
#   julia --project=<env with CUDA and ParallelStencil dev'd> dev/inplace_gpu_batch.jl
# Optional: PS_BATCH_N=<n> sets the cube size of the benchmark (default 512; must be a multiple of 32).

using CUDA, ParallelStencil, Printf
@init_parallel_stencil(CUDA, Float64, 3)
println("Device: ", CUDA.name(CUDA.device()), ", compute capability ", CUDA.capability(CUDA.device()))

# --- Kernels ------------------------------------------------------------------------------------------------------------------
@parallel_indices (ix,iy,iz) memopt=true function diff7_twoarrays!(T2, T, dt)
    if (1<ix<size(T,1) && 1<iy<size(T,2) && 1<iz<size(T,3))
        T2[ix,iy,iz] = T[ix,iy,iz] + dt*(T[ix-1,iy,iz] + T[ix+1,iy,iz] + T[ix,iy-1,iz] + T[ix,iy+1,iz] + T[ix,iy,iz-1] + T[ix,iy,iz+1] - 6*T[ix,iy,iz])
    end
    return
end
@parallel_indices (ix,iy,iz) memopt=true inplace=T function diff7_inplace!(T, dt)
    if (1<ix<size(T,1) && 1<iy<size(T,2) && 1<iz<size(T,3))
        T[ix,iy,iz] = T[ix,iy,iz] + dt*(T[ix-1,iy,iz] + T[ix+1,iy,iz] + T[ix,iy-1,iz] + T[ix,iy+1,iz] + T[ix,iy,iz-1] + T[ix,iy,iz+1] - 6*T[ix,iy,iz])
    end
    return
end
ENV["PS_INPLACE_BUFFER_LAYOUT"] = "full"   # NOTE: read when the kernel is declared (the next top-level statement).
@parallel_indices (ix,iy,iz) memopt=true inplace=T function diff7_inplace_fulllayout!(T, dt)
    if (1<ix<size(T,1) && 1<iy<size(T,2) && 1<iz<size(T,3))
        T[ix,iy,iz] = T[ix,iy,iz] + dt*(T[ix-1,iy,iz] + T[ix+1,iy,iz] + T[ix,iy-1,iz] + T[ix,iy+1,iz] + T[ix,iy,iz-1] + T[ix,iy,iz+1] - 6*T[ix,iy,iz])
    end
    return
end
delete!(ENV, "PS_INPLACE_BUFFER_LAYOUT")
ENV["PS_INPLACE_NO_DEFER"] = "1"           # NOTE: negative control: no deferral of the writes at the thread block edges (race-prone).
@parallel_indices (ix,iy,iz) memopt=true inplace=T function diff7_inplace_nodefer!(T, dt)
    if (1<ix<size(T,1) && 1<iy<size(T,2) && 1<iz<size(T,3))
        T[ix,iy,iz] = T[ix,iy,iz] + dt*(T[ix-1,iy,iz] + T[ix+1,iy,iz] + T[ix,iy-1,iz] + T[ix,iy+1,iz] + T[ix,iy,iz-1] + T[ix,iy,iz+1] - 6*T[ix,iy,iz])
    end
    return
end
delete!(ENV, "PS_INPLACE_NO_DEFER")

function run_twoarrays(T0, dt, nsteps)
    T, T2 = copy(T0), copy(T0)
    for _ = 1:nsteps
        @parallel diff7_twoarrays!(T2, T, dt)
        T, T2 = T2, T
    end
    return T
end
function run_inplace(kernel!, T0, dt, nsteps)
    T = copy(T0)
    for _ = 1:nsteps
        @parallel kernel!(T, dt)
    end
    return T
end

# --- 1. Correctness at scale --------------------------------------------------------------------------------------------------
println("\n1. Correctness (in-place vs two arrays, exact equality)")
dt = 0.1
for nxyz in ((128, 64, 100), (256, 128, 97), (256, 256, 256))
    T0  = @rand(nxyz...)
    Tr  = Array(run_twoarrays(T0, dt, 20))
    for (name, k!) in (("compact layout", diff7_inplace!), ("full layout", diff7_inplace_fulllayout!))
        T = Array(run_inplace(k!, T0, dt, 20))
        @printf("   %-16s %-16s equal: %-5s  max abs diff: %.3e\n", string(nxyz), name, T == Tr, maximum(abs.(T .- Tr)))
    end
end

# --- 2. Negative control ------------------------------------------------------------------------------------------------------
println("\n2. Negative control (no deferral; expected: NOT equal, i.e. races detected)")
for nxyz in ((128, 64, 100), (256, 256, 256))
    T0 = @rand(nxyz...)
    Tr = Array(run_twoarrays(T0, dt, 20))
    nb_mismatch = [count(Array(run_inplace(diff7_inplace_nodefer!, T0, dt, 20)) .!= Tr) for _ = 1:5]
    @printf("   %-16s mismatching points in 5 runs: %s\n", string(nxyz), string(nb_mismatch))
end

# --- 3. Benchmark ---------------------------------------------------------------------------------------------------------------
println("\n3. Benchmark (7-point diffusion, Float64)")
n      = parse(Int, get(ENV, "PS_BATCH_N", "512"))
nsteps = 100
T0     = @rand(n, n, n)
ParallelStencil.free_inplace_buffers!()             # NOTE: only the side buffer of the benchmark is to be measured below.
function timeit(f, nsteps)
    f(); CUDA.synchronize()                         # warmup
    t0 = time_ns(); f(); CUDA.synchronize()
    return (time_ns() - t0) / 1e9 / nsteps
end
t_two = timeit(() -> run_twoarrays(T0, dt, nsteps), nsteps)
t_ip  = timeit(() -> run_inplace(diff7_inplace!, T0, dt, nsteps), nsteps)
bytes = 2 * n^3 * sizeof(Float64)                   # one read and one write of the array per step (both variants)
nbuf  = sum(length(b) for b in values(ParallelStencil.INPLACE_BUFFER_CACHE))
@printf("   n = %d: two arrays %.3f ms/step (T_eff %.0f GB/s); in place %.3f ms/step (T_eff %.0f GB/s); in place / two arrays = %.2f\n", n, 1e3t_two, bytes/t_two/1e9, 1e3t_ip, bytes/t_ip/1e9, t_ip/t_two)
@printf("   memory: two arrays %.2f GiB; in place %.2f GiB array + %.2f GiB side buffer (%.1f%% of the array)\n", 2n^3*8/2^30, n^3*8/2^30, nbuf*8/2^30, 100nbuf/n^3)
md = ParallelStencil.@metadata(diff7_inplace!(T0, dt))
println("   loopsize = ", md.loopsize, ", edge widths = ", md.inplace_edges)
