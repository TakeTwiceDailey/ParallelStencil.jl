## COPY KERNEL FOR IN-PLACE UPDATES (pre-copy of the edge points to the side buffer and commit; see src/inplace.jl)

function inplace_copy_kernel_cuda!(A, buf, to_buffer::Bool, ranges, w, e, bdims, nblocks_xy, layout::Val)
    gx = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    gy = (CUDA.blockIdx().y - 1) * CUDA.blockDim().y + CUDA.threadIdx().y
    gz = (CUDA.blockIdx().z - 1) * CUDA.blockDim().z + CUDA.threadIdx().z
    if (gx <= length(ranges[1])) && (gy <= length(ranges[2])) && (gz <= length(ranges[3]))
        ParallelStencil.inplace_copy_point!(A, buf, to_buffer, ranges, w, e, bdims, nblocks_xy, layout, gx, gy, gz)
    end
    return nothing
end

function ParallelStencil.inplace_copy_backend!(::Val{:CUDA}, A, buf, to_buffer::Bool, ranges, w, e, bdims, nblocks_xy, layout::Val, stream)
    nthreads = (32, 8, 1)
    nblocks  = cld.(length.(ranges), nthreads)
    CUDA.@cuda blocks=nblocks threads=nthreads stream=stream inplace_copy_kernel_cuda!(A, buf, to_buffer, ranges, w, e, bdims, nblocks_xy, layout)
    return nothing
end
