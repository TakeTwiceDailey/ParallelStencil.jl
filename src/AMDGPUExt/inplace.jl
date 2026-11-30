## COPY KERNEL FOR IN-PLACE UPDATES (pre-copy of the edge points to the side buffer and commit; see src/inplace.jl)

function inplace_copy_kernel_amdgpu!(A, buf, to_buffer::Bool, ranges, w, e, bdims, nblocks_xy, layout::Val)
    gx = (AMDGPU.workgroupIdx().x - 1) * AMDGPU.workgroupDim().x + AMDGPU.workitemIdx().x
    gy = (AMDGPU.workgroupIdx().y - 1) * AMDGPU.workgroupDim().y + AMDGPU.workitemIdx().y
    gz = (AMDGPU.workgroupIdx().z - 1) * AMDGPU.workgroupDim().z + AMDGPU.workitemIdx().z
    if (gx <= length(ranges[1])) && (gy <= length(ranges[2])) && (gz <= length(ranges[3]))
        ParallelStencil.inplace_copy_point!(A, buf, to_buffer, ranges, w, e, bdims, nblocks_xy, layout, gx, gy, gz)
    end
    return nothing
end

function ParallelStencil.inplace_copy_backend!(::Val{:AMDGPU}, A, buf, to_buffer::Bool, ranges, w, e, bdims, nblocks_xy, layout::Val, stream)
    nthreads = (32, 8, 1)
    nblocks  = cld.(length.(ranges), nthreads)
    AMDGPU.@roc gridsize=nblocks groupsize=nthreads stream=stream inplace_copy_kernel_amdgpu!(A, buf, to_buffer, ranges, w, e, bdims, nblocks_xy, layout)
    return nothing
end
