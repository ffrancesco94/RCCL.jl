using AMDGPU.HIP: hipStream_t
using ..RCCLLoader: librccl

const NULL = C_NULL
const INT_MIN = typemin(Cint)

macro check(call)
    quote
        local status = $(esc(call))
        status == ncclSuccess || throw(NCCLError(status))
        status
    end
end
