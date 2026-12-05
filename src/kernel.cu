#include<cmath>
#include<mma.h>
#include<cuda.h>
#include<cuda_runtime.h>
#include<cstdint>
#include<cooperative_groups.h>

using namespace nvcuda;
namespace cg = cooperative_groups;

__device__ float _exp(float x) {
    return __expf(x);
}

__device__ double _exp(double x) {
    return exp(x);
}

// _max/_min are overloaded so the activation templates work natively for every
// instantiated scalar type: float/double keep IEEE semantics, int8_t/int16_t use
// integer comparison without ever promoting through floating point.
__device__ float _max(float a, float b) {
    return std::fmax(a,b);
}

__device__ double _max(double a, double b) {
    return std::fmax(a,b);
}

__device__ int8_t _max(int8_t a, int8_t b) {
    return a > b ? a : b;
}

__device__ int16_t _max(int16_t a, int16_t b) {
    return a > b ? a : b;
}

__device__ float _min(float a, float b) {
    return std::fmin(a,b);
}

__device__ double _min(double a, double b) {
    return std::fmin(a,b);
}

__device__ int8_t _min(int8_t a, int8_t b) {
    return a < b ? a : b;
}

__device__ int16_t _min(int16_t a, int16_t b) {
    return a < b ? a : b;
}

__device__ float _sqrt(float x) {
    return sqrtf(x);
}

__device__ double _sqrt(double x) {
    return sqrt(x);
}

__device__ float _add(float x, float y) {
    return __fadd_rn(x,y);
}

__device__ double _add(double x, double y) {
    return __dadd_rn(x,y);
}

__device__ float _fma(float x, float y, float z) {
    return fmaf(x,y,z);
}

__device__ double _fma(double x, double y, double z) {
    return fma(x,y,z);
}

__device__ half _to_half(float x) {
    return __float2half(x);
}

__device__ half _to_half(double x) {
    return __double2half(x);
}

__device__ size_t calc_index(size_t row, size_t col, size_t leading_dimension) {
    return row * leading_dimension + col;
}

__device__ size_t calc_transposed_index(size_t row, size_t col, size_t leading_dimension) {
    return col * leading_dimension + row;
}

#define BLOCK_SHARED 1024
#define BLOCK_SHARED_SMALL 32
#define TILE_SIZE 16
#define TILE_SIZE_2D 256
template<typename T>

__device__ void sigmoid_forward(const T *input, T *output, const size_t units_len, const size_t batch_size) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;

    if (index < units_len && batch_index < batch_size) {
        size_t i = batch_index == 0 ? index : batch_index * units_len + index;

        T x = input[i];

        x = 1.0 / (1.0 + _exp(-x));

        output[i] = x;
    }
}
template<typename T>

__device__ void relu_forward(const T *input, T *output, const size_t units_len, const size_t batch_size) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;

    if (index < units_len && batch_index < batch_size) {
        size_t i = batch_index == 0 ? index : batch_index * units_len + index;

        output[i] = _max(input[i],(T)0.0);
    }
}
template<typename T>

__device__ void clipped_relu_forward(const T *input, const T ceiling, T *output, const size_t units_len, const size_t batch_size) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;

    if (index < units_len && batch_index < batch_size) {
        size_t i = batch_index == 0 ? index : batch_index * units_len + index;

        output[i] = _min(_max(input[i],(T)0.0),ceiling);
    }
}
template<typename T>

__device__ void leaky_relu_forward(const T *input, T *output, const size_t units_len, const size_t batch_size) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;

    if (index < units_len && batch_index < batch_size) {
        size_t i = batch_index == 0 ? index : batch_index * units_len + index;

        output[i] = _max(input[i],(T)0.0) + 0.01 * _min(input[i],(T)0.0);
    }
}
template<typename T>

__device__ void swish_forward(const T *input, T *output, const size_t units_len, const size_t batch_size) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;

    if (index < units_len && batch_index < batch_size) {
        size_t i = batch_index == 0 ? index : batch_index * units_len + index;

        T x = input[i];

        x = x * (1.0 / (1.0 + _exp(-x)));
        output[i] = x;
    }
}
template<typename T>

__device__ void tanh_forward(const T *input, T *output, const size_t units_len, const size_t batch_size) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;

    if (index < units_len && batch_index < batch_size) {
        size_t i = batch_index == 0 ? index : batch_index * units_len + index;

        T x = input[i];

        output[i] = (_exp(x) - _exp(-x)) / (_exp(x) + _exp(-x));
    }
}
template<typename T>

__device__ void softmax_forward(const T *input, T *output, const size_t units_len, const size_t batch_size) {
    extern __shared__ char smem[];
    T *sdata = reinterpret_cast<T*>(smem);

    T *alpha_sdata = &sdata[0];

    T *sum_sdata = &sdata[BLOCK_SHARED_SMALL];

    size_t tid = threadIdx.x;
    size_t tid_warp = tid % 32;

    size_t batch_index = blockIdx.x;

    if (tid < units_len && batch_index < batch_size) {
        size_t end_block = batch_index * units_len + units_len;
        size_t distance = blockDim.x;

        if (tid < 32) {
            sum_sdata[tid] = 0;
            alpha_sdata[tid] = 0.0/0.0;
        }
        __syncthreads();

        T alpha = 0.0;

        for (size_t i = batch_index * units_len + tid; i < end_block; i += distance) {
            alpha = _max(alpha,input[i]);
        }

        alpha = _max(alpha,__shfl_down_sync(0xffffffff,alpha,16));
        alpha = _max(alpha,__shfl_down_sync(0xffffffff,alpha,8));
        alpha = _max(alpha,__shfl_down_sync(0xffffffff,alpha,4));
        alpha = _max(alpha,__shfl_down_sync(0xffffffff,alpha,2));
        alpha = _max(alpha,__shfl_down_sync(0xffffffff,alpha,1));

        if (tid_warp == 0) {
            alpha_sdata[tid / 32] = alpha;
        }
        __syncthreads();

        if (tid < 32) {
            alpha = alpha_sdata[tid];

            alpha = _max(alpha,__shfl_down_sync(0xffffffff,alpha,16));
            alpha = _max(alpha,__shfl_down_sync(0xffffffff,alpha,8));
            alpha = _max(alpha,__shfl_down_sync(0xffffffff,alpha,4));
            alpha = _max(alpha,__shfl_down_sync(0xffffffff,alpha,2));
            alpha = _max(alpha,__shfl_down_sync(0xffffffff,alpha,1));
        }

        if (tid == 0) {
            alpha_sdata[0] = alpha;
        }
        __syncthreads();

        // every thread must subtract the SAME block-wide max: keeping the local partial max would
        // pin each positive channel's numerator at exp(0)=1 and zero its gradient.
        alpha = alpha_sdata[0];

        T sum = 0.0;

        for (size_t i = batch_index * units_len + tid; i < end_block; i += distance) {
            sum += _exp(input[i] - alpha);
        }

        sum += __shfl_down_sync(0xffffffff,sum,16);
        sum += __shfl_down_sync(0xffffffff,sum,8);
        sum += __shfl_down_sync(0xffffffff,sum,4);
        sum += __shfl_down_sync(0xffffffff,sum,2);
        sum += __shfl_down_sync(0xffffffff,sum,1);

        if (tid_warp == 0) {
            sum_sdata[tid / 32] = sum;
        }
        __syncthreads();

        if (tid < 32) {
            sum = sum_sdata[tid];

            sum += __shfl_down_sync(0xffffffff,sum,16);
            sum += __shfl_down_sync(0xffffffff,sum,8);
            sum += __shfl_down_sync(0xffffffff,sum,4);
            sum += __shfl_down_sync(0xffffffff,sum,2);
            sum += __shfl_down_sync(0xffffffff,sum,1);
        }

        if (tid == 0) {
            sum_sdata[0] = sum;
        }
        __syncthreads();

        sum = sum_sdata[0];

        for (size_t i = batch_index * units_len + tid; i < end_block; i += distance) {
            T number = _exp(input[i] - alpha);
            T x = number / sum;

            output[i] = x;
        }
    }
}
template<typename T>

__device__ void sigmoid_backward(const T *o, const T *u, const T *loss, T *output, const size_t units_len, const size_t batch_size) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;

    if (index < units_len && batch_index < batch_size) {
        size_t i = batch_index == 0 ? index : batch_index * units_len + index;

        T x = o[i];
        x = x * (1.0 - x);

        output[i] = x * loss[i];
    }
}
template<typename T>

__device__ void relu_backward(const T *o, const T *u, const T *loss, T *output, const size_t units_len, const size_t batch_size) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;

    if (index < units_len && batch_index < batch_size) {
        size_t i = batch_index == 0 ? index : batch_index * units_len + index;

        if (!(o[i] > 0.0)) {
            output[i] = 0.0;
        } else {
            output[i] = loss[i];
        }
    }
}
template<typename T>

__device__ void clipped_relu_backward(const T *o, const T *u, const T *loss, const T ceiling, T *output, const size_t units_len, const size_t batch_size) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;

    if (index < units_len && batch_index < batch_size) {
        size_t i = batch_index == 0 ? index : batch_index * units_len + index;

        if (!(o[i] > 0.0 && o[i] <= ceiling)) {
            output[i] = 0.0;
        } else {
            output[i] = loss[i];
        }
    }
}
template<typename T>

__device__ void leaky_relu_backward(const T *o, const T *u, const T *loss, T *output, const size_t units_len, const size_t batch_size) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;

    if (index < units_len && batch_index < batch_size) {
        size_t i = batch_index == 0 ? index : batch_index * units_len + index;

        if (!(o[i] >= 0.0)) {
            output[i] = loss[i] * 0.01;
        } else {
            output[i] = loss[i];
        }
    }
}
template<typename T>

__device__ void swish_backward(const T *o, const T *u, const T *loss, T *output, const size_t units_len, const size_t batch_size) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;

    if (index < units_len && batch_index < batch_size) {
        size_t i = batch_index == 0 ? index : batch_index * units_len + index;

        T x = o[i];
        x = x + 1.0 / (1.0 + _exp(-u[i])) * (1.0 - x);

        output[i] = x * loss[i];
    }
}
template<typename T>

__device__ void tanh_backward(const T *o, const T *u, const T *loss, T *output, const size_t units_len, const size_t batch_size) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;

    if (index < units_len && batch_index < batch_size) {
        size_t i = batch_index == 0 ? index : batch_index * units_len + index;

        T x = o[i];
        x = 1.0 - x * x;

        output[i] = x * loss[i];
    }
}
template<typename T>

__device__ void softmax_backward(const T *o, const T *u, const T *loss, T *output, const size_t units_len, const size_t batch_size) {
    extern __shared__ char smem[];
    T *sum_sdata = reinterpret_cast<T*>(smem);

    size_t tid = threadIdx.x;
    size_t batch_index = blockIdx.x;

    if (tid < units_len && batch_index < batch_size) {
        size_t end_block = batch_index * units_len + units_len;
        size_t distance = blockDim.x;

        T scale = 1e7;

        sum_sdata[tid] = 0;

        for (size_t i = batch_index * units_len + tid; i < end_block; i += distance) {
            sum_sdata[tid] += (loss[i] * -o[i]) * scale;
        }

        __syncthreads();

        if (tid < 512) {
            sum_sdata[tid] += sum_sdata[tid + 512];
        }
        __syncthreads();

        if (tid < 256) {
            sum_sdata[tid] += sum_sdata[tid + 256];
        }
        __syncthreads();

        if (tid < 128) {
            sum_sdata[tid] += sum_sdata[tid + 128];
        }
        __syncthreads();

        if (tid < 64) {
            sum_sdata[tid] += sum_sdata[tid + 64];
        }
        __syncthreads();

        if (tid < 32) {
            sum_sdata[tid] += sum_sdata[tid + 32];
        }
        __syncthreads();

        if (tid < 32) {
            sum_sdata[tid] += sum_sdata[tid + 32];
        }
        __syncthreads();

        if (tid < 16) {
            sum_sdata[tid] += sum_sdata[tid + 16];
        }
        __syncthreads();

        if (tid < 8) {
            sum_sdata[tid] += sum_sdata[tid + 8];
        }
        __syncthreads();

        if (tid < 4) {
            sum_sdata[tid] += sum_sdata[tid + 4];
        }
        __syncthreads();

        if (tid < 2) {
            sum_sdata[tid] += sum_sdata[tid + 2];
        }
        __syncthreads();

        if (tid < 1) {
            sum_sdata[tid] += sum_sdata[tid + 1];
        }
        __syncthreads();

        T sum = sum_sdata[0] / scale;

        for (size_t i = batch_index * units_len + tid; i < end_block; i += distance) {
            T yk = o[i];
            T l = loss[i];
            output[i] = sum * yk + l * (yk * yk + (yk * (1.0 - yk)));
        }
    }
}
template<typename T>

__device__ void reduce_linear_batch(const T *input, T *output, const int nlen, const int batch_size) {
    extern __shared__ char smem[];
    T *sdata = reinterpret_cast<T*>(smem);

    unsigned int tid = threadIdx.x;
    unsigned int size = batch_size * nlen;
    unsigned int distance = blockDim.x * nlen;

    if (tid < 32) {
        sdata[tid] = (T)0;
    }
    __syncthreads();

    T acc = 0.0;

    for (unsigned int i = blockIdx.x + tid * nlen; i < size; i += distance) {
        acc += input[i];
    }

    acc += __shfl_down_sync(0xffffffff,acc,16);
    acc += __shfl_down_sync(0xffffffff,acc,8);
    acc += __shfl_down_sync(0xffffffff,acc,4);
    acc += __shfl_down_sync(0xffffffff,acc,2);
    acc += __shfl_down_sync(0xffffffff,acc,1);

    if (tid % 32 == 0) {
        sdata[tid / 32] = acc;
    }
    __syncthreads();

    if (tid < 32) {
        acc = sdata[tid];

        acc += __shfl_down_sync(0xffffffff,acc,16);
        acc += __shfl_down_sync(0xffffffff,acc,8);
        acc += __shfl_down_sync(0xffffffff,acc,4);
        acc += __shfl_down_sync(0xffffffff,acc,2);
        acc += __shfl_down_sync(0xffffffff,acc,1);
    }

    if (tid == 0) {
        output[blockIdx.x] = acc;
    }
}
template<typename T>

__device__ void addbias_batch(const T *bias, T *input_output, const size_t units_len, const size_t batch_size) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;

    if (index < units_len && batch_index < batch_size) {
        size_t i = batch_index * units_len + index;

        input_output[i] += bias[index];
    }
}
template<typename T>

__device__ void forward_linear_batch(const T *input, const T *units, const T *bias, T *output,
                                     const size_t input_len, const size_t output_len, const size_t batch_size) {
    extern __shared__ char smem[];

    float *sdata_c = reinterpret_cast<float*>(&smem[0]);
    half *sdata_a = reinterpret_cast<half*>(&smem[TILE_SIZE_2D * sizeof(float)]);
    half *sdata_b = reinterpret_cast<half*>(&smem[TILE_SIZE_2D * sizeof(float) + TILE_SIZE_2D * sizeof(half)]);

    wmma::fragment<wmma::matrix_a, TILE_SIZE, TILE_SIZE, TILE_SIZE, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, TILE_SIZE, TILE_SIZE, TILE_SIZE, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, TILE_SIZE, TILE_SIZE, TILE_SIZE, float> c_frag;

    size_t tx = threadIdx.x;
    size_t ty = threadIdx.y;
    size_t bx = blockIdx.x * TILE_SIZE;
    size_t by = blockIdx.y * TILE_SIZE;

    wmma::fill_fragment(c_frag, 0.0f);

    __syncthreads();

    for (int k = 0; k <= input_len; k += TILE_SIZE) {
        if (k + ty < input_len && bx + tx < batch_size) {
            sdata_a[tx * TILE_SIZE + ty] = _to_half(input[calc_index(bx+tx,k+ty,input_len)]);
        } else if (k + ty == input_len && bx + tx < batch_size) {
            sdata_a[tx * TILE_SIZE + ty] = __float2half(1.0f);
        } else {
            sdata_a[tx * TILE_SIZE + ty] = __float2half(0.0f);
        }

        if (k + ty < input_len && by + tx < output_len) {
            sdata_b[ty * TILE_SIZE + tx] = _to_half(units[calc_index(k+ty,by+tx,output_len)]);
        } else if (k + ty == input_len && by + tx < output_len) {
            sdata_b[ty * TILE_SIZE + tx] = _to_half(bias[by + tx]);
        } else {
            sdata_b[ty * TILE_SIZE + tx] = __float2half(0.0f);
        }

        __syncthreads();

        wmma::load_matrix_sync(a_frag, sdata_a, TILE_SIZE);
        wmma::load_matrix_sync(b_frag, sdata_b, TILE_SIZE);

        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(sdata_c, c_frag, TILE_SIZE, wmma::mem_row_major);

    __syncthreads();

    if (ty + by < output_len && tx + bx < batch_size) {
        output[calc_index(tx+bx,ty+by,output_len)] = (T)sdata_c[tx * TILE_SIZE + ty];
    }
}

template<typename T>

__device__ void backward_linear_batch(const T *loss, const T *units, T *output,
                                     const size_t input_len, const size_t output_len, const size_t batch_size) {
    extern __shared__ char smem[];

    float *sdata_c = reinterpret_cast<float*>(&smem[0]);
    half *sdata_a = reinterpret_cast<half*>(&smem[TILE_SIZE_2D * sizeof(float)]);
    half *sdata_b = reinterpret_cast<half*>(&smem[TILE_SIZE_2D * sizeof(float) + TILE_SIZE_2D * sizeof(half)]);

    wmma::fragment<wmma::matrix_a, TILE_SIZE, TILE_SIZE, TILE_SIZE, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, TILE_SIZE, TILE_SIZE, TILE_SIZE, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, TILE_SIZE, TILE_SIZE, TILE_SIZE, float> c_frag;

    size_t tx = threadIdx.x;
    size_t ty = threadIdx.y;
    size_t bx = blockIdx.x * TILE_SIZE;
    size_t by = blockIdx.y * TILE_SIZE;

    wmma::fill_fragment(c_frag, 0.0f);

    __syncthreads();

    for (int k = 0; k < output_len; k += TILE_SIZE) {
        if (k + ty < output_len && bx + tx < batch_size) {
            sdata_a[tx * TILE_SIZE + ty] = _to_half(loss[calc_index(bx+tx,k+ty,output_len)]);
        } else {
            sdata_a[tx * TILE_SIZE + ty] = __float2half(0.0f);
        }

        if (k + ty < output_len && by + tx < input_len) {
            sdata_b[ty * TILE_SIZE + tx] = _to_half(units[calc_transposed_index(k+ty,by+tx,output_len)]);
        } else {
            sdata_b[ty * TILE_SIZE + tx] = __float2half(0.0f);
        }

        __syncthreads();

        wmma::load_matrix_sync(a_frag, sdata_a, TILE_SIZE);
        wmma::load_matrix_sync(b_frag, sdata_b, TILE_SIZE);

        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(sdata_c, c_frag, TILE_SIZE, wmma::mem_row_major);

    __syncthreads();

    if (ty + by < input_len && tx + bx < batch_size) {
        output[calc_index(tx+bx,ty+by,input_len)] = (T)sdata_c[tx * TILE_SIZE + ty];
    }
}

template<typename T>

__device__ void linear_gradient_batch(const T *loss, const T *input, T *output,
                                      const size_t input_len, const size_t output_len,
                                      const size_t units_size, const size_t batch_size) {
    extern __shared__ char smem[];

    float *sdata_c = reinterpret_cast<float*>(&smem[0]);
    half *sdata_a = reinterpret_cast<half*>(&smem[TILE_SIZE_2D * sizeof(float)]);
    half *sdata_b = reinterpret_cast<half*>(&smem[TILE_SIZE_2D * sizeof(float) + TILE_SIZE_2D * sizeof(half)]);

    wmma::fragment<wmma::matrix_a, TILE_SIZE, TILE_SIZE, TILE_SIZE, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, TILE_SIZE, TILE_SIZE, TILE_SIZE, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, TILE_SIZE, TILE_SIZE, TILE_SIZE, float> c_frag;

    size_t tx = threadIdx.x;
    size_t ty = threadIdx.y;
    size_t bx = blockIdx.x * TILE_SIZE;
    size_t by = blockIdx.y * TILE_SIZE;

    wmma::fill_fragment(c_frag, 0.0f);

    __syncthreads();

    for (int k = 0; k < batch_size; k += TILE_SIZE) {
        if (k + ty < batch_size && bx + tx < input_len) {
            sdata_a[tx * TILE_SIZE + ty] = _to_half(input[calc_transposed_index(bx+tx,k+ty,input_len)]);
        } else {
            sdata_a[tx * TILE_SIZE + ty] = __float2half(0.0f);
        }

        if (k + ty < batch_size && by + tx < output_len) {
            sdata_b[ty * TILE_SIZE + tx] = _to_half(loss[calc_index(k+ty,by+tx,output_len)]);
        } else {
            sdata_b[ty * TILE_SIZE + tx] = __float2half(0.0f);
        }

        __syncthreads();

        wmma::load_matrix_sync(a_frag, sdata_a, TILE_SIZE);
        wmma::load_matrix_sync(b_frag, sdata_b, TILE_SIZE);

        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(sdata_c, c_frag, TILE_SIZE, wmma::mem_row_major);

    __syncthreads();

    if (ty + by < output_len && tx + bx < input_len) {
        output[calc_index(tx+bx,ty+by,output_len)] = (T)sdata_c[tx * TILE_SIZE + ty];
    }
}

template<typename T>

__device__ void loss_linear_batch_by_canonical_link(const T *expected, const T *actual,T *output, const int nlen, const int batch_size) {
    const size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    if (batch_index < batch_size && index < nlen) {
        const size_t i = batch_index * nlen + index;
        output[i] = actual[i] - expected[i];
    }
}
template<typename T>

__device__ void loss_linear_batch_mse_derive(const T *t, const T *r, T* output, const int nlen, const int batch_size) {
    const size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    if (batch_index < batch_size && index < nlen) {
        const size_t i = batch_index * nlen + index;
        output[i] = r[i] - t[i];
    }
}
template<typename T>

__device__ void loss_linear_batch_cross_entropy_derive(const T *t, const T *r, T* output, const int nlen, const int batch_size) {
    const size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    if (batch_index < batch_size && index < nlen) {
        const size_t i = batch_index * nlen + index;
        output[i] = -(t[i] / (r[i] + (T)1e-7)) + (1.0 - t[i]) / (1.0 - r[i]);
    }
}
template<typename T>

__device__ void loss_linear_batch_cross_entropy_multiclass_derive(const T *t, const T *r, T* output, const int nlen, const int batch_size) {
    const size_t batch_index = blockDim.y * blockIdx.y + threadIdx.y;
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    if (batch_index < batch_size && index < nlen) {
        const size_t i = batch_index * nlen + index;
        output[i] = -(t[i] / r[i]);
    }
}

template<typename T>

__device__ void update_with_sgd(T *weight, const T *grad, const size_t size, const T a, const T weight_decay) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    if (index < size) {
        T w = weight[index];

        w = w - a * (grad[index] + weight_decay * w);

        weight[index] = w;
    }
}

template<typename T>

__device__ void update_with_momentum_sgd(T *weight, const T *grad, const size_t size, const T a, const T mu, const T weight_decay, T *vt) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    if (index < size) {
        T w = weight[index];
        T _vt = vt[index];
        T e = grad[index];

        _vt = mu * _vt - (a * (e + weight_decay * w));

        w = w + _vt;

        weight[index] = w;
        vt[index] = _vt;
    }
}

template<typename T>

__device__ void update_with_adagrad(T *weight, const T *grad, const size_t size,
                                    const T a, const T weight_decay, const T eps, T *gt) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    if (index < size) {
        T w = weight[index];
        T _gt = gt[index];
        T e = grad[index];

        e += weight_decay * w;

        _gt = _gt + e * e;

        w = w - a * (e / (_sqrt(_gt) + eps));

        weight[index] = w;
        gt[index] = _gt;
    }
}

template<typename T>

__device__ void update_with_rmsprop(T *weight, const T *grad, const size_t size,
                                    const T lr, const T weight_decay, const T alpha, const T mu,
                                    const T eps, T *gt, T *bt) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    if (index < size) {
        T w = weight[index];
        T _gt = gt[index];
        T _bt = bt[index];

        T e = grad[index];

        e += weight_decay * w;

        _gt = alpha * _gt + (1 - alpha) * e * e;

        _bt += mu * _bt + e / (_sqrt(_gt) + eps);
        w = w - lr * _bt;

        weight[index] = w;
        gt[index] = _gt;
        bt[index] = _bt;
    }
}

template<typename T>

__device__ void update_with_adam(T *weight, const T *grad, const size_t size,
                                 const T a, const T weight_decay, const T eps,
                                 T *mt, T *vt, const T b1, const T b2, const T b1t, const T b2t) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    if (index < size) {
        T w = weight[index];
        T _mt = mt[index];
        T _vt = vt[index];
        T e = grad[index];

        e += weight_decay * w;

        _mt = b1 * _mt + (1.0 - b1) * e;
        _vt = b2 * _vt + (1.0 - b2) * e * e;

        w = w - a * ((_mt / (1.0 - b1t)) / _sqrt((_vt / (1.0 - b2t)) + eps));

        weight[index] = w;
        mt[index] = _mt;
        vt[index] = _vt;
    }
}

template<typename T>

__device__ void update_with_adamw(T *weight, const T *grad, const size_t size,
                                 const T a, const T weight_decay, const T eps,
                                 T *mt, T *vt, const T b1, const T b2, const T b1t, const T b2t) {
    size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    if (index < size) {
        T w = weight[index];
        T _mt = mt[index];
        T _vt = vt[index];
        T e = grad[index];

        w -= weight_decay * w;

        _mt = b1 * _mt + (1.0 - b1) * e;
        _vt = b2 * _vt + (1.0 - b2) * e * e;

        w = w - a * ((_mt / (1.0 - b1t)) / _sqrt((_vt / (1.0 - b2t)) + eps));

        weight[index] = w;
        mt[index] = _mt;
        vt[index] = _vt;
    }
}

template<typename T>

__device__ void forward_diff_linear(const size_t *indexes, const T *input, const T *units, T *output, const size_t output_size, const size_t diff_len) {
    extern __shared__ char smem[];
    T *sdata = reinterpret_cast<T*>(smem);

    if (blockIdx.x < output_size) {
        unsigned int out_index = blockIdx.x;
        unsigned int tid = threadIdx.x;
        unsigned int i = tid;
        unsigned int n = diff_len;
        unsigned int distance = blockDim.x;

        sdata[tid] = (T)0;

        while (i < n) {
            sdata[tid] += units[indexes[i] * output_size + out_index] * input[i];
            i += distance;
        }
        __syncthreads();

        if (tid < 512) {
            sdata[tid] += sdata[tid + 512];
        }
        __syncthreads();

        if (tid < 256) {
            sdata[tid] += sdata[tid + 256];
        }
        __syncthreads();

        if (tid < 128) {
            sdata[tid] += sdata[tid + 128];
        }
        __syncthreads();

        if (tid < 64) {
            sdata[tid] += sdata[tid + 64];
        }
        __syncthreads();

        if (tid < 32) {
            sdata[tid] += sdata[tid + 32];
        }

        __syncthreads();

        if (tid > 0 && tid < 32) {
            sdata[0] += sdata[tid];
        }

        __syncthreads();

        if (tid == 0) {
            output[out_index] += sdata[0];
        }
    }
}

// ---- quantization support primitives -------------------------------------------------
// Elementwise scaling / casting for the quantized pipeline, kept as separate operations so that
// type conversion and scaling remain distinct steps (see crate::mapper::ScalingMapper).
// Rounding is round-half-away-from-zero (roundf) with a symmetric clamp to +-lim, matching the
// CPU reference in src/device/linear.rs. Division uses __fdiv_rn/__ddiv_rn so it stays IEEE
// regardless of compiler flags; compound mul/add expressions use *_rn intrinsics to prevent fmad contraction.

template<typename T>
__device__ __forceinline__ T div_rn(T a, T b);

template<>
__device__ __forceinline__ float div_rn<float>(float a, float b) {
    return __fdiv_rn(a,b);
}

template<>
__device__ __forceinline__ double div_rn<double>(double a, double b) {
    return __ddiv_rn(a,b);
}

/// Block reduce max. Assumes blockDim.x <= 1024 and all inputs non-negative (padding lanes use 0).
static __device__ float block_reduce_max(float v) {
    __shared__ float sred[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps = (blockDim.x + 31) >> 5;

    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    if (lane == 0) sred[wid] = v;
    __syncthreads();

    if (wid == 0) {
        float w = (tid < warps) ? sred[tid] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            w = fmaxf(w, __shfl_down_sync(0xffffffffu, w, off));
        }
        if (lane == 0) sred[0] = w;
    }
    __syncthreads();

    return sred[0];
}

template<typename T>
__device__ void scale_matrix(const T *input, T *output, const size_t len, const T factor) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += gridDim.x * blockDim.x) {
        output[i] = input[i] * factor;
    }
}

template<typename T>
__device__ void inverse_scale_matrix(const T *input, T *output, const size_t len, const T divisor) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += gridDim.x * blockDim.x) {
        output[i] = div_rn(input[i], divisor);
    }
}

template<typename Q>
__device__ void cast_round_clamp_float_to_int(const float *input, Q *output, const size_t len, const float lim) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += gridDim.x * blockDim.x) {
        const float q = roundf(input[i]);
        output[i] = (Q)fminf(fmaxf(q, -lim), lim);
    }
}

template<typename Q>
__device__ void cast_int_to_float(const Q *input, float *output, const size_t len) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += gridDim.x * blockDim.x) {
        output[i] = (float)input[i];
    }
}

// One cooperative launch per layer quantization of the f32 -> int8 symmetric pipeline.
// scratch is float[2]: bit-ordered atomicMax slots, zero on entry; the kernel zeroes them again on
// exit so a persistent buffer keeps each subsequent quantization at exactly one launch.
// stats_out receives [w_max, raw_next_input_max]; shift/scale/next_input_max stay host-side so they
// match the CPU reference formula bit for bit. qunits keeps the row-major [ni][no] layout of units.
template<typename Q>
__device__ void quantize_layer(const float *units, const float *bias, Q *qunits, Q *qbias,
                               float *scratch, float *stats_out,
                               const size_t ni, const size_t no,
                               const float input_max, const float lim) {
    cg::grid_group grid = cg::this_grid();

    int *sbits = reinterpret_cast<int*>(scratch);
    const size_t total = ni * no;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    // phase 1: global |units| max. Values are non-negative so atomicMax on the raw bits is valid.
    float local_max = 0.0f;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const float a = fabsf(units[i]);
        if (a > local_max) local_max = a;
    }
    local_max = block_reduce_max(local_max);
    if (threadIdx.x == 0) atomicMax(sbits, __float_as_int(local_max));

    grid.sync();

    float w_max = __int_as_float(sbits[0]);
    float scale = div_rn(w_max, lim);              // CPU reference: w_max / W::max_value() as f32
    if (!(scale > 0.0f)) {                          // degenerate all-zero weights: keep output defined (CPU would yield NaN)
        scale = 1.0f;
    }

    // phase 2: quantize units and bias with round-half-away + symmetric clamp to +-lim
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const float q = roundf(div_rn(units[i], scale));
        qunits[i] = (Q)fminf(fmaxf(q, -lim), lim);
    }
    for (size_t o = blockIdx.x * blockDim.x + threadIdx.x; o < no; o += stride) {
        const float q = roundf(div_rn(bias[o], scale));
        qbias[o] = (Q)fminf(fmaxf(q, -lim), lim);
    }

    grid.sync();

    // phase 3: raw_next_input_max = max_o( sum_k|qunits[k][o]| / sqrt(ni) * input_max + |qbias[o]| )
    float local_cand = 0.0f;
    const float sqrt_ni = sqrtf((float)ni);
    for (size_t o = blockIdx.x * blockDim.x + threadIdx.x; o < no; o += stride) {
        float acc = 0.0f;
        for (size_t k = 0; k < ni; k++) {           // ascending fold, f32 accumulation, same as the CPU reference
            acc += fabsf((float)qunits[k * no + o]);
        }
        const float cand = __fadd_rn(__fmul_rn(div_rn(acc, sqrt_ni), input_max), fabsf((float)qbias[o]));
        if (cand > local_cand) local_cand = cand;
    }
    local_cand = block_reduce_max(local_cand);
    if (threadIdx.x == 0) atomicMax(sbits + 1, __float_as_int(local_cand));

    grid.sync();

    // publish stats and self-reset the scratch so the next call is again a single launch
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        stats_out[0] = __int_as_float(sbits[0]);
        stats_out[1] = __int_as_float(sbits[1]);
        sbits[0] = 0;
        sbits[1] = 0;
    }
}

extern "C" {
	__global__ void sigmoid_forward_float(const float *input, float *output, const size_t units_len, const size_t batch_size) {
        sigmoid_forward(input,output,units_len,batch_size);
	}

	__global__ void relu_forward_float(const float *input, float *output, const size_t units_len, const size_t batch_size) {
        relu_forward(input,output,units_len,batch_size);
    }

	__global__ void clipped_relu_forward_float(const float *input, const float ceiling, float *output, const size_t units_len, const size_t batch_size) {
        clipped_relu_forward(input,ceiling,output,units_len,batch_size);
    }

    __global__ void leaky_relu_forward_float(const float *input, float *output, const size_t units_len, const size_t batch_size) {
        leaky_relu_forward(input,output,units_len,batch_size);
    }

	__global__ void swish_forward_float(const float *input, float *output, const size_t units_len, const size_t batch_size) {
        swish_forward(input,output,units_len,batch_size);
    }

	__global__ void tanh_forward_float(const float *input, float *output, const size_t units_len, const size_t batch_size) {
        tanh_forward(input,output,units_len,batch_size);
    }

	__global__ void softmax_forward_float(const float *input, float *output, const size_t units_len, const size_t batch_size) {
        softmax_forward(input,output,units_len,batch_size);
    }

	__global__ void sigmoid_backward_float(const float * o, const float *u, const float *loss, float *output, const size_t units_len, const size_t batch_size) {
        sigmoid_backward(o,u,loss,output,units_len,batch_size);
    }

	__global__ void relu_backward_float(const float *o, const float *u, const float *loss, float *output, const size_t units_len, const size_t batch_size) {
        relu_backward(o,u,loss,output,units_len,batch_size);
    }

	__global__ void clipped_relu_backward_float(const float *o, const float *u, const float *loss, const float ceiling, float *output, const size_t units_len, const size_t batch_size) {
        clipped_relu_backward(o,u,loss,ceiling,output,units_len,batch_size);
    }

	__global__ void leaky_relu_backward_float(const float *o, const float *u, const float *loss, float *output, const size_t units_len, const size_t batch_size) {
        leaky_relu_backward(o,u,loss,output,units_len,batch_size);
    }

	__global__ void swish_backward_float(const float *o, const float *u, const float *loss, float *output, const size_t units_len, const size_t batch_size) {
        swish_backward(o,u,loss,output,units_len,batch_size);
    }

	__global__ void tanh_backward_float(const float *o, const float *u, const float *loss, float *output, const size_t units_len, const size_t batch_size) {
        tanh_backward(o,u,loss,output,units_len,batch_size);
    }

	__global__ void softmax_backward_float(const float *o, const float *u, const float *loss, float *output, const size_t units_len, const size_t batch_size) {
        softmax_backward(o,u,loss,output,units_len,batch_size);
    }
	__global__ void sigmoid_forward_double(const double *input, double *output, const size_t units_len, const size_t batch_size) {
        sigmoid_forward(input,output,units_len,batch_size);
	}

	__global__ void relu_forward_double(const double *input, double *output, const size_t units_len, const size_t batch_size) {
        relu_forward(input,output,units_len,batch_size);
    }

	__global__ void clipped_relu_forward_double(const double *input, const double ceiling, double *output, const size_t units_len, const size_t batch_size) {
        clipped_relu_forward(input,ceiling,output,units_len,batch_size);
    }

    __global__ void leaky_relu_forward_double(const double *input, double *output, const size_t units_len, const size_t batch_size) {
        leaky_relu_forward(input,output,units_len,batch_size);
    }

	__global__ void swish_forward_double(const double *input, double *output, const size_t units_len, const size_t batch_size) {
        swish_forward(input,output,units_len,batch_size);
    }

	__global__ void tanh_forward_double(const double *input, double *output, const size_t units_len, const size_t batch_size) {
        tanh_forward(input,output,units_len,batch_size);
    }

	__global__ void softmax_forward_double(const double *input, double *output, const size_t units_len, const size_t batch_size) {
        softmax_forward(input,output,units_len,batch_size);
    }

	__global__ void sigmoid_backward_double(const double *o, const double *u, const double *loss, double *output, const size_t units_len, const size_t batch_size) {
        sigmoid_backward(o,u,loss,output,units_len,batch_size);
    }

	__global__ void relu_backward_double(const double *o, const double *u, const double *loss, double *output, const size_t units_len, const size_t batch_size) {
        relu_backward(o,u,loss,output,units_len,batch_size);
    }

	__global__ void relu_forward_int8(const int8_t *input, int8_t *output, const size_t units_len, const size_t batch_size) {
        relu_forward(input,output,units_len,batch_size);
    }

	__global__ void relu_backward_int8(const int8_t *o, const int8_t *u, const int8_t *loss, int8_t *output, const size_t units_len, const size_t batch_size) {
        relu_backward(o,u,loss,output,units_len,batch_size);
    }

	__global__ void clipped_relu_backward_double(const double *o, const double *u, const double *loss, const double ceiling, double *output, const size_t units_len, const size_t batch_size) {
        clipped_relu_backward(o,u,loss,ceiling,output,units_len,batch_size);
    }

	__global__ void leaky_relu_backward_double(const double *o, const double *u, const double *loss, double *output, const size_t units_len, const size_t batch_size) {
        leaky_relu_backward(o,u,loss,output,units_len,batch_size);
    }

	__global__ void swish_backward_double(const double *o, const double *u, const double *loss, double *output, const size_t units_len, const size_t batch_size) {
        swish_backward(o,u,loss,output,units_len,batch_size);
    }

	__global__ void tanh_backward_double(const double *o, const double *u, const double *loss, double *output, const size_t units_len, const size_t batch_size) {
        tanh_backward(o,u,loss,output,units_len,batch_size);
    }

	__global__ void softmax_backward_double(const double * o, const double *u, const double *loss, double *output, const size_t units_len, const size_t batch_size) {
        softmax_backward(o,u,loss,output,units_len,batch_size);
    }

    __global__ void reduce_linear_batch_float(const float *input, float *output, const int nlen, const int batch_size) {
        reduce_linear_batch(input,output,nlen,batch_size);
    }

    __global__ void reduce_linear_batch_double(const double *input, double *output, const int nlen, const int batch_size) {
        reduce_linear_batch(input,output,nlen,batch_size);
    }

    __global__ void addbias_batch_float(const float *bias, float *input_output, const size_t units_len, const size_t batch_size) {
        addbias_batch(bias, input_output, units_len, batch_size);
    }

    __global__ void addbias_batch_double(const double *bias, double *input_output, const size_t units_len, const size_t batch_size) {
        addbias_batch(bias, input_output, units_len, batch_size);
    }

    __global__ void forward_linear_batch_float(const float *input, const float *units, const float *bias, float *output,
                                         const size_t input_len, const size_t output_len, const size_t batch_size) {
        forward_linear_batch(input,units,bias,output,input_len,output_len,batch_size);
    }

    __global__ void forward_linear_batch_double(const double *input, const double *units, const double *bias, double *output,
                                         const size_t input_len, const size_t output_len, const size_t batch_size) {
        forward_linear_batch(input,units,bias,output,input_len,output_len,batch_size);
    }

    __global__ void forward_linear_batch_int8(const int8_t *input, const int8_t *units, const int8_t *bias, int8_t *output,
                                         const size_t input_len, const size_t output_len, const size_t batch_size,
                                         const size_t shift) {
        __shared__ __align__(16) int8_t sdata_a[TILE_SIZE_2D];
        __shared__ __align__(16) int8_t sdata_b[TILE_SIZE_2D];
        __shared__ __align__(16) int32_t sdata_c[TILE_SIZE_2D];

        wmma::fragment<wmma::matrix_a, TILE_SIZE, TILE_SIZE, TILE_SIZE, int8_t, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, TILE_SIZE, TILE_SIZE, TILE_SIZE, int8_t, wmma::row_major> b_frag;
        wmma::fragment<wmma::accumulator, TILE_SIZE, TILE_SIZE, TILE_SIZE, int32_t> c_frag;

        size_t tx = threadIdx.x;
        size_t ty = threadIdx.y;
        size_t bx = blockIdx.x * TILE_SIZE;
        size_t by = blockIdx.y * TILE_SIZE;

        wmma::fill_fragment(c_frag, (int32_t)0);

        __syncthreads();

        for (int k = 0; k <= input_len; k += TILE_SIZE) {
            if (k + ty < input_len && bx + tx < batch_size) {
                sdata_a[tx * TILE_SIZE + ty] = input[calc_index(bx+tx,k+ty,input_len)];
            } else if (k + ty == input_len && bx + tx < batch_size) {
                sdata_a[tx * TILE_SIZE + ty] = 1;
            } else {
                sdata_a[tx * TILE_SIZE + ty] = 0;
            }

            if (k + ty < input_len && by + tx < output_len) {
                sdata_b[ty * TILE_SIZE + tx] = units[calc_index(k+ty,by+tx,output_len)];
            } else if (k + ty == input_len && by + tx < output_len) {
                sdata_b[ty * TILE_SIZE + tx] = bias[by + tx];
            } else {
                sdata_b[ty * TILE_SIZE + tx] = 0;
            }

            __syncthreads();

            wmma::load_matrix_sync(a_frag, sdata_a, TILE_SIZE);
            wmma::load_matrix_sync(b_frag, sdata_b, TILE_SIZE);

            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

            __syncthreads();
        }

        wmma::store_matrix_sync(sdata_c, c_frag, TILE_SIZE, wmma::mem_row_major);

        __syncthreads();

        const int sh = shift > 31u ? 31 : (int)shift;

        if (ty + by < output_len && tx + bx < batch_size) {
            int32_t acc = sdata_c[tx * TILE_SIZE + ty] >> sh;
            if (acc > 127) {
                acc = 127;
            } else if (acc < -128) {
                acc = -128;
            }
            output[calc_index(tx+bx,ty+by,output_len)] = (int8_t)acc;
        }
    }

    __global__ void backward_linear_batch_float(const float *loss, const float *units, float *output,
                                         const size_t input_len, const size_t output_len, const size_t batch_size) {
        backward_linear_batch(loss,units,output,input_len,output_len,batch_size);
    }

    __global__ void backward_linear_batch_double(const double *loss, const double *units, double *output,
                                         const size_t input_len, const size_t output_len, const size_t batch_size) {
        backward_linear_batch(loss,units,output,input_len,output_len,batch_size);
    }

    __global__ void linear_gradient_batch_float(const float *loss, const float *input, float *output,
                                                const size_t input_len, const size_t output_len,
                                                const size_t units_size, const size_t batch_size) {
        linear_gradient_batch(loss,input,output,input_len,output_len,units_size,batch_size);
    }

    __global__ void linear_gradient_batch_double(const double *loss, const double *input, double *output,
                                                 const size_t input_len, const size_t output_len,
                                                 const size_t units_size, const size_t batch_size) {
        linear_gradient_batch(loss,input,output,input_len,output_len,units_size,batch_size);
    }

    __global__ void loss_linear_batch_by_canonical_link_float(const float *expected, const float *actual, float *output, const int nlen, const int batch_size) {
        loss_linear_batch_by_canonical_link(expected,actual,output,nlen,batch_size);
    }

    __global__ void loss_linear_batch_by_canonical_link_double(const double *expected, const double *actual, double *output, const int nlen, const int batch_size) {
        loss_linear_batch_by_canonical_link(expected,actual,output,nlen,batch_size);
    }

    __global__ void loss_linear_batch_mse_derive_float(const float *t, const float *r, float* output, const int nlen, const int batch_size) {
        loss_linear_batch_mse_derive(t,r,output,nlen,batch_size);
    }

    __global__ void loss_linear_batch_mse_derive_double(const double *t, const double *r, double *output, const int nlen, const int batch_size) {
        loss_linear_batch_mse_derive(t,r,output,nlen,batch_size);
    }

    __global__ void loss_linear_batch_cross_entropy_derive_float(const float *t, const float *r, float* output, const int nlen, const int batch_size) {
        loss_linear_batch_cross_entropy_derive(t,r,output,nlen,batch_size);
    }

    __global__ void loss_linear_batch_cross_entropy_derive_double(const double *t, const double *r, double *output, const int nlen, const int batch_size) {
        loss_linear_batch_cross_entropy_derive(t,r,output,nlen,batch_size);
    }

    __global__ void loss_linear_batch_cross_entropy_multiclass_derive_float(const float *t, const float *r, float* output, const int nlen, const int batch_size) {
        loss_linear_batch_cross_entropy_multiclass_derive(t,r,output,nlen,batch_size);
    }

    __global__ void loss_linear_batch_cross_entropy_multiclass_derive_double(const double *t, const double *r, double *output, const int nlen, const int batch_size) {
        loss_linear_batch_cross_entropy_multiclass_derive(t,r,output,nlen,batch_size);
    }
    __global__ void update_with_sgd_float(float *weight, const float *grad, const size_t size, const float a, const float weight_decay) {
        update_with_sgd(weight,grad,size,a,weight_decay);
    }
    __global__ void update_with_sgd_double(double *weight, const double *grad, const size_t size, const double a, const double weight_decay) {
        update_with_sgd(weight,grad,size,a,weight_decay);
    }

    __global__ void update_with_momentum_sgd_float(float *weight, const float *grad, const size_t size, const float a, const float mu, const float weight_decay, float *vt) {
        update_with_momentum_sgd(weight,grad,size,a,mu,weight_decay,vt);
    }

    __global__ void update_with_momentum_sgd_double(double *weight, const double *grad, const size_t size, const double a, const double mu, const double weight_decay, double *vt) {
        update_with_momentum_sgd(weight,grad,size,a,mu,weight_decay,vt);
    }

    __global__ void update_with_adagrad_float(float *weight, const float *grad, const size_t size,
                                              const float a, const float weight_decay, const float eps, float *gt) {
        update_with_adagrad(weight,grad,size,a,weight_decay,eps,gt);
    }

    __global__ void update_with_adagrad_double(double *weight, const double *grad, const size_t size,
                                               const double a, const double weight_decay, const double eps, double *gt) {
        update_with_adagrad(weight,grad,size,a,weight_decay,eps,gt);
    }

    __global__ void update_with_rmsprop_float(float *weight, const float *grad, const size_t size,
                                              const float lr, const float weight_decay,
                                              const float alpha, const float mu,
                                              const float eps,
                                              float *gt, float *bt) {
        update_with_rmsprop(weight,grad,size,lr,alpha,mu,weight_decay,eps,gt,bt);
    }

    __global__ void update_with_rmsprop_double(double *weight, const double *grad, const size_t size,
                                               const double lr, const double weight_decay,
                                               const double alpha, const double mu,
                                               const double eps,
                                               double *gt, double *bt) {
        update_with_rmsprop(weight,grad,size,lr,alpha,mu,weight_decay,eps,gt,bt);
    }

    __global__ void update_with_adam_float(float *weight, const float *grad, const size_t size,
                                           const float a, const float weight_decay,
                                           const float eps, float *mt, float *vt,
                                           const float b1, const float b2, const float b1t, const float b2t) {
        update_with_adam(weight,grad,size,a,weight_decay,eps,mt,vt,b1,b2,b1t,b2t);
    }

    __global__ void update_with_adam_double(double *weight, const double *grad, const size_t size,
                                            const double a, const double weight_decay,
                                            const double eps, double *mt, double *vt,
                                            const double b1, const double b2, const double b1t, const double b2t) {
        update_with_adam(weight,grad,size,a,weight_decay,eps,mt,vt,b1,b2,b1t,b2t);
    }

    __global__ void update_with_adamw_float(float *weight, const float *grad, const size_t size,
                                           const float a, const float weight_decay,
                                           const float eps, float *mt, float *vt,
                                           const float b1, const float b2, const float b1t, const float b2t) {
        update_with_adamw(weight,grad,size,a,weight_decay,eps,mt,vt,b1,b2,b1t,b2t);
    }

    __global__ void update_with_adamw_double(double *weight, const double *grad, const size_t size,
                                            const double a, const double weight_decay,
                                            const double eps, double *mt, double *vt,
                                            const double b1, const double b2, const double b1t, const double b2t) {
        update_with_adamw(weight,grad,size,a,weight_decay,eps,mt,vt,b1,b2,b1t,b2t);
    }

    __global__ void forward_diff_linear_float(const size_t *indexes, const float *input, const float *units, float *output, const size_t output_size, const size_t diff_len) {
        forward_diff_linear(indexes,input,units,output,output_size,diff_len);
    }

    __global__ void forward_diff_linear_double(const size_t *indexes, const double *input, const double *units, double *output, const size_t output_size, const size_t diff_len) {
        forward_diff_linear(indexes,input,units,output,output_size,diff_len);
    }

    __global__ void scale_matrix_float(const float *input, float *output, const size_t len, const float factor) {
        scale_matrix(input,output,len,factor);
    }

    __global__ void scale_matrix_double(const double *input, double *output, const size_t len, const double factor) {
        scale_matrix(input,output,len,factor);
    }

    __global__ void inverse_scale_matrix_float(const float *input, float *output, const size_t len, const float divisor) {
        inverse_scale_matrix(input,output,len,divisor);
    }

    __global__ void inverse_scale_matrix_double(const double *input, double *output, const size_t len, const double divisor) {
        inverse_scale_matrix(input,output,len,divisor);
    }

    __global__ void quantizing_scalar_float_to_int8(const float *input, int8_t *output, const size_t len, const float lim) {
        cast_round_clamp_float_to_int(input,output,len,lim);
    }

    __global__ void quantizing_scalar_float_to_int16(const float *input, int16_t *output, const size_t len, const float lim) {
        cast_round_clamp_float_to_int(input,output,len,lim);
    }

    __global__ void dequantizing_scalar_int8_to_float(const int8_t *input, float *output, const size_t len) {
        cast_int_to_float(input,output,len);
    }

    __global__ void dequantizing_scalar_int16_to_float(const int16_t *input, float *output, const size_t len) {
        cast_int_to_float(input,output,len);
    }

    // Must be launched with cudaLaunchCooperativeKernel (see crate::cuda::CooperativeKernel).
    __global__ void quantizing_linear_layer_float_to_int8(const float *units, const float *bias, int8_t *qunits, int8_t *qbias,
                                                 float *scratch, float *stats_out,
                                                 const size_t ni, const size_t no,
                                                 const float input_max, const float lim) {
        quantize_layer(units,bias,qunits,qbias,scratch,stats_out,ni,no,input_max,lim);
    }

    // Must be launched with cudaLaunchCooperativeKernel (see crate::cuda::CooperativeKernel).
    __global__ void quantizing_linear_layer_float_to_int16(const float *units, const float *bias, int16_t *qunits, int16_t *qbias,
                                                  float *scratch, float *stats_out,
                                                  const size_t ni, const size_t no,
                                                  const float input_max, const float lim) {
        quantize_layer(units,bias,qunits,qbias,scratch,stats_out,ni,no,input_max,lim);
    }
}