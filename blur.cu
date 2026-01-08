#include <iostream>
#include <algorithm>
#include <cstdint>

#include <cuda_runtime.h>
#include <curand.h>
#include <curand_kernel.h>


#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.cuh"
#include "stb_image_write.cuh"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error: " \
                      << cudaGetErrorString(err) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            std::exit(EXIT_FAILURE); \
        } \
    } while (0)


constexpr float gaussian_kernel3x3[] = {
    1/16.f, 2/16.f, 1/16.f,
    2/16.f, 4/16.f, 2/16.f,
    1/16.f, 2/16.f, 1/16.f,
};

constexpr float gaussian_kernel9x9[] = {
    0.0000,	0.0000,	0.0000,	0.0001,	0.0001,	0.0001,	0.0000,	0.0000,	0.0000,
    0.0000,	0.0000,	0.0004,	0.0014,	0.0023,	0.0014,	0.0004,	0.0000,	0.0000,
    0.0000,	0.0004,	0.0037,	0.0146,	0.0232,	0.0146,	0.0037,	0.0004,	0.0000,
    0.0001,	0.0014,	0.0146,	0.0584,	0.0926,	0.0584,	0.0146,	0.0014,	0.0001,
    0.0001,	0.0023,	0.0232,	0.0926,	0.1466,	0.0926,	0.0232,	0.0023,	0.0001,
    0.0001,	0.0014,	0.0146,	0.0584,	0.0926,	0.0584,	0.0146,	0.0014,	0.0001,
    0.0000,	0.0004,	0.0037,	0.0146,	0.0232,	0.0146,	0.0037,	0.0004,	0.0000,
    0.0000,	0.0000,	0.0004,	0.0014,	0.0023,	0.0014,	0.0004,	0.0000,	0.0000,
    0.0000,	0.0000,	0.0000,	0.0001,	0.0001,	0.0001,	0.0000,	0.0000,	0.0000,
};

constexpr float gaussian_kernel15x15[] = {
    0.0000,	0.0000,	0.0000,	0.0000,	0.0000,	0.0001,	0.0001,	0.0001,	0.0001,	0.0001,	0.0000,	0.0000,	0.0000,	0.0000,	0.0000,
    0.0000,	0.0000,	0.0000,	0.0001,	0.0002,	0.0003,	0.0004,	0.0005,	0.0004,	0.0003,	0.0002,	0.0001,	0.0000,	0.0000,	0.0000,
    0.0000,	0.0000,	0.0001,	0.0003,	0.0006,	0.0011,	0.0016,	0.0018,	0.0016,	0.0011,	0.0006,	0.0003,	0.0001,	0.0000,	0.0000,
    0.0000,	0.0001,	0.0003,	0.0008,	0.0018,	0.0034,	0.0049,	0.0055,	0.0049,	0.0034,	0.0018,	0.0008,	0.0003,	0.0001,	0.0000,
    0.0000,	0.0002,	0.0006,	0.0018,	0.0043,	0.0079,	0.0115,	0.0130,	0.0115,	0.0079,	0.0043,	0.0018,	0.0006,	0.0002,	0.0000,
    0.0001,	0.0003,	0.0011,	0.0034,	0.0079,	0.0146,	0.0211,	0.0239,	0.0211,	0.0146,	0.0079,	0.0034,	0.0011,	0.0003,	0.0001,
    0.0001,	0.0004,	0.0016,	0.0049,	0.0115,	0.0211,	0.0305,	0.0345,	0.0305,	0.0211,	0.0115,	0.0049,	0.0016,	0.0004,	0.0001,
    0.0001,	0.0005,	0.0018,	0.0055,	0.0130,	0.0239,	0.0345,	0.0390,	0.0345,	0.0239,	0.0130,	0.0055,	0.0018,	0.0005,	0.0001,
    0.0001,	0.0004,	0.0016,	0.0049,	0.0115,	0.0211,	0.0305,	0.0345,	0.0305,	0.0211,	0.0115,	0.0049,	0.0016,	0.0004,	0.0001,
    0.0001,	0.0003,	0.0011,	0.0034,	0.0079,	0.0146,	0.0211,	0.0239,	0.0211,	0.0146,	0.0079,	0.0034,	0.0011,	0.0003,	0.0001,
    0.0000,	0.0002,	0.0006,	0.0018,	0.0043,	0.0079,	0.0115,	0.0130,	0.0115,	0.0079,	0.0043,	0.0018,	0.0006,	0.0002,	0.0000,
    0.0000,	0.0001,	0.0003,	0.0008,	0.0018,	0.0034,	0.0049,	0.0055,	0.0049,	0.0034,	0.0018,	0.0008,	0.0003,	0.0001,	0.0000,
    0.0000,	0.0000,	0.0001,	0.0003,	0.0006,	0.0011,	0.0016,	0.0018,	0.0016,	0.0011,	0.0006,	0.0003,	0.0001,	0.0000,	0.0000,
    0.0000,	0.0000,	0.0000,	0.0001,	0.0002,	0.0003,	0.0004,	0.0005,	0.0004,	0.0003,	0.0002,	0.0001,	0.0000,	0.0000,	0.0000,
    0.0000,	0.0000,	0.0000,	0.0000,	0.0000,	0.0001,	0.0001,	0.0001,	0.0001,	0.0001,	0.0000,	0.0000,	0.0000,	0.0000,	0.0000,
};

constexpr float edgeh_kernel3x3[] = {
    -1, 0, 1,
    -2, 0, 2,
    -1, 0, 1,
};

constexpr float edgeh_kernel7x7[] = {
    -3/18, -2/13, -1/10, 0,  1/10, 2/13, 3/18,
    -3/13, -2/8,  -1/5,  0,  1/5,  2/8,  3/13,
    -3/10, -2/5,  -1/2,  0,  1/2,  2/5,  3/10,
    -3/9,  -2/4,  -1/1,  0,  1/1,  2/4,  3/9 ,
    -3/10, -2/5,  -1/2,  0,  1/2,  2/5,  3/10,
    -3/13, -2/8,  -1/5,  0,  1/5,  2/8,  3/13,
    -3/18, -2/13, -1/10, 0,  1/10, 2/13, 3/18,
};

constexpr float edgev_kernel3x3[] = {
    -1, -2, -1,
    0, 0, 0,
    1, 2, 1,
};



#define TILE_W 16
#define TILE_H 16


template<int KSIZE>
__global__ void conv2d_kernel(
    const uint8_t * __restrict__ input,
          uint8_t * __restrict__ output,
    const float   * __restrict__ d_kernel,
    int width, int height);

int main(int argc, char **argv) {
    std::string kernel_arg = "--kernel=";
    std::string image_arg = "--image=";
    std::string img_path = "test.png";
    int ksize = 3;
    float* d_kernel;
    

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.starts_with(kernel_arg)) {
            std::string k_name = arg.substr(kernel_arg.size());
            if (k_name == "gaussian3x3") {
                ksize = 3;
                CUDA_CHECK(cudaMalloc(&d_kernel, ksize * ksize * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(d_kernel, gaussian_kernel3x3, ksize * ksize * sizeof(float), cudaMemcpyHostToDevice));
            }
            else if (k_name == "edgev3x3") {
                ksize = 3;
                CUDA_CHECK(cudaMalloc(&d_kernel, ksize * ksize * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(d_kernel, edgev_kernel3x3, ksize * ksize * sizeof(float), cudaMemcpyHostToDevice));
            }
            else if (k_name == "edgeh3x3") {
                ksize = 3;
                CUDA_CHECK(cudaMalloc(&d_kernel, ksize * ksize * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(d_kernel, edgeh_kernel3x3, ksize * ksize * sizeof(float), cudaMemcpyHostToDevice));
            }
            else if (k_name == "edgeh7x7") {
                ksize = 7;
                CUDA_CHECK(cudaMalloc(&d_kernel, ksize * ksize * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(d_kernel, edgeh_kernel7x7, ksize * ksize * sizeof(float), cudaMemcpyHostToDevice));
            }
            else if (k_name == "gaussian9x9") {
                ksize = 9;
                CUDA_CHECK(cudaMalloc(&d_kernel, ksize * ksize * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(d_kernel, gaussian_kernel9x9, ksize * ksize * sizeof(float), cudaMemcpyHostToDevice));
            }
            else if (k_name == "gaussian15x15") {
                ksize = 15;
                CUDA_CHECK(cudaMalloc(&d_kernel, ksize * ksize * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(d_kernel, gaussian_kernel15x15, ksize * ksize * sizeof(float), cudaMemcpyHostToDevice));
            }
            else return 1;
        }
        else if (arg.starts_with(image_arg)) {
            img_path = arg.substr(image_arg.size());
        }
    }
    int w, h, channels;
    uint8_t *img, *d_img, *img_blurred, *d_img_blurred;
    img = stbi_load(img_path.c_str(), &w, &h, &channels, 1);

    img_blurred = new uint8_t[w*h*channels];
    CUDA_CHECK(cudaMalloc(&d_img, w*h*channels*sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_img_blurred, w*h*channels*sizeof(uint8_t)));

    CUDA_CHECK(cudaMemcpy(d_img, img, w*h*sizeof(uint8_t), cudaMemcpyHostToDevice));

    

    dim3 block(TILE_W, TILE_H);
    dim3 grid(
        (w  + TILE_W - 1) / TILE_W,
        (h + TILE_H - 1) / TILE_H
    );

    size_t shmem =
        (TILE_H + 2 * ksize / 2) *
        (TILE_W + 2 * ksize / 2) *
        sizeof(float);

    if (ksize == 3)
        conv2d_kernel<3><<<grid, block, shmem>>>(d_img, d_img_blurred, d_kernel, w, h);
    else if (ksize == 9) {
        conv2d_kernel<9><<<grid, block, shmem>>>(d_img, d_img_blurred, d_kernel, w, h);
    }
    else if (ksize == 7) {
        conv2d_kernel<7><<<grid, block, shmem>>>(d_img, d_img_blurred, d_kernel, w, h);
    }
    else if (ksize == 15) {
        conv2d_kernel<15><<<grid, block, shmem>>>(d_img, d_img_blurred, d_kernel, w, h);
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(img_blurred, d_img_blurred, w*h*channels*sizeof(uint8_t), cudaMemcpyDeviceToHost));

    stbi_write_png("blurred.png", w, h, channels, img_blurred, w);

    stbi_image_free(img);
    delete [] img_blurred;
    cudaFree(d_img);
    cudaFree(d_img_blurred);
    return 0;
}

template<int KSIZE>
__global__ void conv2d_kernel(
    const uint8_t * __restrict__ input,
          uint8_t * __restrict__ output,
    const float   * __restrict__ d_kernel,
    int width, int height)
{
    constexpr int RADIUS = KSIZE/2;

    extern __shared__ float tile[];
    int tile_w = TILE_W + 2 * RADIUS;
#define TILE(y, x) tile[(y) * tile_w + (x)]


    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int x = blockIdx.x * TILE_W + tx;
    int y = blockIdx.y * TILE_H + ty;

    int sx = tx + RADIUS;
    int sy = ty + RADIUS;

    if (x < width && y < height)
        TILE(sy, sx) = input[y * width + x];
    else
        TILE(sy, sx) = 0;

    if (tx < RADIUS) {
        int gxL = x - RADIUS;
        int gxR = x + TILE_W;

        TILE(sy,tx) = (gxL >= 0 && y < height) ? input[y * width + gxL] : 0;

        TILE(sy, sx + TILE_W) =
            (gxR < width && y < height) ? input[y * width + gxR] : 0.0f;
    }

    if (ty < RADIUS) {
        int gyT = y - RADIUS;
        int gyB = y + TILE_H;

        TILE(ty, sx)=
            (gyT >= 0 && x < width) ? input[gyT * width + x] : 0.0f;

        TILE(sy + TILE_H, sx) =
            (gyB < height && x < width) ? input[gyB * width + x] : 0.0f;
    }

    if (tx < RADIUS && ty < RADIUS) {
        int gxL = x - RADIUS;
        int gxR = x + TILE_W;
        int gyT = y - RADIUS;
        int gyB = y + TILE_H;

        TILE(ty, tx) =
            (gxL >= 0 && gyT >= 0) ? input[gyT * width + gxL] : 0.0f;

        TILE(ty, sx + TILE_W) =
            (gxR < width && gyT >= 0) ? input[gyT * width + gxR] : 0.0f;

        TILE(sy + TILE_H, tx) =
            (gxL >= 0 && gyB < height) ? input[gyB * width + gxL] : 0.0f;

        TILE(sy + TILE_H, sx + TILE_W) =
            (gxR < width && gyB < height) ? input[gyB * width + gxR] : 0.0f;
    }

    __syncthreads();

    if (x < width && y < height) {
        float sum = 0.0f;
        #pragma unroll
        for (int ky = 0; ky < KSIZE; ky++) {
            #pragma unroll
            for (int kx = 0; kx < KSIZE; kx++) {
                sum += TILE(sy + ky - RADIUS, sx + kx - RADIUS) *
                    d_kernel[ky * KSIZE + kx];
            }
        }
        sum = fminf(fmaxf(sum, 0.0f), 255.0f);
        output[y * width + x] = static_cast<uint8_t>(sum + 0.5f);
    }
}