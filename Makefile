CC := gcc
NVCC := nvcc
AR := ar
PKG_CONFIG ?= pkg-config
PKG_CONFIG_ENV := PKG_CONFIG_PATH=$(HOME)/.local/lib/pkgconfig:$(PKG_CONFIG_PATH)

BUILD := build
CPPFLAGS += -Iinclude $(shell $(PKG_CONFIG_ENV) $(PKG_CONFIG) --cflags libavformat libavcodec libavutil)
CFLAGS += -std=c17 -O3 -pthread -Wall -Wextra -Wpedantic -Werror
NVCCFLAGS += -O3 --use_fast_math -Xcompiler=-fPIC -Iinclude \
	$(shell $(PKG_CONFIG_ENV) $(PKG_CONFIG) --cflags libavformat libavcodec libavutil) \
	-gencode arch=compute_75,code=sm_75 \
	-gencode arch=compute_86,code=sm_86 \
	-gencode arch=compute_89,code=sm_89 \
	-gencode arch=compute_120,code=sm_120
FFMPEG_LIBS := $(shell $(PKG_CONFIG_ENV) $(PKG_CONFIG) --libs libavformat libavcodec libavutil)
LDFLAGS += -Wl,-rpath,$(shell $(PKG_CONFIG_ENV) $(PKG_CONFIG) --variable=libdir libavcodec)
CUDA_HOME := /usr/local/cuda
LDLIBS += $(FFMPEG_LIBS) -L$(CUDA_HOME)/targets/x86_64-linux/lib \
	-L/lib/x86_64-linux-gnu -lcudart -lcuda -lstdc++ -pthread

APP_OBJS := $(BUILD)/appnz_cog.o
VFX_OBJS := $(BUILD)/vfx.o $(BUILD)/vfx_cuda.o
OBJS := $(BUILD)/main.o $(APP_OBJS) $(VFX_OBJS)

.PHONY: all test kernel-test integration-test bench clean run

all: $(BUILD)/fast-vfx-c $(BUILD)/libappnz-cog.a

$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD)/vfx_cuda.o: src/vfx_cuda.cu | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/fast-vfx-c: $(OBJS)
	$(CC) -o $@ $^ $(LDFLAGS) $(LDLIBS)

$(BUILD)/libappnz-cog.a: $(APP_OBJS)
	$(AR) rcs $@ $^

$(BUILD)/test_appnz_cog: tests/test_appnz_cog.c $(APP_OBJS) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG $^ -o $@

test: $(BUILD)/test_appnz_cog
	$(BUILD)/test_appnz_cog

$(BUILD)/test_kernel: tests/test_kernel.cu $(BUILD)/vfx_cuda.o | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(FFMPEG_LIBS) -lcuda

kernel-test: $(BUILD)/test_kernel
	$(BUILD)/test_kernel

integration-test: $(BUILD)/fast-vfx-c
	tests/test_gpu_pipeline.sh

bench: $(BUILD)/fast-vfx-c
	tests/bench.sh

run: $(BUILD)/fast-vfx-c
	$(BUILD)/fast-vfx-c serve

clean:
	rm -rf $(BUILD)
