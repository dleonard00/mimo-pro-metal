SDK := macosx
METAL := xcrun -sdk $(SDK) metal -std=metal4.1 -O3 -ffast-math -I metal
METALLIB := xcrun -sdk $(SDK) metallib
CXX := xcrun -sdk $(SDK) clang++ -O3 -std=c++20 -arch arm64
CC := xcrun -sdk $(SDK) clang -O3 -std=c11 -arch arm64

INCLUDES := -I native -I src
LDFLAGS := -lrdma -lpthread -framework Metal -framework Foundation -framework Accelerate

HAS_METAL := $(shell xcrun --find metal >/dev/null 2>&1 && echo 1 || echo 0)

ifeq ($(HAS_METAL),1)
all: build/mimo_pro.metallib build/mimo-pro-test build/libmimo_pro_metal.dylib
else
all: build/mimo-pro-test build/libmimo_pro_metal.dylib
endif

build:
	mkdir -p build

build/kernels_mimo.air: metal/kernels_mimo.metal metal/common.metal | build
	$(METAL) -c metal/kernels_mimo.metal -o $@

build/kernels_prefill.air: metal/kernels_prefill.metal metal/common.metal | build
	$(METAL) -c metal/kernels_prefill.metal -o $@

build/mimo_pro.metallib: build/kernels_mimo.air build/kernels_prefill.air
	$(METALLIB) $^ -o $@

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(CXX) -fobjc-arc -fPIC -I native -c native/metal_bridge.mm -o $@

build/rdma_transport.o: native/rdma_transport.c native/rdma_transport.h | build
	$(CC) -fPIC -I native -c native/rdma_transport.c -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h native/rdma_transport.h | build
	$(CXX) $(INCLUDES) -c src/test_main.cpp -o $@

build/c_api.o: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h native/rdma_transport.h | build
	$(CXX) -fPIC $(INCLUDES) -c src/c_api.cpp -o $@

build/mimo-pro-test: build/test_main.o build/metal_bridge.o build/rdma_transport.o
	$(CXX) $^ $(LDFLAGS) -o $@

build/libmimo_pro_metal.dylib: build/c_api.o build/metal_bridge.o build/rdma_transport.o
	$(CXX) -shared $^ $(LDFLAGS) -o $@

clean:
	rm -rf build

.PHONY: all clean
