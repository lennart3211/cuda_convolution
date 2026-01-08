# Makefile for smoke_sim with Win32 + GDI

# Compiler
NVCC = nvcc

# Output executable
TARGET = blur.exe

# Source files
SRCS = blur.cu

# Compiler flags
NVCCFLAGS = -std=c++20

# Linker libraries
LIBS = -lgdi32 -luser32 -lkernel32

# Object files
OBJS = $(SRCS:.cu=.obj)

# Default target
all: $(TARGET)

# Build the executable
$(TARGET): $(SRCS)
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $(TARGET) $(LIBS)

# Clean
clean:
	del /Q $(TARGET) $(OBJS)

.PHONY: all clean
