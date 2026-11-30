CXX := g++
CXXFLAGS := -std=c++20 -O3 -march=native -Wall -Wextra -Icpp/include

all: build/bench

build/bench: cpp/src/main.cpp cpp/include/*.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@

build/test_sketches: cpp/tests/test_sketches.cpp cpp/include/*.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@

test: build/test_sketches
	./build/test_sketches

clean:
	rm -rf build

.PHONY: all test clean
